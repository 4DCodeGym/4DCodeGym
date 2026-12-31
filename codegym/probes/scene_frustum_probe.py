"""Headless Blender 5.2.2 Scene & Prop Mesh Fidelity Probe (C++ Z-Buffer Rasterizer).

Evaluates `depsgraph.object_instances` at representative keyframes, rasterizes
camera-visible scene & prop geometry at 320x180 via `scene_frustum_rast.so`,
occluding character meshes (`oid=-2`) while measuring only scene & prop geometry.

Usage:
    blender --background --factory-startup submission.blend \
        --python codegym/probes/scene_frustum_probe.py -- \
        out.json 1,75,150 "[]"
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from codegym.native_libs import load_scene_frustum_rast

W, H = 320, 180
DEG_EDGES = np.array([0.25, 2.0, 8.0, 30.0])


def _load_lib() -> ctypes.CDLL:
    return load_scene_frustum_rast()


def analyze_obj_points(pts: np.ndarray, nrms: np.ndarray):
    n = len(pts)
    if n < 16:
        return None
    if n > 192:
        idx = np.linspace(0, n - 1, 192, dtype=int)
        pts, nrms = pts[idx], nrms[idx]
    nl = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms = nrms / np.maximum(nl, 1e-12)
    sample = nrms[::4]
    sim = np.abs(np.clip(sample @ nrms.T, -1.0, 1.0))
    cap = float(np.max((sim > math.cos(math.radians(4.0))).mean(axis=1)))
    mu = pts.mean(axis=0)
    _, s_vals, basis = np.linalg.svd(pts - mu, full_matrices=False)
    is_planar = bool(cap > 0.88 or s_vals[2] <= s_vals[0] * 1e-3)
    size = float(np.linalg.norm(np.ptp(pts, axis=0)))
    if size <= 1e-9:
        return None
    dp = sample @ pts.T - np.sum(sample * pts[::4], axis=1)[:, None]
    viol = np.minimum(dp.max(axis=1), -dp.min(axis=1)) / size
    convex = float(np.mean(np.clip(1.0 - viol / 0.025, 0.0, 1.0)))
    fit = 0.0
    if not is_planar and len(pts) >= 24 and s_vals[2] > s_vals[0] * 1e-3:
        trans = basis.T * (math.sqrt(len(pts)) / s_vals)
        a, b, d = ((pts - mu) @ trans).T
        feat = np.stack([a * a, b * b, d * d, 2 * a * b, 2 * a * d, 2 * b * d, a, b, d], axis=1)
        co, *_ = np.linalg.lstsq(feat[::2], np.ones(len(feat[::2])), rcond=1e-7)
        amat = np.array([[co[0], co[3], co[4]], [co[3], co[1], co[5]], [co[4], co[5], co[2]]])
        if np.linalg.eigvalsh(amat)[0] > 1e-4:
            err = float(np.sqrt(np.mean((feat[1::2] @ co - 1.0) ** 2)))
            grad = (2.0 * ((pts - mu) @ trans) @ amat + co[6:]) @ trans.T
            nrm_agree = float(np.mean(np.abs((grad * nrms).sum(axis=1)) / np.maximum(1e-12, np.linalg.norm(grad, axis=1))))
            fit = max(0.0, 1.0 - err / 0.10) * max(0.0, (nrm_agree - 0.90) / 0.10)
    return dict(cap=cap, convex=convex, fit=fit, is_planar=is_planar)


def is_transparent_only(obj) -> bool:
    if not obj.material_slots:
        return False
    has_mat = False
    for ms in obj.material_slots:
        m = ms.material
        if not m:
            continue
        has_mat = True
        if not m.node_tree:
            return False
        out = next((n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if not out:
            return False
        direct = {lk.from_node.type for lk in out.inputs["Surface"].links}
        if direct and direct != {"BSDF_TRANSPARENT"}:
            return False
    return has_mat


def _collect_role_objects(scene, role_groups):
    role_objs = set()

    def collect_coll(coll):
        for o in coll.objects:
            role_objs.add(o.name)
        for c in coll.children:
            collect_coll(c)

    for gname in role_groups:
        if not gname:
            continue
        if gname in bpy.data.collections:
            collect_coll(bpy.data.collections[gname])
        if gname in bpy.data.objects:
            obj = bpy.data.objects[gname]
            role_objs.add(obj.name)
            for ch in obj.children_recursive:
                role_objs.add(ch.name)
    for col in bpy.data.collections:
        if col.name.startswith("ROLE_"):
            collect_coll(col)

    rigs = set()
    for o in scene.objects:
        if o.name in role_objs:
            if o.type == "ARMATURE":
                rigs.add(o)
            arm = o.find_armature()
            if arm:
                rigs.add(arm)
    for o in scene.objects:
        if o.type != "MESH" or o.name in role_objs:
            continue
        if any(c.name.startswith("PROP_") for c in o.users_collection):
            continue
        if o.find_armature() in rigs or o.parent in rigs:
            role_objs.add(o.name)
    return role_objs


def _active_camera_at(scene, fno: int):
    marker_cams = {int(mk.frame): mk.camera for mk in scene.timeline_markers if mk.camera is not None}
    cam = scene.camera
    for mf in sorted(marker_cams.keys()):
        if mf <= int(fno):
            cam = marker_cams[mf]
        else:
            break
    return cam or next((o for o in scene.objects if o.type == "CAMERA"), None)


def rasterize_frame(scene, lib, role_objs, fno: int):
    scene.frame_set(fno)
    deps = bpy.context.evaluated_depsgraph_get()
    cam = _active_camera_at(scene, fno)
    if cam is None or cam.data.type not in ("PERSP", "ORTHO"):
        return None
    cam_eval = cam.evaluated_get(deps)
    mw_cam = cam_eval.matrix_world
    m_cam_inv = np.ascontiguousarray(np.asarray(mw_cam.inverted(), dtype=np.float32))
    corners = [Vector(c) for c in cam_eval.data.view_frame(scene=scene)]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    u0, u1, v0, v1, cam_z = min(xs), max(xs), min(ys), max(ys), corners[0].z
    is_ortho = 1 if cam_eval.data.type == "ORTHO" else 0
    clip_near = max(1e-4, float(cam_eval.data.clip_start))
    clip_far = float(cam_eval.data.clip_end)

    zbuf = np.full((H, W), 1e30, dtype=np.float32)
    nbuf = np.zeros((H, W, 3), dtype=np.float32)
    pbuf = np.zeros((H, W, 3), dtype=np.float32)
    obuf = np.full((H, W), -1, dtype=np.int32)

    mesh_cache = {}
    name_to_id = {}
    total_tris = 0

    for inst in deps.object_instances:
        obj = inst.object
        if obj.type != "MESH" or obj.hide_render:
            continue
        if getattr(obj, "display_type", "TEXTURED") in ("WIRE", "BOUNDS"):
            continue
        if is_transparent_only(obj):
            continue
        orig_name = obj.original.name if hasattr(obj, "original") else obj.name
        parent_name = inst.parent.original.name if (inst.is_instance and inst.parent) else ""
        is_role = (orig_name in role_objs) or (obj.name in role_objs) or (parent_name in role_objs)
        obj_key = f"{orig_name}#{inst.random_id}" if inst.is_instance else orig_name

        mw_obj = inst.matrix_world
        if not obj.modifiers and obj.data is not None:
            cache_key = ("data", obj.data.as_pointer())
        elif inst.is_instance:
            cache_key = ("inst", obj.as_pointer())
        else:
            cache_key = None

        vt = mesh_cache.get(cache_key) if cache_key is not None else None
        if vt is None:
            me = obj.to_mesh(preserve_all_data_layers=False)
            if me is None or len(me.polygons) == 0:
                if me is not None:
                    obj.to_mesh_clear()
                if cache_key is not None:
                    mesh_cache[cache_key] = False
                continue
            if len(me.loop_triangles) == 0:
                me.calc_loop_triangles()
            nv = len(me.vertices)
            nt = len(me.loop_triangles)
            if nv == 0 or nt == 0:
                obj.to_mesh_clear()
                if cache_key is not None:
                    mesh_cache[cache_key] = False
                continue
            v = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", v)
            t = np.empty(nt * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", t)
            vt = (np.ascontiguousarray(v), nv, np.ascontiguousarray(t), nt)
            obj.to_mesh_clear()
            if cache_key is not None:
                mesh_cache[cache_key] = vt
        if vt is False:
            continue

        v, nv, t, nt = vt
        total_tris += nt
        if total_tris > 20_000_000:
            continue

        if is_role:
            oid = -2
        else:
            oid = name_to_id.get(obj_key)
            if oid is None:
                oid = len(name_to_id)
                name_to_id[obj_key] = oid

        m_w = np.ascontiguousarray(np.asarray(mw_obj, dtype=np.float32))
        lib.rasterize_mesh(
            v.ctypes.data, nv, t.ctypes.data, nt,
            m_w.ctypes.data, m_cam_inv.ctypes.data,
            float(u0), float(u1), float(v0), float(v1), float(cam_z), int(is_ortho),
            float(clip_near), float(clip_far),
            int(oid), W, H,
            zbuf.ctypes.data, nbuf.ctypes.data, pbuf.ctypes.data, obuf.ctypes.data,
        )

    valid = obuf >= 0
    role_px = int((obuf == -2).sum())
    n_valid = int(valid.sum())
    if n_valid < 64:
        return dict(frame=fno, valid_px=n_valid, role_px=role_px, n_objs=0, total_tris=total_tris, empty=True)

    scale_hists = []
    for step in (1, 2):
        counts = np.zeros(6, dtype=np.int64)
        for ax in (0, 1):
            if ax == 0:
                v0_, v1_ = valid[:-step, :], valid[step:, :]
                n0, n1 = nbuf[:-step, :], nbuf[step:, :]
                z0, z1 = zbuf[:-step, :], zbuf[step:, :]
            else:
                v0_, v1_ = valid[:, :-step], valid[:, step:]
                n0, n1 = nbuf[:, :-step], nbuf[:, step:]
                z0, z1 = zbuf[:, :-step], zbuf[:, step:]
            ok = v0_ & v1_
            if not ok.any():
                continue
            zmin = np.minimum(z0[ok], z1[ok])
            dz = np.abs(z0[ok] - z1[ok]) / np.maximum(zmin, 1e-4)
            jump = dz > (0.04 * step)
            dot = np.clip((n0[ok] * n1[ok]).sum(axis=-1), -1.0, 1.0)
            ang = np.degrees(np.arccos(dot))
            bins = np.searchsorted(DEG_EDGES, ang)
            bins = np.where(jump, 5, bins)
            counts += np.bincount(bins, minlength=6)
        scale_hists.append(counts.tolist())

    flat_o = obuf[valid]
    flat_p = pbuf[valid]
    flat_n = nbuf[valid]
    u_oids, counts_o = np.unique(flat_o, return_counts=True)
    obj_total_px = 0
    nonplanar_px = 0
    w_non_conv = 0.0
    w_non_quad = 0.0
    w_prim_blob = 0.0
    n_nonplanar_objs = 0
    for oid, cnt in zip(u_oids, counts_o):
        cnt = int(cnt)
        if cnt < 16:
            continue
        obj_total_px += cnt
        mask = flat_o == oid
        st = analyze_obj_points(flat_p[mask].astype(np.float64), flat_n[mask].astype(np.float64))
        if st is None:
            continue
        if not st["is_planar"]:
            n_nonplanar_objs += 1
            nonplanar_px += cnt
            w_non_conv += cnt * (1.0 - st["convex"])
            w_non_quad += cnt * (1.0 - st["fit"])
            if st["convex"] >= 0.85 and st["fit"] >= 0.80:
                w_prim_blob += cnt

    # Extract 45x80 relief map (canonical multi-scale depth/normal relief descriptor)
    z45 = zbuf[2::4, 2::4].astype(np.float64)
    n45 = nbuf[2::4, 2::4, :3].astype(np.float64)
    ok45 = valid[2::4, 2::4]
    cam_width = float(abs(u1 - u0)) / max(abs(float(cam_z)), 1e-4) if not is_ortho else float(abs(u1 - u0))
    z_valid = z45[ok45]
    depth_span = float(np.percentile(z_valid, 90) - np.percentile(z_valid, 10)) if len(z_valid) >= 16 else 0.0

    return dict(
        frame=fno,
        valid_px=n_valid,
        role_px=role_px,
        n_objs=int(len(u_oids)),
        n_nonplanar_objs=n_nonplanar_objs,
        total_tris=int(total_tris),
        nonplanar_share=round(nonplanar_px / max(obj_total_px, 1), 5),
        non_conv=round(w_non_conv / max(nonplanar_px, 1), 5) if nonplanar_px > 0 else 0.0,
        non_quad=round(w_non_quad / max(nonplanar_px, 1), 5) if nonplanar_px > 0 else 0.0,
        prim_blob=round(w_prim_blob / max(nonplanar_px, 1), 5) if nonplanar_px > 0 else 0.0,
        sculpt_area=round(w_non_quad / max(obj_total_px, 1), 5),
        depth_span=round(depth_span, 4),
        hists=scale_hists,
        empty=False,
        _relief_raw=(z45, n45, ok45, cam_width, bool(is_ortho)),
    )


def _extract_relief_signature(frame_recs: list[dict]) -> dict | None:
    """Compute canonical 12-view relief signature (shape, join, w, den, geo) from 45x80 frustum maps."""
    raws = [r.pop("_relief_raw", None) for r in frame_recs]
    valid_raws = [x for x in raws if x is not None]
    if not valid_raws:
        return None
    # Resample to 12 slots (order-preserving nearest index) matching ref_3d_stats.json
    idxs = [int(round(i * (len(valid_raws) - 1) / 11.0)) if len(valid_raws) > 1 else 0 for i in range(12)]
    z = np.stack([valid_raws[i][0] for i in idxs], axis=0)
    n = np.stack([valid_raws[i][1] for i in idxs], axis=0)
    ok = np.stack([valid_raws[i][2] for i in idxs], axis=0)
    width = np.array([valid_raws[i][3] for i in idxs], dtype=np.float64)
    ortho = np.array([valid_raws[i][4] for i in idxs], dtype=bool)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def _hist(ang_v, dep_v, mask):
        ang = np.searchsorted([5, 10, 20, 40, 80], ang_v)
        dep = np.searchsorted([0.25, 0.5, 1.0, 2.0, 4.0], dep_v)
        ids = (ang * 6 + dep + 36 * np.arange(len(z))[:, None, None])[mask]
        return np.bincount(ids, minlength=36 * len(z)).reshape(len(z), 36)

    out_s, out_j, out_w = [], [], []
    for step in (1, 3, 8):
        for ax in (1, 2):
            a, b = [slice(None)] * 3, [slice(None)] * 3
            a[ax] = slice(None, -step)
            b[ax] = slice(step, None)
            a, b = tuple(a), tuple(b)
            diff = np.abs(z[a] - z[b])
            scale = width[:, None, None] * step / 80.0 * np.where(ortho[:, None, None], 1.0, np.minimum(z[a], z[b]))
            depth = diff / np.maximum(1e-8, scale)
            angle = np.rad2deg(np.arccos(np.clip((n[a] * n[b]).sum(-1), -1.0, 1.0)))
            m_ok = ok[a] & ok[b]
            sig = m_ok & ((angle >= 5.0) | (depth >= 1.0))
            out_s.append(_hist(angle, depth, sig))
            out_w.append(sig.sum((1, 2)))
            if step <= 3:
                joint = m_ok & (depth < 1.6) & (angle >= 15.0)
                cross = 3 - ax
                adj = np.roll(joint, 1, cross)
                tail = np.roll(joint, -1, cross)
                sl = [slice(None)] * 3
                sl[cross] = 0
                adj[tuple(sl)] = False
                sl[cross] = -1
                tail[tuple(sl)] = False
                out_j.append(_hist(angle, depth, joint & (adj | tail)))

    shape = np.stack(out_s, axis=1)
    join = np.stack(out_j, axis=1)
    w = np.stack(out_w, axis=1)
    den = ok.sum((1, 2)).astype(np.float64)
    cov = den / float(45 * 80)
    geo = np.stack([cov, cov, cov], axis=1)
    return {
        "shape": shape.tolist(),
        "join": join.tolist(),
        "w": w.tolist(),
        "den": den.tolist(),
        "geo": geo.tolist(),
    }


def _compute_base_scene_60(scene, role_objs: set[str], frame_recs: list[dict]) -> float:
    """Compute real 60-point Blender macro scene engineering score (layout, layering, lighting, PBR, cleanliness)."""
    valid_fs = [f for f in frame_recs if f and not f.get("empty") and f.get("valid_px", 0) >= 64]
    if not valid_fs:
        return 0.0

    # 1. Frustum fill & object diversity (15 pts)
    mean_cov = float(np.mean([f["valid_px"] / float(W * H) for f in valid_fs]))
    mean_objs = float(np.mean([f["n_objs"] for f in valid_fs]))
    s_cov = min(1.0, mean_cov / 0.55)
    s_objs = min(1.0, math.log1p(mean_objs) / math.log1p(8.0))
    pts_layout = 15.0 * (0.55 * s_cov + 0.45 * s_objs)

    # 2. Depth layering & non-planar structural props (15 pts)
    mean_span = float(np.mean([f.get("depth_span", 0.0) for f in valid_fs]))
    mean_np_objs = float(np.mean([f.get("n_nonplanar_objs", 0) for f in valid_fs]))
    s_dep = min(1.0, mean_span / 3.0)
    s_np = min(1.0, mean_np_objs / 3.0)
    pts_layer = 15.0 * (0.50 * s_dep + 0.50 * s_np)

    # 3. Lighting, world & active camera completeness (10 pts)
    has_cam = scene.camera is not None or any(o.type == "CAMERA" for o in scene.objects)
    has_light = any(o.type == "LIGHT" and not o.hide_render for o in scene.objects)
    has_world = bool(scene.world and scene.world.use_nodes and scene.world.node_tree)
    pts_light = (3.0 if has_cam else 0.0) + (4.5 if has_light else 0.0) + (2.5 if has_world else 0.0)

    # 4. Scene PBR shaders, textures & UV coverage (12 pts)
    sc_meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o.name not in role_objs]
    mat_ok = 0
    uv_or_proc = 0
    uniq_mats = set()
    for m in sc_meshes[:250]:
        me = m.data
        has_uv = bool(me and getattr(me, "uv_layers", None) and len(me.uv_layers) > 0)
        has_pbr = False
        has_proc = False
        for sl in m.material_slots:
            mat = sl.material
            if mat is None:
                continue
            uniq_mats.add(mat.name)
            if mat.use_nodes and mat.node_tree:
                for nd in mat.node_tree.nodes:
                    if nd.type in ("BSDF_PRINCIPLED", "BSDF_GLASS", "EMISSION", "BSDF_DIFFUSE", "BSDF_GLOSSY"):
                        has_pbr = True
                    if nd.type in ("TEX_IMAGE", "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "BUMP", "NORMAL_MAP"):
                        has_proc = True
        if has_pbr:
            mat_ok += 1
        if has_uv or has_proc:
            uv_or_proc += 1
    nsm = max(1, len(sc_meshes[:250]))
    pts_mat = 12.0 * (0.45 * (mat_ok / nsm) + 0.35 * (uv_or_proc / nsm) + 0.20 * min(1.0, len(uniq_mats) / 5.0))

    # 5. Scene geometry richness / cleanliness (8 pts)
    mean_tris = float(np.mean([f.get("total_tris", 0) for f in valid_fs]))
    pts_geo = 8.0 * min(1.0, math.log1p(mean_tris) / math.log1p(8000.0))

    return round(float(np.clip(pts_layout + pts_layer + pts_light + pts_mat + pts_geo, 0.0, 60.0)), 4)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    out_json = argv[0]
    frames = [int(x) for x in argv[1].split(",") if x.strip()]
    role_groups = json.loads(argv[2]) if len(argv) > 2 else []

    scene = bpy.context.scene
    if scene.camera is None and not any(o.type == "CAMERA" for o in scene.objects):
        for sc_cand in bpy.data.scenes:
            if sc_cand.camera is not None or any(o.type == "CAMERA" for o in sc_cand.objects):
                scene = sc_cand
                break

    role_objs = _collect_role_objects(scene, role_groups)
    lib = _load_lib()
    frame_recs = [rasterize_frame(scene, lib, role_objs, f) for f in frames]
    relief = _extract_relief_signature(frame_recs)
    base_scene_60 = _compute_base_scene_60(scene, role_objs, frame_recs)
    out = dict(frames=frame_recs, relief=relief, base_scene_60=base_scene_60)
    Path(out_json).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
