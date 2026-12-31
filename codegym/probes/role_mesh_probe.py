"""Headless Blender 5.2.2 Character Mesh Geometry & Normal-Curvature Probe.

Extracts evaluated triangle meshes for every `ROLE_*` collection (or explicitly
specified collections) and computes connected-component anti-primitive stats
(`mesh_probe.so`) plus 12-view orthographic geometric face-normal histograms
(`normal_curvature.so`).

Usage:
    blender --background --factory-startup submission.blend \
        --python codegym/probes/role_mesh_probe.py -- out.json 1
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
import tempfile
from pathlib import Path

try:
    import bpy
except ImportError:
    bpy = None
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from codegym.eval.asset3d import extract_component_freeform
from codegym.native_libs import load_mesh_probe, load_normal_curvature


def component_stats(v: np.ndarray, t: np.ndarray, labels: np.ndarray, exp: np.ndarray) -> dict:
    """Compute per-component area, convexity, and ellipsoid-fit statistics."""
    tri = v[t]
    c = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(c, axis=1)
    norms = c / np.maximum(2.0 * area[:, None], 1e-15)
    cents = tri.mean(axis=1)
    ids, _ = np.unique(labels, return_counts=True)
    components = {}
    for cid in ids:
        idx = np.where(labels == cid)[0]
        if len(idx) < 4:
            continue
        a_tot = float(area[idx].sum())
        p = cents[idx]
        n = norms[idx]
        sub_tri = tri[idx]
        step = max(1, len(idx) // 500)
        sample_n = n[::step]
        sample_p = p[::step]
        sim = np.abs(np.clip(sample_n @ n.T, -1.0, 1.0))
        cap = float(np.max((sim > math.cos(math.radians(4.0))).mean(1)))
        iso = np.linalg.eigvalsh(n.T @ n / len(n))
        rad = np.ptp(p, axis=0)
        size = float(np.linalg.norm(rad))
        dp = sample_n @ p.T - np.sum(sample_n * sample_p, axis=1)[:, None]
        viol = np.minimum(dp.max(1), -dp.min(1)) / max(1e-12, size)
        convex = float(np.mean(np.clip(1.0 - viol / 0.025, 0.0, 1.0)))
        fit, err, nag = 0.0, 1.0, 0.0
        if len(idx) >= 12 and size > 1e-12:
            y = sub_tri.reshape(-1, 3)
            mu = y.mean(0)
            y_sub = (y - mu)[:: max(1, len(y) // 4000)]
            U, S, Vt = np.linalg.svd(y_sub, full_matrices=False)
            if S[2] > S[0] * 1e-4:
                trans = Vt.T * (math.sqrt(len(U)) / S)
                a, b, d = (y_sub @ trans).T
                F = np.stack([a * a, b * b, d * d, 2 * a * b, 2 * a * d, 2 * b * d, a, b, d], axis=1)
                co, *_ = np.linalg.lstsq(F[::2], np.ones(len(F[::2])), rcond=1e-7)
                A = np.array([[co[0], co[3], co[4]], [co[3], co[1], co[5]], [co[4], co[5], co[2]]])
                if np.linalg.eigvalsh(A)[0] > 1e-4:
                    err = float(np.sqrt(np.mean((F[1::2] @ co - 1.0) ** 2)))
                    grad = (2.0 * ((p - mu) @ trans) @ A + co[6:]) @ trans.T
                    nag = float(np.mean(np.abs((grad * n).sum(1)) / np.maximum(1e-12, np.linalg.norm(grad, axis=1))))
                    fit = max(0.0, 1.0 - err / 0.10) * max(0.0, (nag - 0.90) / 0.10)
        components[str(int(cid))] = [a_tot, int(len(idx)), cap, float(iso[0]), convex, fit, err, nag]
    return dict(
        regions=len(ids),
        unresolved=0,
        components=components,
        pairs=[],
        diag=float(np.sqrt(exp.sum() / 12.0) / 256.0),
    )


def _collect_collection_meshes(coll, deps):
    vs, ts = [], []
    off = 0

    def walk(c):
        nonlocal off
        for o in c.objects:
            if o.type != "MESH" or o.hide_render:
                continue
            ev = o.evaluated_get(deps)
            me = ev.to_mesh(preserve_all_data_layers=False)
            if me is None or len(me.polygons) == 0:
                if me is not None:
                    ev.to_mesh_clear()
                continue
            if len(me.loop_triangles) == 0:
                me.calc_loop_triangles()
            nv, nt = len(me.vertices), len(me.loop_triangles)
            if nv > 0 and nt > 0:
                v = np.empty(nv * 3, dtype=np.float32)
                me.vertices.foreach_get("co", v)
                v = v.reshape(nv, 3)
                mw = np.asarray(ev.matrix_world, dtype=np.float32)
                v = (v @ mw[:3, :3].T) + mw[:3, 3]
                t = np.empty(nt * 3, dtype=np.int32)
                me.loop_triangles.foreach_get("vertices", t)
                vs.append(v)
                ts.append(t.reshape(nt, 3) + off)
                off += nv
            ev.to_mesh_clear()
        for ch in c.children:
            walk(ch)

    walk(coll)
    if not vs:
        return None, None
    return np.ascontiguousarray(np.vstack(vs), dtype=np.float32), np.ascontiguousarray(np.vstack(ts), dtype=np.int32)


def _all_coll_objects(coll):
    objs = list(coll.objects)
    for ch in coll.children:
        objs.extend(_all_coll_objects(ch))
    return objs


def _is_default_cube(obj) -> bool:
    if obj.type != "MESH" or obj.material_slots or obj.modifiers:
        return False
    me = obj.data
    if me is None or len(me.polygons) != 6 or len(me.vertices) != 8:
        return False
    return all(len(p.vertices) == 4 for p in me.polygons)


def _inspect_role_engineering(coll, scene, frame: int, v: np.ndarray, t: np.ndarray, regions: int) -> dict:
    """Measure real Blender character engineering axes b_0..b_6 (all normalized in [0, 1])."""
    objs = _all_coll_objects(coll)
    meshes = [o for o in objs if o.type == "MESH" and not o.hide_render]
    arms = [o for o in objs if o.type == "ARMATURE"]
    for m in meshes:
        a = m.find_armature()
        if a is not None and a not in arms:
            arms.append(a)

    # b0: Structural presence & non-placeholder geometry
    all_cube = bool(meshes) and all(_is_default_cube(m) for m in meshes)
    n_tris = int(len(t))
    if all_cube or n_tris < 16:
        b0 = 0.0
    else:
        b0 = float(np.clip(0.55 + 0.25 * min(1.0, math.log1p(n_tris) / math.log1p(2000.0)) + 0.20 * min(1.0, regions / 4.0), 0.0, 1.0))

    # b1 & b2: Live dual-pose rig actuation & zero-drift reset check
    b1 = 0.0
    b2 = 0.0
    rig_info = {"armatures": len(arms), "deform_bones": 0, "actuated": False, "reset_drift": None}
    if arms and meshes:
        arm = max(arms, key=lambda a: len(a.pose.bones) if a.pose else 0)
        deform_pbs = [pb for pb in (arm.pose.bones if arm.pose else []) if getattr(pb.bone, "use_deform", True) and pb.bone.length > 1e-4]
        rig_info["deform_bones"] = len(deform_pbs)
        vg_meshes = [m for m in meshes if len(m.vertex_groups) > 0]
        skin_ratio = len(vg_meshes) / max(1, len(meshes))
        # Pick up to 4 non-root deform bones to actuate cleanly
        test_pbs = [pb for pb in deform_pbs if pb.parent is not None][:4] or deform_pbs[:4]
        if test_pbs:
            scene.frame_set(frame)
            dg0 = bpy.context.evaluated_depsgraph_get()
            v0, _ = _collect_collection_meshes(coll, dg0)
            saved = []
            for pb in test_pbs:
                saved.append((pb, pb.rotation_mode, pb.rotation_quaternion.copy(), pb.rotation_euler.copy()))
                if pb.rotation_mode == "QUATERNION":
                    from mathutils import Quaternion
                    pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion((1.0, 0.0, 0.0), math.radians(22.0))
                else:
                    pb.rotation_euler.x += math.radians(22.0)
            bpy.context.view_layer.update()
            dg1 = bpy.context.evaluated_depsgraph_get()
            v1, _ = _collect_collection_meshes(coll, dg1)
            # Restore exact pose
            for pb, rmode, rq, reul in saved:
                pb.rotation_mode = rmode
                pb.rotation_quaternion = rq
                pb.rotation_euler = reul
            bpy.context.view_layer.update()
            dg2 = bpy.context.evaluated_depsgraph_get()
            v2, _ = _collect_collection_meshes(coll, dg2)

            if v0 is not None and v1 is not None and len(v0) == len(v1) and len(v0) > 0:
                max_disp = float(np.max(np.linalg.norm(v1 - v0, axis=1)))
                rig_info["max_disp"] = round(max_disp, 5)
                if max_disp > 1e-3:
                    rig_info["actuated"] = True
                    bone_factor = min(1.0, len(deform_pbs) / 6.0)
                    b1 = float(np.clip(0.55 + 0.25 * skin_ratio + 0.20 * bone_factor, 0.0, 1.0))
                else:
                    b1 = float(np.clip(0.25 * skin_ratio + 0.15 * min(1.0, len(deform_pbs) / 6.0), 0.0, 0.40))
            if v0 is not None and v2 is not None and len(v0) == len(v2) and len(v0) > 0:
                drift = float(np.max(np.linalg.norm(v2 - v0, axis=1)))
                rig_info["reset_drift"] = round(drift, 6)
                b2 = 1.0 if drift < 1e-3 else float(np.clip(1.0 - drift / 0.05, 0.0, 1.0))
    else:
        # Check for hierarchical multi-part rigid/mechanical rig (animated children/empties)
        has_anim = any(o.animation_data and o.animation_data.action for o in objs)
        has_hier = any(o.parent in objs for o in objs)
        if has_anim and has_hier and len(objs) >= 2:
            b1 = 0.70
            b2 = 0.85
        elif has_anim:
            b1 = 0.40
            b2 = 0.60

    # b3: Topology & surface cleanliness (non-degenerate ratio, smooth normals)
    tri_pts = v[t]
    areas = 0.5 * np.linalg.norm(np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]), axis=1)
    degen_frac = float(np.mean(areas < 1e-10)) if len(areas) > 0 else 1.0
    b3 = float(np.clip(1.0 - degen_frac / 0.10, 0.0, 1.0))

    # b4: UV / procedural coordinate layout
    uv_ok = 0
    mat_ok = 0
    pbr_rich = 0
    n_mats_unique = set()
    for m in meshes:
        me = m.data
        has_uv = bool(me and getattr(me, "uv_layers", None) and len(me.uv_layers) > 0)
        has_proc = False
        has_pbr_node = False
        has_detail_input = False
        for slot in m.material_slots:
            mat = slot.material
            if mat is None:
                continue
            n_mats_unique.add(mat.name)
            if mat.use_nodes and mat.node_tree:
                for nd in mat.node_tree.nodes:
                    if nd.type in ("BSDF_PRINCIPLED", "BSDF_GLASS", "BSDF_ANISOTROPIC", "SUBSURFACE_SCATTERING", "BSDF_HAIR_PRINCIPLED"):
                        has_pbr_node = True
                        for inp_name in ("Base Color", "Roughness", "Normal", "Metallic", "Coat Weight"):
                            inp = nd.inputs.get(inp_name)
                            if inp is not None and inp.is_linked:
                                has_detail_input = True
                    if nd.type in ("TEX_IMAGE", "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_GRADIENT", "BUMP", "NORMAL_MAP"):
                        has_proc = True
        if has_uv or has_proc:
            uv_ok += 1
        if has_pbr_node:
            mat_ok += 1
        if has_detail_input or has_proc:
            pbr_rich += 1

    nm = max(1, len(meshes))
    b4 = float(np.clip(uv_ok / nm, 0.0, 1.0))
    b5 = float(np.clip(0.65 * (mat_ok / nm) + 0.35 * min(1.0, len(n_mats_unique) / 3.0), 0.0, 1.0))
    b6 = float(np.clip(0.65 * (pbr_rich / nm) + 0.35 * (mat_ok / nm), 0.0, 1.0))

    return {
        "b_axes": [round(x, 5) for x in (b0, b1, b2, b3, b4, b5, b6)],
        "rig": rig_info,
        "materials_unique": len(n_mats_unique),
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    out_json = argv[0]
    frame = int(argv[1]) if len(argv) > 1 else 1

    scene = bpy.context.scene
    scene.frame_set(frame)
    deps = bpy.context.evaluated_depsgraph_get()

    seg_lib = load_mesh_probe()
    norm_lib = load_normal_curvature()

    results = {}
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_seg = str(Path(tmpd) / "seg.tmp").encode()
        role_colls = [c for c in bpy.data.collections if c.name.startswith("ROLE_")]
        for col in role_colls:
            v, t = _collect_collection_meshes(col, deps)
            if v is None or len(t) == 0:
                results[col.name] = dict(empty=True, triangles=0)
                continue
            labels = np.empty(len(t), dtype=np.int32)
            exp = np.zeros(len(t), dtype=np.float64)
            seg_lib.detect(v.ctypes.data, len(v), t.ctypes.data, len(t), labels.ctypes.data, exp.ctypes.data, tmp_seg)
            g = component_stats(v, t, labels, exp)
            ff = extract_component_freeform([g])[0] or dict(non_quad=0.0, non_conv=0.0, prim_blob=0.0)

            probe128 = np.zeros((12, 3, 6), dtype=np.float64)
            norm_lib.normals(v.ctypes.data, len(v), t.ctypes.data, len(t), 128, probe128.ctypes.data)
            span = math.sqrt(float(probe128[:, 0, :].sum()) / 24.0)
            res = int(np.clip(round(128 * 160 / max(span, 1.0)), 160, 1536))
            hists = np.zeros((12, 3, 6), dtype=np.float64)
            norm_lib.normals(v.ctypes.data, len(v), t.ctypes.data, len(t), res, hists.ctypes.data)

            eng = _inspect_role_engineering(col, scene, frame, v, t, int(g["regions"]))
            results[col.name] = dict(
                empty=False,
                triangles=int(len(t)),
                regions=int(g["regions"]),
                non_quad=round(float(ff["non_quad"]), 5),
                non_conv=round(float(ff["non_conv"]), 5),
                prim_blob=round(float(ff["prim_blob"]), 5),
                raster_res=res,
                normal_hists=hists.tolist(),
                b_axes=eng["b_axes"],
                rig=eng["rig"],
                materials_unique=eng["materials_unique"],
            )

    Path(out_json).write_text(json.dumps(dict(frame=frame, roles=results), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
