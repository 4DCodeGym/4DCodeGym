"""Headless Blender 5.2.2 probe for 4D Motion kinematics and physics observations."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--task-json", default="")
    ap.add_argument("--condition", default="without_assets")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def _iter_collection_objects(col) -> list:
    objs = list(col.objects)
    for child in col.children:
        objs.extend(_iter_collection_objects(child))
    return objs


def _find_role_objects(scene, role_id: str, role_meta: dict, alias_collection: str | None = None) -> list:
    candidates: list[str] = []
    for c in (alias_collection, role_meta.get("collection"), f"ROLE_{role_id}"):
        if c and c not in candidates:
            candidates.append(str(c))
    for cname in candidates:
        col = bpy.data.collections.get(cname)
        if col is not None:
            return _iter_collection_objects(col)
    low_cands = {c.lower() for c in candidates}
    for c in bpy.data.collections:
        if c.name.lower() in low_cands:
            return _iter_collection_objects(c)
    stems = [role_id.lower()]
    if alias_collection:
        st = alias_collection.lower().removeprefix("role_")
        if st and st not in stems:
            stems.append(st)
    return [
        o for o in scene.objects
        if o.type in ("MESH", "ARMATURE") and any(st in o.name.lower() for st in stems)
    ]


def _world_bbox(objs, depsgraph) -> tuple[Vector, Vector, Vector, float] | None:
    pts = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        eo = o.evaluated_get(depsgraph)
        mw = eo.matrix_world
        for corner in eo.bound_box:
            pts.append(mw @ Vector(corner))
    if not pts:
        for o in objs:
            if o.type == "ARMATURE" and not o.hide_render:
                eo = o.evaluated_get(depsgraph)
                mw = eo.matrix_world
                for corner in eo.bound_box:
                    pts.append(mw @ Vector(corner))
    if not pts:
        return None
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    lo = Vector((min(xs), min(ys), min(zs)))
    hi = Vector((max(xs), max(ys), max(zs)))
    return 0.5 * (lo + hi), lo, hi, float(hi.z - lo.z)


def _role_heading_deg(objs, depsgraph) -> float | None:
    arm = next((o for o in objs if o.type == "ARMATURE"), None)
    target = arm
    if target is None:
        meshes = [o for o in objs if o.type == "MESH" and not o.hide_render]
        if meshes:
            target = max(meshes, key=lambda o: o.dimensions.x * o.dimensions.y * o.dimensions.z)
    if target is None:
        return None
    eo = target.evaluated_get(depsgraph)
    front = (eo.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))).normalized()
    return round(math.degrees(math.atan2(front.x, front.y)), 2)


_JOINT_KEYWORDS = (
    "head", "neck", "spine", "chest", "torso", "hips", "pelvis", "root",
    "shoulder", "collar", "clavicle", "upper_arm", "arm", "elbow", "fore", "forearm", "hand", "wrist",
    "thigh", "leg", "knee", "shin", "calf", "foot", "ankle", "toe", "paw", "claw",
    "wing", "feather", "tail", "jaw", "beak", "ear", "fin", "tentacle",
    "wheel", "rotor", "piston", "turret", "pivot", "hinge", "joint", "flap", "thruster",
)
_FOOT_KEYWORDS = ("foot", "ankle", "toe", "paw", "hoof", "wheel")
_CTRL_SKIP = ("wgt", "hlp", "cs_", "ctrl", "mch", "org", "ik_target", "pole")


def _extract_joints(objs, depsgraph) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Extract world-space joint positions from armatures, with hierarchical rig recovery fallback."""
    joints: dict[str, list[float]] = {}
    feet: dict[str, list[float]] = {}
    arms = [o for o in objs if o.type == "ARMATURE"]
    for arm in arms:
        eo = arm.evaluated_get(depsgraph)
        mw = eo.matrix_world
        for pb in eo.pose.bones:
            n = pb.name.lower()
            if any(sk in n for sk in _CTRL_SKIP):
                continue
            use_deform = getattr(pb.bone, "use_deform", True)
            if any(k in n for k in _JOINT_KEYWORDS) or (use_deform and pb.bone.length > 1e-4):
                head_w = mw @ pb.head
                key = pb.name if len(arms) == 1 else f"{arm.name}:{pb.name}"
                joints[key] = [round(head_w.x, 4), round(head_w.y, 4), round(head_w.z, 4)]
            if any(k in n for k in _FOOT_KEYWORDS) and "ik" not in n:
                tail_w = mw @ pb.tail
                key = pb.name if len(arms) == 1 else f"{arm.name}:{pb.name}"
                feet[key] = [round(tail_w.x, 4), round(tail_w.y, 4), round(tail_w.z, 4)]

    # Rig recovery: if no armature bones were recovered, track hierarchical sub-parts (empties/child meshes)
    if not joints:
        cand_parts = [
            o for o in objs
            if o.type in ("MESH", "EMPTY")
            and not o.hide_render
            and not any(sk in o.name.lower() for sk in _CTRL_SKIP)
        ]
        # Prefer named/hierarchical parts when multiple parts exist
        for o in cand_parts[:48]:
            eo = o.evaluated_get(depsgraph)
            loc = eo.matrix_world.translation
            joints[f"part:{o.name}"] = [round(loc.x, 4), round(loc.y, 4), round(loc.z, 4)]
            if any(k in o.name.lower() for k in _FOOT_KEYWORDS):
                feet[f"part:{o.name}"] = [round(loc.x, 4), round(loc.y, 4), round(loc.z, 4)]
    return joints, feet


def _build_mesh_bvh(objs, depsgraph, max_polys: int = 30000) -> BVHTree | None:
    """Build combined BVH across meshes using strided subsampling for high-poly assets instead of skipping."""
    mesh_objs = [o for o in objs if o.type == "MESH" and not o.hide_render]
    if not mesh_objs:
        return None
    per_obj_cap = max(1500, max_polys // max(1, len(mesh_objs)))
    verts = []
    polys = []
    offset = 0
    for o in mesh_objs:
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        if me is None or len(me.polygons) == 0:
            if me is not None:
                eo.to_mesh_clear()
            continue
        mw = eo.matrix_world
        n_p = len(me.polygons)
        stride = max(1, math.ceil(n_p / per_obj_cap))
        if stride == 1:
            for v in me.vertices:
                verts.append(mw @ v.co)
            for p in me.polygons:
                if len(p.vertices) >= 3:
                    v0 = p.vertices[0] + offset
                    for k in range(1, len(p.vertices) - 1):
                        polys.append((v0, p.vertices[k] + offset, p.vertices[k + 1] + offset))
            offset += len(me.vertices)
        else:
            local_map: dict[int, int] = {}
            for idx in range(0, n_p, stride):
                p = me.polygons[idx]
                if len(p.vertices) < 3:
                    continue
                mapped = []
                for vi in p.vertices:
                    nv = local_map.get(vi)
                    if nv is None:
                        nv = offset
                        local_map[vi] = nv
                        verts.append(mw @ me.vertices[vi].co)
                        offset += 1
                    mapped.append(nv)
                v0 = mapped[0]
                for k in range(1, len(mapped) - 1):
                    polys.append((v0, mapped[k], mapped[k + 1]))
        eo.to_mesh_clear()
        if len(polys) >= max_polys * 2:
            break
    if not polys:
        return None
    return BVHTree.FromPolygons(verts, polys, all_triangles=True)


def _lowest_mesh_points(objs, depsgraph, lo_z: float, h_val: float, max_pts: int = 8) -> list[Vector]:
    """Sample actual lowest surface vertices of the role (near feet/base) for accurate ground/sink probing."""
    band_z = lo_z + max(0.03 * max(h_val, 0.2), 0.02)
    pts: list[Vector] = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        if me is None:
            continue
        mw = eo.matrix_world
        stride = max(1, len(me.vertices) // 400)
        for idx in range(0, len(me.vertices), stride):
            wco = mw @ me.vertices[idx].co
            if wco.z <= band_z:
                pts.append(wco)
        eo.to_mesh_clear()
    if not pts:
        return []
    pts.sort(key=lambda v: v.z)
    step = max(1, len(pts) // max_pts)
    return pts[::step][:max_pts]


def _segment_pierce_depth(bvh: BVHTree | None, objs_a, depsgraph, lo_z: float, h_val: float) -> float:
    """Canonical bone-segment pierce depth against scene/other-role BVH (excludes feet resting on floor)."""
    if bvh is None:
        return 0.0
    foot_cut = lo_z + 0.16 * max(h_val, 0.2)
    segs: list[tuple[Vector, Vector]] = []
    arms = [o for o in objs_a if o.type == "ARMATURE"]
    for arm in arms:
        eo = arm.evaluated_get(depsgraph)
        mw = eo.matrix_world
        for pb in eo.pose.bones:
            n = pb.name.lower()
            if any(sk in n for sk in _CTRL_SKIP) or any(k in n for k in ("foot", "toe", "ankle")):
                continue
            if not getattr(pb.bone, "use_deform", True):
                continue
            a = mw @ pb.head
            b = mw @ pb.tail
            if a.z < foot_cut and b.z < foot_cut:
                continue
            vec = b - a
            if vec.length < 0.04:
                continue
            segs.append((a + 0.15 * vec, b - 0.15 * vec))
    if not segs:
        bb = _world_bbox(objs_a, depsgraph)
        if bb is not None:
            c, lo, hi, hv = bb
            z_mid = lo.z + 0.55 * hv
            dx = 0.25 * (hi.x - lo.x)
            dy = 0.25 * (hi.y - lo.y)
            segs = [
                (Vector((c.x, c.y, lo.z + 0.25 * hv)), Vector((c.x, c.y, lo.z + 0.85 * hv))),
                (Vector((c.x - dx, c.y, z_mid)), Vector((c.x + dx, c.y, z_mid))),
                (Vector((c.x, c.y - dy, z_mid)), Vector((c.x, c.y + dy, z_mid))),
            ]

    limb_r = max(0.03, 0.045 * max(h_val, 0.3))
    max_d = 0.0
    for a, b in segs[:40]:
        vec = b - a
        seg_len = vec.length
        if seg_len < 1e-4:
            continue
        direction = vec / seg_len
        h_loc, _, _, h_dist = bvh.ray_cast(a, direction, seg_len)
        if h_loc is not None and h_dist is not None:
            depth = min(float(h_dist), float(seg_len - h_dist))
            if depth > limb_r and depth > max_d:
                max_d = depth
    return round(max_d, 4)


def _overlap_depth(bvh_a: BVHTree | None, bvh_b: BVHTree | None, objs_a, depsgraph, lo_z: float = 0.0, h_val: float = 1.0) -> float:
    if bvh_a is None or bvh_b is None or not bvh_a.overlap(bvh_b):
        return 0.0
    return _segment_pierce_depth(bvh_b, objs_a, depsgraph, lo_z, h_val)


def main() -> None:
    args = _parse_args()
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    scene = bpy.context.scene
    fps = float(rubric.get("fps") or scene.render.fps or 24)
    f0, f1 = int(rubric["frames"][0]), int(rubric["frames"][1])
    step = max(1, int(args.step))
    roles_cfg = rubric.get("roles", {})
    task_aliases: dict[str, str] = {}
    if args.task_json and Path(args.task_json).is_file():
        tj = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
        for r_id, r_info in (tj.get("roles") or {}).items():
            if isinstance(r_info, dict) and r_info.get("collection"):
                task_aliases[str(r_id)] = str(r_info["collection"])

    role_objs = {
        r: _find_role_objects(scene, r, meta, alias_collection=task_aliases.get(r))
        for r, meta in roles_cfg.items()
    }
    role_obj_set = {o for objs in role_objs.values() for o in objs}
    scene_objs = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o not in role_obj_set]

    marker_cams = {int(mk.frame): mk.camera for mk in scene.timeline_markers if mk.camera is not None}
    sorted_mk = sorted(marker_cams.keys())

    def active_camera_at(frame: int):
        cam = scene.camera
        for mf in sorted_mk:
            if mf <= frame:
                cam = marker_cams[mf]
            else:
                break
        return cam

    frames_out = []
    cam_cuts_s = []
    prev_cam_name = None
    prev_cam_loc = None
    prev_feet: dict[str, dict[str, list[float]]] = {}
    rest_lengths: dict[str, dict[str, float]] = {}

    for f in range(f0, f1 + 1, step):
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        t_s = round((f - f0) / fps, 4)
        cam = active_camera_at(f)
        cam_info = None
        if cam is not None:
            ec = cam.evaluated_get(dg)
            mw = ec.matrix_world
            loc = mw.translation
            fwd = (mw.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            up = (mw.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
            focal = float(getattr(ec.data, "lens", 35.0))
            cam_info = {
                "name": cam.name,
                "loc": [round(loc.x, 4), round(loc.y, 4), round(loc.z, 4)],
                "fwd": [round(fwd.x, 5), round(fwd.y, 5), round(fwd.z, 5)],
                "up": [round(up.x, 5), round(up.y, 5), round(up.z, 5)],
                "focal": round(focal, 2),
            }
            if prev_cam_name is not None:
                if cam.name != prev_cam_name:
                    cam_cuts_s.append(t_s)
                elif prev_cam_loc is not None and (loc - prev_cam_loc).length > 3.5:
                    cam_cuts_s.append(t_s)
            prev_cam_name = cam.name
            prev_cam_loc = loc.copy()

        scene_bvh = _build_mesh_bvh(scene_objs, dg) if scene_objs else None
        role_bvhs = {r: _build_mesh_bvh(objs, dg, max_polys=12000) for r, objs in role_objs.items()}

        subj_out = {}
        phys_out = {}
        for r, objs in role_objs.items():
            bb = _world_bbox(objs, dg)
            if bb is None:
                continue
            center, lo, hi, h_val = bb
            yaw = _role_heading_deg(objs, dg)
            joints, feet = _extract_joints(objs, dg)

            screen = None
            screen_in = False
            proj_h = 0.0
            if cam is not None:
                p_c = world_to_camera_view(scene, cam, center)
                p_lo = world_to_camera_view(scene, cam, Vector((center.x, center.y, lo.z)))
                p_hi = world_to_camera_view(scene, cam, Vector((center.x, center.y, hi.z)))
                if p_c.z > 0.05:
                    screen = [round(float(p_c.x), 4), round(float(p_c.y), 4)]
                    screen_in = bool(-0.05 <= p_c.x <= 1.05 and -0.05 <= p_c.y <= 1.05)
                    proj_h = round(abs(float(p_hi.y - p_lo.y)), 4)

            # Canonical ground/support & sink probing using actual lowest role mesh points
            low_pts = _lowest_mesh_points(objs, dg, lo.z, h_val, max_pts=8)
            if not low_pts:
                low_pts = [Vector((center.x, center.y, lo.z))]
            if feet:
                for fpos in list(feet.values())[:4]:
                    low_pts.append(Vector((fpos[0], fpos[1], fpos[2])))

            support_gaps: list[tuple[float, float]] = []
            sink_vals: list[float] = []
            if scene_bvh is not None:
                for pt in low_pts:
                    ray_z = pt.z + min(0.25 * max(h_val, 0.2), 0.30)
                    h_loc, h_norm, _, _ = scene_bvh.ray_cast(
                        Vector((pt.x, pt.y, ray_z)), Vector((0.0, 0.0, -1.0)), h_val + 10.0
                    )
                    if h_loc is not None and h_norm is not None and h_norm.z > 0.3:
                        support_gaps.append((pt.z - float(h_loc.z), float(h_loc.z)))
                max_sink_ray = min(0.28 * max(h_val, 0.25), 0.40)
                for pt in low_pts:
                    h_loc, h_norm, _, _ = scene_bvh.ray_cast(
                        Vector((pt.x, pt.y, pt.z + 1e-4)), Vector((0.0, 0.0, 1.0)), max_sink_ray
                    )
                    if h_loc is not None and h_norm is not None and h_norm.z > 0.3:
                        sink_vals.append(float(h_loc.z - pt.z))
                    else:
                        sink_vals.append(0.0)

            if support_gaps:
                pos_gaps = [g for g in support_gaps if g[0] >= -0.02]
                best_gap, ground_z = min(pos_gaps, key=lambda x: abs(x[0])) if pos_gaps else min(support_gaps, key=lambda x: abs(x[0]))
            else:
                ground_z = 0.0
                best_gap = float(lo.z - ground_z)

            clearance = float(best_gap)
            sink_vals.sort()
            sink_d = sink_vals[len(sink_vals) // 2] if sink_vals else 0.0
            if sink_d == 0.0 and not support_gaps and lo.z < -0.02:
                sink_d = max(0.0, -float(lo.z))
            sink_d = round(sink_d, 4)
            float_gap = round(max(0.0, clearance) if sink_d == 0.0 else 0.0, 4)
            scene_pen = _overlap_depth(role_bvhs.get(r), scene_bvh, objs, dg, lo_z=lo.z, h_val=h_val)

            dt_s = max(float(step) / max(fps, 1.0), 1e-4)
            skate_speed_thresh = 0.95 * max(h_val, 0.5)  # step-invariant m/s threshold
            skate = False
            if feet and r in prev_feet and clearance < 0.08 * max(h_val, 0.5):
                for fn, fpos in feet.items():
                    if fn in prev_feet[r]:
                        pf = prev_feet[r][fn]
                        if abs(fpos[2] - ground_z) < 0.08 and abs(pf[2] - ground_z) < 0.08:
                            if math.hypot(fpos[0] - pf[0], fpos[1] - pf[1]) / dt_s > skate_speed_thresh:
                                skate = True
                                break
            prev_feet[r] = feet

            joint_drift = 0.0
            arm = next((o for o in objs if o.type == "ARMATURE"), None)
            if arm is not None:
                eo = arm.evaluated_get(dg)
                mw = eo.matrix_world
                rlen = rest_lengths.setdefault(r, {})
                for pb in eo.pose.bones:
                    cur_l = ((mw @ pb.tail) - (mw @ pb.head)).length
                    if pb.name not in rlen:
                        rlen[pb.name] = cur_l
                    elif rlen[pb.name] > 0.03:
                        ratio_err = abs(cur_l - rlen[pb.name]) / rlen[pb.name]
                        if ratio_err > joint_drift:
                            joint_drift = ratio_err

            subj_out[r] = {
                "visible": screen_in,
                "screen_in": screen_in,
                "center": [round(center.x, 4), round(center.y, 4), round(center.z, 4)],
                "height": round(h_val, 4),
                "screen": screen,
                "proj_h": proj_h,
                "facing_yaw_deg": yaw,
                "joints": joints,
            }
            phys_out[r] = {
                "height": round(h_val, 4),
                "sink": sink_d,
                "float": float_gap,
                "scene": scene_pen,
                "skate": skate,
                "joint_drift": round(joint_drift, 4),
            }

        pen_pairs = {}
        r_list = sorted(role_objs.keys())
        for i in range(len(r_list)):
            for j in range(i + 1, len(r_list)):
                ra, rb = r_list[i], r_list[j]
                d_pen = _overlap_depth(role_bvhs.get(ra), role_bvhs.get(rb), role_objs[ra], dg)
                if d_pen > 0.0:
                    pen_pairs[f"{ra}__{rb}"] = d_pen

        frames_out.append({
            "f": f,
            "t": t_s,
            "cam": cam_info,
            "subj": subj_out,
            "phys": phys_out,
            "pen": pen_pairs,
        })

    result = {
        "schema": "codegym/motion-probe-v1",
        "fps": fps,
        "f0": f0,
        "f1": f1,
        "step": step,
        "roles": sorted(role_objs.keys()),
        "cam_cuts_s": cam_cuts_s,
        "frames": frames_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
