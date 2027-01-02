"""Headless Blender 3D rigid-body physics probe for scenes #41-#52."""
import bpy
import json
import math
import os
import sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from registry import SCENES, normalize_scene_id

FX_KEYWORDS = ("dust", "smoke", "fog", "mist", "particle", "cloud", "volume")
FLEX_KEYWORDS = ("dust", "smoke", "fog", "mist", "particle", "trebuchet", "rig", "animated", "rope", "sling", "string", "wire", "cord", "cable")


def eval_world_verts(obj, deps, max_sample=180):
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    if me is None or len(me.vertices) == 0:
        if me is not None:
            ev.to_mesh_clear()
        return np.zeros((0, 3), dtype=np.float64), 0
    n = len(me.vertices)
    stride = max(1, n // max_sample)
    mw = ev.matrix_world
    pts = np.array([mw @ me.vertices[i].co for i in range(0, n, stride)], dtype=np.float64)
    ev.to_mesh_clear()
    return pts, n


def build_shrunk_mesh_bvh(obj, deps, shrink=0.84, max_polys=1800):
    """
    Build world-space BVHTree shrunk toward centroid by `shrink` (16% contact margin).
    NEVER falls back to solid 8-corner OBB on large/hollow meshes (strides polygons cleanly instead).
    """
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    if me is None or len(me.vertices) < 4 or len(me.polygons) == 0:
        if me is not None:
            ev.to_mesh_clear()
        return None, None, None
    mw = ev.matrix_world
    n_v = len(me.vertices)
    n_p = len(me.polygons)
    if n_p <= max_polys:
        wverts = [mw @ v.co for v in me.vertices]
        center = sum(wverts, Vector((0, 0, 0))) / float(n_v)
        verts = [center + (v - center) * shrink for v in wverts]
        polys = [tuple(p.vertices) for p in me.polygons]
    else:
        # Deterministic strided polygon subset preserving actual surface shell (never solidifies hollow rings!)
        stride = max(1, n_p // max_polys)
        used = {}
        verts_raw = []
        polys = []
        for pi in range(0, n_p, stride):
            poly = me.polygons[pi]
            new_p = []
            for vi in poly.vertices:
                if vi not in used:
                    used[vi] = len(verts_raw)
                    verts_raw.append(mw @ me.vertices[vi].co)
                new_p.append(used[vi])
            polys.append(tuple(new_p))
        if len(verts_raw) < 4:
            ev.to_mesh_clear()
            return None, None, None
        center = sum(verts_raw, Vector((0, 0, 0))) / float(len(verts_raw))
        verts = [center + (v - center) * shrink for v in verts_raw]
    ev.to_mesh_clear()
    bmin = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    bmax = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    return BVHTree.FromPolygons(verts, polys), bmin, bmax


def aabb_overlap(min1, max1, min2, max2):
    return (min1.x <= max2.x and max1.x >= min2.x and
            min1.y <= max2.y and max1.y >= min2.y and
            min1.z <= max2.z and max1.z >= min2.z)


def kabsch_rotation(P, Q):
    if len(P) < 3 or len(P) != len(Q):
        return np.eye(3)
    pc = P - P.mean(axis=0)
    qc = Q - Q.mean(axis=0)
    H = pc.T @ qc
    try:
        U, _, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return np.eye(3)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R


def rotmat_to_rotvec(R):
    tr = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) * 0.5))
    ang = math.acos(tr)
    if ang < 1e-6:
        return np.zeros(3, dtype=np.float64)
    denom = 2.0 * math.sin(ang)
    if abs(denom) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / denom
    return axis * ang


def intrinsic_shape(pts):
    if len(pts) < 4:
        return {"radius": 0.0, "sv": [0.0, 0.0, 0.0], "sphericity": 0.0, "elongation": 0.0}
    c = pts.mean(axis=0)
    centered = pts - c
    dists = np.linalg.norm(centered, axis=1)
    r98 = float(np.percentile(dists, 98))
    _, sv, _ = np.linalg.svd(centered, full_matrices=False)
    sv = np.sort(sv)[::-1]
    return {
        "radius": r98,
        "sv": [float(sv[0]), float(sv[1]), float(sv[2])],
        "sphericity": float(sv[2] / max(1e-6, sv[0])),
        "elongation": float(sv[0] / max(1e-6, sv[1])),
    }


def is_candidate_dynamic(obj, coll_obj_names):
    if obj.type != "MESH" or obj.hide_render:
        return False
    if obj.name in coll_obj_names:
        return True
    if obj.get("eval_role"):
        return True
    if obj.animation_data and (obj.animation_data.action or obj.animation_data.drivers):
        return True
    if obj.rigid_body and obj.rigid_body.type == "ACTIVE":
        return True
    if any(m.type in ("NODES", "MESH_CACHE", "MESH_SEQUENCE_CACHE", "ARMATURE") for m in obj.modifiers):
        return True
    if obj.parent is not None:
        p = obj.parent
        depth = 0
        while p is not None and depth < 6:
            if (p.animation_data and (p.animation_data.action or p.animation_data.drivers)) or (p.rigid_body and p.rigid_body.type == "ACTIVE"):
                return True
            p = p.parent
            depth += 1
    return False


def locate_and_track(scene_id, sc, deps, sample_count=26):
    cfg = SCENES[scene_id]
    expected = cfg["expected_collections"]
    bound = {}
    tiers = {}

    coll_obj_names = set()
    for role, coll_candidates in expected.items():
        if role == "scene":
            continue
        for cname in coll_candidates:
            if cname in bpy.data.collections:
                objs = [o for o in bpy.data.collections[cname].all_objects if o.type == "MESH" and not o.hide_render]
                if objs:
                    bound[role] = [o.name for o in objs]
                    tiers[role] = f"Tier1_Collection({cname})"
                    coll_obj_names.update(bound[role])
                    break

    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            er = o.get("eval_role")
            if isinstance(er, str) and er in expected and er not in bound:
                bound.setdefault(er, []).append(o.name)
                tiers[er] = "Tier2_EvalRoleAttr"
                coll_obj_names.add(o.name)

    f0, f1 = sc.frame_start, sc.frame_end
    fps = sc.render.fps / (sc.render.fps_base or 1.0)
    candidates = [o for o in sc.objects if is_candidate_dynamic(o, coll_obj_names)]

    anchor_fs = sorted(set(int(round(f0 + k * (f1 - f0 - 1) / max(1, sample_count - 1))) for k in range(sample_count)))
    if len(candidates) > 75:
        sc.frame_set(f0); deps.update()
        p_start = {o.name: o.evaluated_get(deps).matrix_world.to_translation().copy() for o in candidates}
        sc.frame_set(f1); deps.update()
        disp_rank = []
        for o in candidates:
            d = (o.evaluated_get(deps).matrix_world.to_translation() - p_start[o.name]).length
            disp_rank.append((o.name in coll_obj_names, d, o))
        disp_rank.sort(key=lambda x: (x[0], x[1]), reverse=True)
        candidates = [x[2] for x in disp_rank[:70]]

    cand_set = {o.name for o in candidates}
    statics = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and o.name not in cand_set][:12]
    parent_map = {o.name: (o.parent.name if o.parent else None) for o in candidates}

    tracks = {
        o.name: {
            "frames": [], "pos": [], "up_w": [], "omega": [], "rms_r": [], "sv": [],
            "radius": 0.0, "sphericity": 0.0, "elongation": 0.0,
        }
        for o in candidates
    }
    static_p0 = {}
    static_max_drift = 0.0

    # Armature pose-bone tracking (for trebuchet / articulated rigs like #49)
    armatures = [o for o in sc.objects if o.type == "ARMATURE"]
    bone_q0 = {}
    bone_max_ang = {}
    bone_cum_ang = {}
    bone_prev_q = {}

    # Dynamic interpenetration records per frame (filtered afterward by rigidly-locked sub-parts)
    raw_frame_overlaps = []  # list of sets of (name1, name2)

    for fi, f in enumerate(anchor_fs):
        sc.frame_set(f)
        deps.update()
        if fi == 0:
            for so in statics:
                static_p0[so.name] = so.evaluated_get(deps).matrix_world.to_translation().copy()
            for a in armatures:
                ev = a.evaluated_get(deps)
                for pb in ev.pose.bones:
                    k = f"{a.name}:{pb.name}"
                    q = (ev.matrix_world @ pb.matrix).to_quaternion().copy()
                    bone_q0[k] = q
                    bone_prev_q[k] = q
                    bone_max_ang[k] = 0.0
                    bone_cum_ang[k] = 0.0
        else:
            if fi == len(anchor_fs) - 1:
                for so in statics:
                    if so.name in static_p0:
                        d = (so.evaluated_get(deps).matrix_world.to_translation() - static_p0[so.name]).length
                        static_max_drift = max(static_max_drift, float(d))
            for a in armatures:
                ev = a.evaluated_get(deps)
                for pb in ev.pose.bones:
                    k = f"{a.name}:{pb.name}"
                    if k in bone_q0:
                        q = (ev.matrix_world @ pb.matrix).to_quaternion().copy()
                        bone_max_ang[k] = max(bone_max_ang[k], math.degrees(bone_q0[k].rotation_difference(q).angle))
                        bone_cum_ang[k] += math.degrees(bone_prev_q[k].rotation_difference(q).angle)
                        bone_prev_q[k] = q

        pts_cur = {}
        bvhs = []
        for o in candidates:
            pts, _ = eval_world_verts(o, deps, max_sample=140)
            if len(pts) < 4:
                continue
            c = pts.mean(axis=0)
            shp = intrinsic_shape(pts)
            tr = tracks[o.name]
            tr["frames"].append(f)
            tr["pos"].append(c)
            ev = o.evaluated_get(deps)
            up_v = ev.matrix_world.to_quaternion() @ Vector((0, 0, 1))
            tr["up_w"].append(np.array([up_v.x, up_v.y, up_v.z], dtype=np.float64))
            rms_r = float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1))))
            tr["rms_r"].append(rms_r)
            tr["sv"].append(shp["sv"])
            if fi == 0 or tr["radius"] == 0.0:
                tr["radius"] = shp["radius"]
                tr["sphericity"] = shp["sphericity"]
                tr["elongation"] = shp["elongation"]
            pts_cur[o.name] = pts

        # +1 frame for alias-free Kabsch SVD angular velocity
        if f + 1 <= f1:
            sc.frame_set(f + 1)
            deps.update()
            for o in candidates:
                if o.name not in pts_cur:
                    continue
                pts_next, _ = eval_world_verts(o, deps, max_sample=140)
                if len(pts_next) == len(pts_cur[o.name]):
                    R = kabsch_rotation(pts_cur[o.name], pts_next)
                    rv = rotmat_to_rotvec(R)
                    tracks[o.name]["omega"].append(rv * fps)
                else:
                    tracks[o.name]["omega"].append(np.zeros(3))

    # Build dynamic object summaries
    dyn_summary = []
    pos_lookup = {}
    for name, tr in tracks.items():
        if len(tr["pos"]) < 3:
            continue
        pos = np.array(tr["pos"])
        pos_lookup[name] = (pos, np.array(tr["frames"]), tr["radius"])
        diffs = np.diff(pos, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        path_len = float(np.sum(seg_lens))
        z_span = float(np.max(pos[:, 2]) - np.min(pos[:, 2]))
        om = np.array(tr["omega"]) if tr["omega"] else np.zeros((1, 3))
        om_mag = np.linalg.norm(om, axis=1)
        max_om = float(np.max(om_mag)) if len(om_mag) else 0.0
        mean_om = float(np.mean(om_mag)) if len(om_mag) else 0.0

        # Per-axis PCA stretching & RMS scale drift (excluding scale-0 spawn/hide frames!)
        rms_arr = np.array(tr["rms_r"])
        rms_max = float(np.max(rms_arr)) if len(rms_arr) else 0.0
        rms_valid = rms_arr[rms_arr > max(1e-4, 0.08 * rms_max)]
        if len(rms_valid) >= 3:
            r_lo, r_hi = float(np.percentile(rms_valid, 10)), float(np.percentile(rms_valid, 90))
            rms_med = float(np.median(rms_valid))
            scale_drift_pct = float((r_hi - r_lo) / max(1e-6, rms_med) * 100.0)
        else:
            scale_drift_pct = 0.0

        svs = np.array(tr["sv"])
        stretch_pct = scale_drift_pct
        if len(svs) >= 4 and len(rms_valid) >= 4:
            valid_mask = rms_arr > max(1e-4, 0.08 * rms_max)
            sv_v = svs[valid_mask]
            ax_drifts = []
            for ax in range(3):
                vals = sv_v[:, ax]
                med = float(np.median(vals))
                if med > max(1e-3, 0.05 * float(np.median(sv_v[:, 0]))):
                    ax_drifts.append((float(np.percentile(vals, 90)) - float(np.percentile(vals, 10))) / med * 100.0)
            if ax_drifts:
                stretch_pct = max(scale_drift_pct, max(ax_drifts))

        if path_len > 0.015 or max_om > 0.2:
            dts = np.diff(tr["frames"]) / fps
            vels = diffs / np.maximum(1e-5, dts[:, None])
            speeds = np.linalg.norm(vels, axis=1)
            pk_v = float(np.max(speeds)) if len(speeds) else 0.0
            act_idx = next((i for i, v in enumerate(speeds) if v > max(0.02, 0.12 * pk_v)), 0)
            t_start_act = (tr["frames"][act_idx] - f0) / fps

            # Trajectory turning smoothness (mean_turn in degrees between consecutive active velocity vectors)
            v_ok = diffs[seg_lens > max(0.015, 0.08 * tr["radius"])]
            turns = []
            for k in range(len(v_ok) - 1):
                c = float(np.dot(v_ok[k], v_ok[k + 1]) / (np.linalg.norm(v_ok[k]) * np.linalg.norm(v_ok[k + 1]) + 1e-8))
                turns.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
            mean_turn = float(np.mean(turns)) if len(turns) >= 2 else 0.0

            # Signed rolling direction alignment (for spheres/rollers moving horizontally)
            m_len = min(len(vels), len(om))
            roll_cos_list = []
            roll_frames = 0
            zero_spin_frames = 0
            for k in range(m_len):
                vh = np.array([vels[k, 0], vels[k, 1], 0.0])
                vh_n = float(np.linalg.norm(vh))
                if vh_n > 0.25 and vh_n > 0.5 * abs(vels[k, 2]):
                    roll_frames += 1
                    w_mag = float(np.linalg.norm(om[k]))
                    if w_mag < 0.25:
                        zero_spin_frames += 1
                    else:
                        w_fwd = np.array([-vh[1], vh[0], 0.0]) / vh_n
                        roll_cos_list.append(float(np.dot(om[k], w_fwd) / w_mag))
            med_roll_cos = float(np.median(roll_cos_list)) if roll_cos_list else None
            neg_roll_frac = float(np.mean([c < -0.15 for c in roll_cos_list])) if roll_cos_list else 0.0
            zero_spin_frac = float(zero_spin_frames / max(1, roll_frames))

            # Teleportation spike ratio + post-rest unprovoked re-hop
            act_sp = speeds[speeds > max(0.08, 0.12 * max(0.1, pk_v))]
            med_act = float(np.median(act_sp)) if len(act_sp) else 0.08
            spike = pk_v / max(0.08, med_act)
            max_step_m = float(np.max(seg_lens)) if len(seg_lens) else 0.0

            rehop = False
            half = len(speeds) // 2
            settled = False
            consec_slow = 0
            for k in range(half, len(speeds)):
                if speeds[k] < 0.08:
                    consec_slow += 1
                    if consec_slow >= 2:
                        settled = True
                else:
                    if settled and (vels[k, 2] > 0.35 or speeds[k] > 0.65):
                        rehop = True
                    consec_slow = 0

            # Angular jitter sign-reversals (for toppling dominoes/lipsticks)
            om_jitter = 0
            if len(om) >= 5:
                dom_ax = int(np.argmax(np.sum(np.abs(om), axis=0)))
                sig = om[:, dom_ax]
                sig_act = sig[np.abs(sig) > 0.5]
                if len(sig_act) >= 4:
                    om_jitter = int(np.sum(np.diff(np.sign(sig_act)) != 0))

            dyn_summary.append({
                "name": name,
                "path_m": round(path_len, 4),
                "z_span_m": round(z_span, 4),
                "start_z": round(float(pos[0, 2]), 4),
                "end_z": round(float(pos[-1, 2]), 4),
                "radius_m": round(tr["radius"], 4),
                "sphericity": round(tr["sphericity"], 3),
                "elongation": round(tr["elongation"], 2),
                "max_speed": round(pk_v, 4),
                "end_speed": round(float(np.mean(speeds[-3:])) if len(speeds) >= 3 else 0.0, 4),
                "max_omega": round(max_om, 4),
                "mean_omega": round(mean_om, 4),
                "scale_drift_pct": round(scale_drift_pct, 3),
                "stretch_pct": round(stretch_pct, 3),
                "t_active_s": round(t_start_act, 3),
                "act_idx": int(act_idx),
                "mean_turn_deg": round(mean_turn, 2),
                "roll_frames": roll_frames,
                "med_roll_cos": round(med_roll_cos, 3) if med_roll_cos is not None else None,
                "neg_roll_frac": round(neg_roll_frac, 3),
                "zero_spin_frac": round(zero_spin_frac, 3),
                "spike_ratio": round(spike, 2),
                "max_step_m": round(max_step_m, 4),
                "rehop": rehop,
                "om_jitter": om_jitter,
                "pos": pos,
                "up_w": np.array(tr["up_w"]),
                "vels": vels,
                "speeds": speeds,
                "omega_vecs": om,
                "frames": np.array(tr["frames"]),
            })

    dyn_summary.sort(key=lambda x: (-x["path_m"], -x["max_omega"]))

    # Pass 2: Dynamic-Only Shrunk-BVH Interpenetration Check (NEVER crowded out by static background props!)
    # Excludes 1D thin linkages/wires (sph < 0.03), FX particles, and flex ropes/strings.
    # Uses tighter shrink (0.72) on Voronoi fracture panes (#44) so touching fracture seams don't false-trigger.
    obj_by_name = {o.name: o for o in candidates}
    clip_dyn = [
        d for d in dyn_summary
        if d["sphericity"] >= 0.03
        and not any(k in d["name"].lower() for k in FX_KEYWORDS + FLEX_KEYWORDS)
        and d["name"] in obj_by_name
    ][:65]
    fam_cur = SCENES[scene_id]["physics_family"]
    bvh_shrink = 0.72 if fam_cur == "fracture_speedramp" else 0.84
    raw_frame_overlaps = []
    if len(clip_dyn) >= 2:
        for fi, f in enumerate(anchor_fs):
            sc.frame_set(f)
            deps.update()
            bvhs = []
            for d in clip_dyn:
                o = obj_by_name[d["name"]]
                bvh, bmin, bmax = build_shrunk_mesh_bvh(o, deps, shrink=bvh_shrink, max_polys=1200)
                if bvh is not None:
                    c_cur = d["pos"][min(fi, len(d["pos"]) - 1)]
                    bvhs.append((d["name"], bvh, bmin, bmax, d["radius_m"], d["sphericity"], c_cur))
            ov_pairs = set()
            for i in range(len(bvhs)):
                n1, b1, mn1, mx1, r1, sph1, c1 = bvhs[i]
                for j in range(i + 1, len(bvhs)):
                    n2, b2, mn2, mx2, r2, sph2, c2 = bvhs[j]
                    if parent_map.get(n1) == n2 or parent_map.get(n2) == n1:
                        continue
                    if not aabb_overlap(mn1, mx1, mn2, mx2):
                        continue
                    if sph1 >= 0.78 and sph2 >= 0.78 and r1 > 1e-4 and r2 > 1e-4:
                        dist = float(np.linalg.norm(c1 - c2))
                        if dist < 0.74 * (r1 + r2):
                            ov_pairs.add((n1, n2) if n1 < n2 else (n2, n1))
                    else:
                        if b1.overlap(b2):
                            ov_pairs.add((n1, n2) if n1 < n2 else (n2, n1))
            raw_frame_overlaps.append(ov_pairs)

    # Filter dynamic interpenetration pairs:
    dyn_names = {d["name"] for d in clip_dyn}
    init_ov = raw_frame_overlaps[0] if raw_frame_overlaps else set()
    valid_pair_cache = {}

    def _is_true_clip_pair(n1, n2):
        pk = (n1, n2)
        if pk in valid_pair_cache:
            return valid_pair_cache[pk]
        # Only test dynamic-vs-dynamic rigid bodies (avoids centroid-shrinking artifacts on concave static tracks/grooves!)
        if n1 not in dyn_names or n2 not in dyn_names:
            valid_pair_cache[pk] = False
            return False
        if n1 not in pos_lookup or n2 not in pos_lookup:
            valid_pair_cache[pk] = False
            return False
        p1, _, r1 = pos_lookup[n1]
        p2, _, r2 = pos_lookup[n2]
        m = min(len(p1), len(p2))
        if m < 3:
            valid_pair_cache[pk] = False
            return False
        dists = np.linalg.norm(p1[:m] - p2[:m], axis=1)
        # Rigidly-locked sub-parts of the same compound body (e.g. bowling pin stripe, bottle cap, multi-part yoke)
        # True bolted sub-parts have std(dist) < 0.8mm (or <15mm AND already overlapping at frame 0);
        # never filter out separate bodies like dominoes that start apart and slam into persistent interpenetration!
        dist_std = float(np.std(dists))
        if dist_std < 0.0008 or (pk in init_ov and dist_std < 0.015):
            valid_pair_cache[pk] = False
            return False
        # Exclude frame-0 enclosing/coaxial assemblies (e.g. actuator arm releasing a ball, hollow ring)
        if pk in init_ov:
            r_ratio = max(r1, r2) / max(1e-4, min(r1, r2))
            if r_ratio > 1.8:
                valid_pair_cache[pk] = False
                return False
            # Also exclude frame-0 contact-only pairs unless they penetrate deeper later
            if float(np.min(dists[1:])) >= float(dists[0]) * 0.92:
                valid_pair_cache[pk] = False
                return False
        valid_pair_cache[pk] = True
        return True

    clip_pair_counts = {}
    clip_frames = 0
    max_clip_pairs = 0
    for fi in range(1, len(raw_frame_overlaps)):
        fc = 0
        for n1, n2 in raw_frame_overlaps[fi]:
            if _is_true_clip_pair(n1, n2):
                fc += 1
                clip_pair_counts[(n1, n2)] = clip_pair_counts.get((n1, n2), 0) + 1
        if fc > 0:
            clip_frames += 1
            max_clip_pairs = max(max_clip_pairs, fc)
    persistent_clip_pairs = sum(1 for c in clip_pair_counts.values() if c >= 2)

    # Tier 3 auto-discovery
    if not bound and dyn_summary:
        bound["primary_auto"] = [d["name"] for d in dyn_summary[: min(12, len(dyn_summary))]]
        tiers["primary_auto"] = "Tier3_AutoKinematics"
    else:
        for role in expected:
            if role == "scene" or role in bound:
                continue
            if any(w in role for w in ("ball", "boulder", "marble", "projectile")):
                sph = [d for d in dyn_summary if d["sphericity"] >= 0.65 and d["path_m"] > 0.1]
                if sph:
                    bound[role] = [sph[0]["name"]]
                    tiers[role] = "Tier3_AutoKinematics"
            elif any(w in role for w in ("domino", "pin", "shard", "tower")):
                grp = [d for d in dyn_summary if d["path_m"] > 0.05]
                if grp:
                    bound[role] = [d["name"] for d in grp[:30]]
                    tiers[role] = "Tier3_AutoCluster"

    return {
        "fps": fps,
        "f0": f0,
        "f1": f1,
        "duration_s": (f1 - f0 + 1) / fps,
        "bound": bound,
        "tiers": tiers,
        "dyn": dyn_summary,
        "static_max_drift_m": static_max_drift,
        "clip_stats": {
            "clip_frames": clip_frames,
            "total_checked_frames": max(1, len(raw_frame_overlaps) - 1),
            "clip_frac": round(clip_frames / max(1, len(raw_frame_overlaps) - 1), 3),
            "max_clip_pairs": max_clip_pairs,
            "persistent_clip_pairs": persistent_clip_pairs,
            "total_clip_pair_hits": sum(clip_pair_counts.values()),
        },
        "bone_rotations": {
            "max_deg": bone_max_ang,
            "cum_deg": bone_cum_ang,
        },
    }


def make_item(cid, dim, name, passed, measured, threshold, plain, dec_label, conditioned_on, anti_cascade, source, raw_score=None):
    it = {
        "id": cid,
        "dim": dim,
        "name": name,
        "pass": 1 if passed else 0,
        "measured": measured,
        "threshold": threshold,
        "plain": plain,
        "dec_label": dec_label,
        "conditioned_on": conditioned_on,
        "anti_cascade": anti_cascade,
        "judge": "deterministic_3d_trajectory" if dim != "D5" else "deterministic_blend_audit",
        "source": source,
    }
    if raw_score is not None:
        it["raw_score"] = raw_score
    return it


def _cluster_independent_bodies(bodies, rel_std_thr=0.02):
    """Group rigidly-locked sub-parts (e.g., 7 sub-meshes of one bottle) into independent rigid bodies."""
    clusters = []
    for b in bodies:
        placed = False
        for cl in clusters:
            ref = cl[0]
            m = min(len(b["pos"]), len(ref["pos"]))
            if m >= 3:
                d = np.linalg.norm(b["pos"][:m] - ref["pos"][:m], axis=1)
                if float(np.std(d)) < rel_std_thr:
                    cl.append(b)
                    placed = True
                    break
        if not placed:
            clusters.append([b])
    return clusters


def _check_contact_before_motion(drivers, targets):
    """
    Universal Causal-Front Contact-Before-Motion check (u11):
    For each target that activates at ai > 0, check its minimum distance (up to ai+1)
    to ANY already-active driver (striker OR earlier-moving cascade body).
    A target is premature ONLY if it starts moving while far away from EVERY driver
    that has already started moving AND at least one driver later comes much closer!
    Returns (premature_count, checked_count, worst_gap_ratio).
    """
    if not isinstance(drivers, list):
        drivers = [drivers] if drivers is not None else []
    if not drivers or not targets:
        return 0, 0, 0.0
    premature = 0
    checked = 0
    worst_gap = 0.0
    for tgt in targets:
        ai = tgt["act_idx"]
        if ai <= 0 or ai >= len(tgt["pos"]):
            continue
        # Candidate drivers: distinct bodies that started moving on or before ai
        cand_drv = [d for d in drivers if d["name"] != tgt["name"] and d["act_idx"] <= ai]
        if not cand_drv:
            continue
        checked += 1
        best_onset_ratio = 1e9
        best_later_closer = False
        tr = max(0.02, tgt["radius_m"])
        for drv in cand_drv:
            sp = drv["pos"]
            m = min(len(sp), len(tgt["pos"]))
            if ai >= m:
                continue
            hi = min(m, ai + 2)
            dists_before = np.linalg.norm(sp[:hi] - tgt["pos"][:hi], axis=1)
            dists_all = np.linalg.norm(sp[:m] - tgt["pos"][:m], axis=1)
            d_on = float(np.min(dists_before))
            d_all = float(np.min(dists_all))
            c_scale = max(0.05, max(0.02, drv["radius_m"]) + tr)
            ratio = d_on / c_scale
            if ratio < best_onset_ratio:
                best_onset_ratio = ratio
            if d_on > 2.8 * c_scale and d_all < d_on * 0.65:
                best_later_closer = True
        if best_onset_ratio > 2.8 and best_later_closer:
            premature += 1
            worst_gap = max(worst_gap, best_onset_ratio)
    return premature, checked, round(worst_gap, 2)


def evaluate_physics(scene_id, sc, track_data):
    cfg = SCENES[scene_id]
    dyn = track_data["dyn"]
    fps = track_data["fps"]
    f0, f1 = track_data["f0"], track_data["f1"]
    dur = track_data["duration_s"]
    clip = track_data["clip_stats"]
    fam = cfg["physics_family"]
    items = []

    # 1. D1 (u01): Per-Axis Rigid Volume & Aspect-Ratio Conservation (excludes 1D wires/linkages sph < 0.03!)
    rigid_dyn = [
        d for d in dyn
        if d["sphericity"] >= 0.03 and not any(k in d["name"].lower() for k in FLEX_KEYWORDS)
    ]
    if rigid_dyn:
        drifts = [d["stretch_pct"] for d in rigid_dyn[:15]]
        med_drift = float(np.median(drifts))
        p90_drift = float(np.percentile(drifts, 90))
        hero_drift = rigid_dyn[0]["stretch_pct"]
        vol_ok = hero_drift <= 5.0 and med_drift <= 5.0 and p90_drift <= 15.0
        items.append(make_item(
            f"{scene_id}_u01", "D1", "Rigid-body dimensions, volume, and per-axis shape remain constant",
            vol_ok, f"hero_drift_pct={hero_drift:.2f}%, med_drift_pct={med_drift:.2f}%, P90={p90_drift:.2f}%", "hero/median <= 5.0% and P90 <= 15%",
            "Verifies rigid bodies do not stretch or scale via rotation-invariant 3-axis PCA eigenvalues.",
            "Independent check", "Per-body 3-axis PCA eigenvalues", "Scale-invariant check verifying zero self-deformation.",
            "4DCodeGym Prop Dynamics"
        ))
    else:
        items.append(make_item(
            f"{scene_id}_u01", "D1", "Rigid-body dimensions, volume, and per-axis shape remain constant",
            False, "No renderable dynamic mesh detected", ">= 1 dynamic rigid body",
            "No moving renderable 3D rigid body detected in scene.",
            "Independent check", "Renderable dynamic meshes", "Independent of naming conventions and physics backend.", "4DCodeGym"
        ))

    # 2. D1 (u02): Static Scene Stability
    st_drift_mm = track_data["static_max_drift_m"] * 1000.0
    st_ok = st_drift_mm <= 2.0
    items.append(make_item(
        f"{scene_id}_u02", "D1", "Static support surfaces remain stationary throughout",
        st_ok, f"drift_mm={st_drift_mm:.2f}mm", "<= 2.0mm",
        "Checks start-to-end displacement of static support surfaces.",
        "Independent check", "Static mesh first-frame pose", "Independent of dynamic hero motion.", "4DCodeGym"
    ))

    # 3. D1 (u03): Finite Bounding Convergence
    if dyn:
        max_coord = max(float(np.max(np.abs(d["pos"]))) for d in dyn[:30])
        has_nan = any(not np.all(np.isfinite(d["pos"])) for d in dyn[:30])
        exp_ok = (not has_nan) and (max_coord < 5000.0)
        items.append(make_item(
            f"{scene_id}_u03", "D1", "No numerical explosion or NaN coordinates during collisions",
            exp_ok, f"max_coord_m={max_coord:.1f}m, NaN={has_nan}", "Finite (<5000m) and no NaN",
            "Confirms all rigid bodies remain within finite 3D bounds.",
            "Independent check", "All dynamic body world trajectories", "Checked against finite spatial bounds without hardcoded world coordinates.", "Physics-IQ"
        ))

    # 4. D2 (u04): Engine-Agnostic Vertex 6-DoF Detectability
    hero = dyn[0] if dyn else None
    has_motion = hero is not None and (hero["path_m"] >= 0.05 or hero["max_omega"] >= 0.3)
    items.append(make_item(
        f"{scene_id}_u04", "D2", "Motion is realized on renderable 3D meshes (6-DoF measurable)",
        has_motion,
        f"hero={hero['name'] if hero else 'None'} (path_m={hero['path_m']:.2f}m, peak_omega={hero['max_omega']:.2f}rad/s)" if hero else "no_dynamic_body",
        "path_m >= 0.05m or peak_omega >= 0.3 rad/s",
        "Recovers COM and angular velocity directly from evaluated mesh vertices (solver-agnostic).",
        "Modular check", "Evaluated depsgraph world-space vertices", "Implementation-agnostic across Bullet, Geometry Nodes, analytic, and baked F-Curves.", "4DCodeGym Prop Dynamics"
    ))

    # 5. D2 (u05): Hero Velocity Smoothness
    if hero is not None and len(hero["speeds"]) >= 5:
        sp = hero["speeds"]
        active_sp = sp[sp > 0.05 * max(0.1, float(np.max(sp)))]
        med_act = float(np.median(active_sp)) if len(active_sp) else 0.1
        max_sp = float(np.max(sp))
        spike_ratio = max_sp / max(0.05, med_act)
        thr_spike = 12.0 if cfg.get("speed_ramp") else 6.5
        sm_ok = spike_ratio <= thr_spike
        items.append(make_item(
            f"{scene_id}_u05", "D2", "Smooth non-collision motion without teleportation spikes",
            sm_ok, f"speed_ratio={spike_ratio:.2f}x (peak={max_sp:.2f}m/s, median={med_act:.2f}m/s)", f"<= {thr_spike:.1f}x",
            "Checks primary dynamic body for unphysical single-frame velocity spikes.",
            "Independent check", "Self-normalized active-segment median speed", "Normalized by self median speed to decouple speed accuracy from smoothness.", "4DCodeGym Prop Dynamics"
        ))

    # 6. Interpenetration detector (u08): Full-Timeline Dynamic Interpenetration (ALL 10 SCENES!)
    # Mild glancing tolerance: persistent_clip_pairs <= 2 and max_clip_pairs <= 3 -> clean (0 penalty)
    p_clips = clip["persistent_clip_pairs"]
    m_clips = clip["max_clip_pairs"]
    c_frac = clip["clip_frac"]
    clip_ok = (p_clips <= 2 and m_clips <= 3)
    items.append(make_item(
        f"{scene_id}_u08", "D1", "No dynamic rigid-body interpenetration (full-timeline shrunk-shell BVH)",
        clip_ok,
        f"persist_clip_pairs={p_clips}, peak_clip_pairs={m_clips}, clip_frame_pct={c_frac*100:.1f}% ({clip['clip_frames']}/{clip['total_checked_frames']})",
        "persist_clip_pairs <= 2 and peak_clip_pairs <= 3",
        "Performs 16% shrunk-shell BVH overlap checks across independent rigid bodies throughout the timeline.",
        "Full-timeline geometry check", "Shrunk world-space meshes of independent rigid bodies", "Shared across all 10 Prop Dynamics scenes, independent of materials.", "4DCodeGym Prop Dynamics",
        raw_score=float(p_clips + 0.5 * m_clips),
    ))

    # 7. Rolling spin direction detector (u09): Signed Rolling Direction & No-Slip Coupling (Shared across rolling scenes!)
    if fam in (
        "bounce_roll_impact",
        "multi_ball_groove",
        "bowling_cascade",
        "marble_track",
        "rube_goldberg",
        "escapement_chime",
        "drawbridge_relay",
    ):
        rollers = [d for d in dyn if d["sphericity"] >= 0.68 and d["roll_frames"] >= 3]
        if not rollers and hero is not None and hero["roll_frames"] >= 3 and fam in ("bounce_roll_impact", "bowling_cascade"):
            rollers = [hero]
        if rollers:
            # Evaluate primary roller(s)
            r_top = rollers[: min(3, len(rollers))]
            zsp_vals = [r["zero_spin_frac"] for r in r_top]
            neg_vals = [r["neg_roll_frac"] for r in r_top]
            cos_vals = [r["med_roll_cos"] for r in r_top if r["med_roll_cos"] is not None]
            worst_zsp = float(max(zsp_vals))
            worst_neg = float(max(neg_vals))
            med_cos = float(np.median(cos_vals)) if cos_vals else -1.0
            # For escapement_chime, also fold in toothed escape wheel unidirectional stepping integrity
            if fam == "escapement_chime":
                dyn_map_u09 = {d["name"]: d for d in dyn}
                ew_list = [dyn_map_u09[n] for n in track_data.get("bound", {}).get("escape_wheel", []) if n in dyn_map_u09]
                if ew_list:
                    ew = ew_list[0]
                    om_ew = ew["omega_vecs"]
                    if len(om_ew) >= 4:
                        dom_ax = int(np.argmax(np.sum(np.abs(om_ew), axis=0)))
                        sig = om_ew[:, dom_ax]
                        net_sign = 1.0 if float(np.sum(sig)) >= 0.0 else -1.0
                        act_sig = sig[np.abs(sig) > 0.15]
                        if len(act_sig) == 0:
                            worst_zsp = max(worst_zsp, 1.0)
                        else:
                            ew_rev = float(np.mean((act_sig * net_sign) < -0.15))
                            worst_neg = max(worst_neg, ew_rev)
                            if ew_rev > 0.40:
                                med_cos = min(med_cos, -0.35)
            # Strict signed rolling rule: must spin (zsp < 0.65), align forward (cos >= 0.40), minimal backward frames (neg <= 0.28)
            roll_dir_ok = (worst_zsp < 0.65) and (med_cos >= 0.40) and (worst_neg <= 0.28)
            items.append(make_item(
                f"{scene_id}_u09", "D2", "Rolling sphere spin direction matches forward velocity (right-hand rule)",
                roll_dir_ok,
                f"signed_roll cos={med_cos:+.2f}, reverse_pct={worst_neg*100:.0f}%, zero_spin_pct={worst_zsp*100:.0f}%",
                "cos >= +0.40, reverse_pct <= 28%, zero_spin_pct < 65%",
                "Verifies omega . (n x v_h) sign and alignment to detect backwards rolling or zero-spin sliding.",
                "Independent physical law check", "Sphere angular velocity omega(t) and horizontal velocity v_h(t)", "Decoupled from absolute rolling speed.", "4DCodeGym Prop Dynamics",
                raw_score=round(med_cos, 4),
            ))

    # 8. Multi-body kinematic continuity detector (u10): Multi-Body Teleport, Projectile Zig-Zag & Post-Rest Re-Hop (ALL 12 SCENES!)
    if dyn:
        # Cluster rigidly-locked sub-parts so internal swirl/stripe sub-meshes don't trigger false spikes
        indep_clusters = _cluster_independent_bodies(dyn[:30], rel_std_thr=0.03)
        indep_reps = [max(cl, key=lambda x: x["radius_m"]) for cl in indep_clusters]
        # 8a. Multi-body teleport (any independent dynamic body jumping abruptly)
        thr_mb = 14.0 if cfg.get("speed_ramp") else 8.0
        jump_bodies = [d for d in indep_reps if d["spike_ratio"] > thr_mb and d["max_step_m"] > max(0.20, 2.5 * d["radius_m"])]
        # 8b. Post-rest unprovoked re-hop (exclude periodic oscillators, bowling bounces, speed-ramp, and late-gated targets prior to first activation!)
        if fam in ("newtons_cradle", "bowling_cascade", "escapement_chime") or cfg.get("speed_ramp"):
            rehop_bodies = []
        elif fam == "drawbridge_relay":
            rehop_bodies = [d for d in indep_reps if d["rehop"] and d["act_idx"] < (len(d["speeds"]) // 2)]
        else:
            rehop_bodies = [d for d in indep_reps if d["rehop"]]
        # 8c. Projectile mid-air zig-zag (mean_turn > 42 deg on main flying hero in #44 / #49)
        zigzag_deg = hero["mean_turn_deg"] if (hero and fam in ("fracture_speedramp", "trebuchet_ballistic")) else 0.0
        zigzag_bad = zigzag_deg > 42.0
        # 8d. Domino/lipstick contact angular jitter (#46 / #50)
        jitter_cnt = sum(1 for d in indep_reps if d["om_jitter"] >= 6) if fam in ("domino_edge_drop", "rube_goldberg") else 0

        anom_flags = []
        if jump_bodies:
            anom_flags.append(f"multi_teleport={len(jump_bodies)} (max_ratio={max(d['spike_ratio'] for d in jump_bodies):.1f}x)")
        if rehop_bodies:
            anom_flags.append(f"post_rest_rehop={len(rehop_bodies)}")
        if zigzag_bad:
            anom_flags.append(f"air_zigzag(mean_turn_deg={zigzag_deg:.1f}deg)")
        if jitter_cnt >= 3:
            anom_flags.append(f"contact_jitter={jitter_cnt}")

        mb_ok = len(anom_flags) == 0
        items.append(make_item(
            f"{scene_id}_u10", "D2", "Multi-body kinematic continuity (no teleport, mid-air zigzag, re-hop, or jitter)",
            mb_ok,
            "; ".join(anom_flags) if anom_flags else f"all {min(25, len(dyn))} dynamic bodies continuous (mean_turn_deg={zigzag_deg:.1f}deg, rehop=0)",
            "teleport=0, rehop=0, air_mean_turn <= 42deg, jitter < 3",
            "Scans all dynamic rigid bodies for individual teleports, erratic flight, post-rest re-hops, and contact jitter.",
            "Multi-body continuity check", "Per-frame trajectories and angular velocities", "Covers secondary bodies as well as the primary hero body.", "4DCodeGym Prop Dynamics",
            raw_score=float(len(anom_flags)),
        ))

    # 9. Contact-before-motion causality detector (u11): Strict Contact-Before-Motion Causality (Shared across impact/chain scenes!)
    if fam in (
        "bowling_cascade",
        "tower_collapse",
        "domino_edge_drop",
        "newtons_cradle",
        "rube_goldberg",
        "escapement_chime",
        "drawbridge_relay",
    ) and len(dyn) >= 2:
        prem_cnt, chk_cnt, worst_gap = 0, 0, 0.0
        dyn_by_name_u11 = {d["name"]: d for d in dyn}
        bound_u11 = track_data.get("bound", {})

        def _bound_dyn(role_key):
            return [dyn_by_name_u11[n] for n in bound_u11.get(role_key, []) if n in dyn_by_name_u11]

        def _onset_idx(b):
            sp = b["speeds"]
            om_m = np.linalg.norm(b["omega_vecs"], axis=1) if len(b["omega_vecs"]) else np.zeros(0)
            pk_v = float(np.max(sp)) if len(sp) else 0.0
            pk_w = float(np.max(om_m)) if len(om_m) else 0.0
            if pk_v > 0.06:
                return next((i for i, v in enumerate(sp) if v > max(0.025, 0.15 * pk_v)), 0)
            # For pure-rotational hinges (pk_v <= 0.06), skip single-frame t=0 constraint settling if frame 1..2 is immediately stationary
            s_i = 1 if (len(om_m) > 3 and om_m[1] < 0.05 * max(0.25, pk_w)) else 0
            return next((i for i in range(s_i, len(om_m)) if om_m[i] > max(0.25, 0.15 * pk_w)), 0) if pk_w > 0.25 else 0

        if fam == "bowling_cascade":
            balls = [d for d in dyn if d["sphericity"] >= 0.72]
            pins = [d for d in dyn if d not in balls and d["path_m"] > 0.05]
            if balls and pins:
                earliest_pins = sorted(pins, key=lambda x: x["act_idx"])[:3]
                prem_cnt, chk_cnt, worst_gap = _check_contact_before_motion(balls + pins, earliest_pins)
        elif fam == "tower_collapse":
            spheres = [d for d in dyn if d["sphericity"] >= 0.70 and d["path_m"] > 0.2]
            planks = [d for d in dyn if d not in spheres and d["path_m"] > 0.15]
            if spheres and planks:
                # Only test the earliest-activating planks against the ball (before cascade begins) + already-moving planks
                earliest = sorted(planks, key=lambda x: x["act_idx"])[:5]
                min_ai = earliest[0]["act_idx"]
                first_wave = [p for p in earliest if p["act_idx"] == min_ai]
                prem_cnt, chk_cnt, worst_gap = _check_contact_before_motion(spheres + planks, first_wave)
        elif fam == "domino_edge_drop":
            ordered = sorted(dyn[:10], key=lambda x: x["act_idx"])
            for k in range(len(ordered) - 1):
                p_c, c_c, wg = _check_contact_before_motion(ordered[: k + 1], [ordered[k + 1]])
                prem_cnt += p_c; chk_cnt += c_c; worst_gap = max(worst_gap, wg)
        elif fam == "newtons_cradle":
            swingers = [d for d in dyn if d["path_m"] > 0.15][:2]
            if len(swingers) == 2:
                s0, s1 = sorted(swingers, key=lambda x: x["act_idx"])
                z0 = s0["pos"][:, 2]
                i_bot = int(np.argmin(z0[: max(4, len(z0) // 2)]))
                if s1["act_idx"] > 0 and i_bot > 2 and s1["act_idx"] < i_bot - 1:
                    prem_cnt, chk_cnt, worst_gap = 1, 1, round(float(i_bot - s1["act_idx"]), 2)
                else:
                    chk_cnt = 1
        elif fam == "rube_goldberg":
            # Every late-activating sphere must be contacted by ANY already-active domino/lever/ball!
            spheres = [d for d in dyn if d["sphericity"] >= 0.72 and d["path_m"] > 0.25]
            if spheres and len(dyn) >= 4:
                prem_cnt, chk_cnt, worst_gap = _check_contact_before_motion(dyn, spheres)
        elif fam == "escapement_chime":
            ew_b = _bound_dyn("escape_wheel")
            latch_b = _bound_dyn("latch")
            striker_b = _bound_dyn("striker") or [d for d in dyn if d["sphericity"] >= 0.72 and d["path_m"] > 0.2]
            bell_b = _bound_dyn("bell")
            if latch_b and ew_b:
                chk_cnt += 1
                ai_l = _onset_idx(latch_b[0])
                t_l = (latch_b[0]["frames"][min(ai_l, len(latch_b[0]["frames"]) - 1)] - f0) / fps
                if t_l < 1.0:
                    prem_cnt += 1
                    worst_gap = max(worst_gap, round(1.5 / max(0.05, t_l), 2))
            if striker_b:
                chk_cnt += 1
                st = striker_b[0]
                ai_s = _onset_idx(st)
                t_s = (st["frames"][min(ai_s, len(st["frames"]) - 1)] - f0) / fps
                if latch_b:
                    ai_l = _onset_idx(latch_b[0])
                    if ai_s < max(1, ai_l - 1) or t_s < 1.0:
                        prem_cnt += 1
                        worst_gap = max(worst_gap, round(float(max(2, ai_l - ai_s + 2)), 2))
                elif t_s < 1.0:
                    prem_cnt += 1
                    worst_gap = max(worst_gap, 3.5)
            if striker_b and bell_b:
                chk_cnt += 1
                st, bl = striker_b[0], bell_b[0]
                ai_b = _onset_idx(bl)
                m_sb = min(len(st["pos"]), len(bl["pos"]))
                if m_sb >= 3:
                    hi = min(m_sb, ai_b + 2)
                    d_bef = float(np.min(np.linalg.norm(st["pos"][:hi] - bl["pos"][:hi], axis=1)))
                    c_sc = max(0.06, st["radius_m"] + bl["radius_m"])
                    if ai_b == 0 or d_bef > 2.6 * c_sc:
                        prem_cnt += 1
                        worst_gap = max(worst_gap, round(max(2.8, d_bef / c_sc), 2))
        elif fam == "drawbridge_relay":
            drv_b = _bound_dyn("driver_ball")
            bkt_b = _bound_dyn("bucket")
            brg_b = _bound_dyn("drawbridge")
            rel_b = _bound_dyn("relay_ball")
            pins_b = _bound_dyn("pins")
            if bkt_b:
                chk_cnt += 1
                bkt = bkt_b[0]
                ai_bkt = _onset_idx(bkt)
                t_bkt = (bkt["frames"][min(ai_bkt, len(bkt["frames"]) - 1)] - f0) / fps
                if drv_b:
                    drv = drv_b[0]
                    m_db = min(len(drv["pos"]), len(bkt["pos"]))
                    hi = min(m_db, ai_bkt + 2)
                    d_bef = float(np.min(np.linalg.norm(drv["pos"][:hi] - bkt["pos"][:hi], axis=1))) if hi > 0 else 1e9
                    c_sc = max(0.08, drv["radius_m"] + bkt["radius_m"])
                    if ai_bkt == 0 or t_bkt < 0.35 or d_bef > 2.6 * c_sc:
                        prem_cnt += 1
                        worst_gap = max(worst_gap, round(max(2.8, d_bef / c_sc), 2))
                elif t_bkt < 0.35:
                    prem_cnt += 1
                    worst_gap = max(worst_gap, 3.5)
            if bkt_b and brg_b:
                chk_cnt += 1
                ai_bkt = _onset_idx(bkt_b[0])
                ai_brg = _onset_idx(brg_b[0])
                t_brg = (brg_b[0]["frames"][min(ai_brg, len(brg_b[0]["frames"]) - 1)] - f0) / fps
                if ai_brg == 0 or t_brg < 0.35 or (ai_bkt > 1 and ai_brg < ai_bkt - 1):
                    prem_cnt += 1
                    worst_gap = max(worst_gap, round(float(max(2.8, ai_bkt - ai_brg + 2)), 2))
            if pins_b:
                balls_all = rel_b or drv_b
                for pin in pins_b[:3]:
                    chk_cnt += 1
                    ai_p = _onset_idx(pin)
                    t_p = (pin["frames"][min(ai_p, len(pin["frames"]) - 1)] - f0) / fps
                    if balls_all:
                        d_min_bef = 1e9
                        c_sc_best = 0.08
                        for bl in ( balls_all + [q for q in pins_b if q["name"] != pin["name"] and _onset_idx(q) <= ai_p] ):
                            m_bp = min(len(bl["pos"]), len(pin["pos"]))
                            hi = min(m_bp, ai_p + 2)
                            if hi > 0:
                                d_cur = float(np.min(np.linalg.norm(bl["pos"][:hi] - pin["pos"][:hi], axis=1)))
                                c_cur = max(0.06, bl["radius_m"] + pin["radius_m"])
                                if d_cur / c_cur < d_min_bef / c_sc_best:
                                    d_min_bef, c_sc_best = d_cur, c_cur
                        if ai_p <= 1 or t_p < 1.2 or d_min_bef > 2.6 * c_sc_best:
                            prem_cnt += 1
                            worst_gap = max(worst_gap, round(max(3.0, d_min_bef / c_sc_best), 2))
                    else:
                        prem_cnt += 1
                        worst_gap = max(worst_gap, 4.0)

        if chk_cnt > 0:
            caus_ok = (prem_cnt == 0)
            items.append(make_item(
                f"{scene_id}_u11", "D4", "Contact-before-motion causality (no premature motion before impact)",
                caus_ok,
                f"premature={prem_cnt}/{chk_cnt} (max_gap_ratio={worst_gap:.2f}x)" if prem_cnt else f"all {chk_cnt} impacts satisfy contact-before-motion",
                "premature = 0",
                "Verifies upstream impactors reach contact range before downstream targets begin moving.",
                "Contact-before-motion causality check", "Upstream/downstream pairwise distance and onset time", "Decoupled from absolute trigger timestamp.", "4DCodeGym Prop Dynamics",
                raw_score=float(prem_cnt),
            ))
    if fam == "bounce_roll_impact":  # s41 Basketball
        ball = hero
        if ball is not None:
            pos, vels, speeds, om = ball["pos"], ball["vels"], ball["speeds"], ball["omega_vecs"]
            om_mags = np.linalg.norm(om, axis=1)
            R = max(0.05, ball["radius_m"])
            m = min(len(speeds), len(om_mags))
            mask = speeds[:m] > 0.35
            if np.any(mask):
                med_roll = float(np.median((om_mags[:m][mask] * R) / speeds[:m][mask]))
                roll_ok = 0.55 <= med_roll <= 1.45
            else:
                med_roll, roll_ok = 0.0, False
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Basketball rolling angular speed matches linear velocity (no-slip)",
                roll_ok, f"roll_ratio={med_roll:.2f} (R={R:.3f}m)", "0.55 ~ 1.45",
                "Checks |omega*R/v| consistency during rolling.",
                "Independent check", "Ball instantaneous linear speed v(t) and radius R", "Decoupled from absolute travel speed.", "4DCodeGym Prop Dynamics"
            ))
            z_drop = ball["start_z"] - ball["end_z"]
            grav_ok = z_drop > 0.5 and float(np.min(vels[:, 2])) < -0.75
            items.append(make_item(
                f"{scene_id}_p02", "D2", "Downhill drop follows gravitational descent",
                grav_ok, f"delta_z={z_drop:.2f}m, min_vz={float(np.min(vels[:,2])):.2f}m/s", "delta_z > 0.5m with downward gravitational velocity",
                "Confirms realistic downward drop without anti-gravity floating.",
                "Independent check", "Ball height trajectory z(t)", "Decoupled from absolute start height and duration.", "4DCodeGym Prop Dynamics"
            ))
            # Restitution coefficient check: real upward bounce after descent (calibrated for ~0.5s sample spacing)
            vz = vels[:, 2]
            v_min_z = float(np.min(vz))
            i_drop = int(np.argmin(vz))
            v_reb_z = float(np.max(vz[i_drop:])) if i_drop < len(vz) else 0.0
            rest_e = v_reb_z / max(0.1, abs(v_min_z)) if v_min_z < -0.75 else 0.0
            has_bounce = (v_min_z < -0.75) and (v_reb_z > 0.14) and (rest_e >= 0.12)
            items.append(make_item(
                f"{scene_id}_p03", "D3", "Landing impact produces physical elastic rebound (restitution)",
                has_bounce, f"e={rest_e:.2f} (rebound_vz={v_reb_z:.2f}m/s vs impact_vz={v_min_z:.2f}m/s)", "e >= 0.12 and rebound_vz > 0.15m/s",
                "Checks post-impact elastic restitution coefficient.",
                "State-conditioned check", "Pre-impact downward velocity", "Normalized by pre-impact velocity.", "4DCodeGym Prop Dynamics",
                raw_score=round(rest_e, 3),
            ))
            # Secondary stone / obstacle interaction (recognizes either loose stone displacement OR secondary bounce!)
            stones = [d for d in dyn[1:] if d["path_m"] >= 0.05 and d["radius_m"] < ball["radius_m"] * 0.9]
            # Count distinct upward bounce peaks after initial drop (2+ peaks indicates secondary obstacle bounce like branch/stone)
            bounce_peaks = sum(1 for k in range(1, len(vz) - 1) if vz[k] > 0.35 and vz[k] >= vz[k - 1] and vz[k] > vz[k + 1])
            st_hit_ok = (len(stones) >= 1 and stones[0]["t_active_s"] >= ball["t_active_s"]) or (bounce_peaks >= 2)
            items.append(make_item(
                f"{scene_id}_p04", "D4", "Secondary obstacle collision response (stones or multi-bounce)",
                st_hit_ok,
                f"active_count={len(stones)}, bounce_peaks={bounce_peaks}",
                "displaced_stones >= 1 or bounce_peaks >= 2",
                "Verifies secondary momentum transfer or multi-bounce response.",
                "State-conditioned check", "Obstacle interaction events along path", "Accepts either stone displacement or secondary obstacle bounce.", "4DCodeGym Prop Dynamics"
            ))

    elif fam == "multi_ball_groove":  # s42 8 steel balls
        balls = [d for d in dyn if d["sphericity"] >= 0.72 and d["path_m"] > 0.2]
        items.append(make_item(
            f"{scene_id}_p01", "D1", "Multiple equal-radius steel balls move along the crossed grooves",
            len(balls) >= 4, f"active_count={len(balls)} equal-radius moving steel balls", ">= 4 moving steel balls",
            "Confirms multiple independent steel balls participate in groove collisions.",
            "Independent check", "Individual ball radii", "Decoupled from absolute ball radius.", "WorldModelBench"
        ))
        if balls:
            max_v = max(b["max_speed"] for b in balls)
            end_v = float(np.mean([b["end_speed"] for b in balls]))
            damp_ok = end_v <= max(0.35, 0.45 * max_v)
            items.append(make_item(
                f"{scene_id}_p02", "D3", "Frictional energy dissipation and settling after collisions",
                damp_ok, f"peak_speed={max_v:.2f}m/s -> end_mean_speed={end_v:.2f}m/s", "end_mean_speed <= 45% of peak_speed",
                "Checks natural energy damping across repeated collisions.",
                "State-conditioned check", "Self peak speed", "Normalized by self peak speed.", "Physics-IQ"
            ))

    elif fam == "bowling_cascade":  # s43 Bowling
        balls = [d for d in dyn if d["sphericity"] >= 0.75]
        pins = [d for d in dyn if d not in balls and d["path_m"] > 0.05]
        b = balls[0] if balls else hero
        # Check ball starts separated from pin cluster
        drop_sep_ok = True
        drop_dist = 99.0
        if b and pins:
            pin_c0 = np.mean([p["pos"][0] for p in pins], axis=0)
            drop_dist = float(np.linalg.norm(b["pos"][0][:2] - pin_c0[:2]))
            drop_sep_ok = drop_dist >= 0.58
        p01_ok = (b is not None) and (b["max_omega"] >= 1.0) and drop_sep_ok
        items.append(make_item(
            f"{scene_id}_p01", "D2", "Bowling ball starts down-lane with genuine rolling spin",
            p01_ok,
            f"peak_omega={b['max_omega']:.2f}rad/s, start_dist_m={drop_dist:.2f}m" if b else "bowling_ball_not_found",
            "peak_omega >= 1.0 rad/s and start_dist_m >= 0.58m",
            "Confirms ball rolls down the lane with spin rather than dropping directly onto pins.",
            "Independent check", "Ball initial distance and angular velocity", "Decoupled from absolute ball velocity.", "4DCodeGym Prop Dynamics"
        ))
        if b and pins:
            late_pins = sum(1 for p in pins if p["t_active_s"] >= b["t_active_s"] - 0.08)
            # Pin scatter azimuth diversity: real cascade knocks pins in varied directions, NOT 100% uniform parallel fall!
            az_angles = []
            for p in pins:
                dxy = p["pos"][-1][:2] - p["pos"][0][:2]
                if np.linalg.norm(dxy) > 0.05:
                    az_angles.append(math.atan2(float(dxy[1]), float(dxy[0])))
            if len(az_angles) >= 4:
                # Circular standard deviation in degrees
                R_bar = math.hypot(sum(math.cos(a) for a in az_angles), sum(math.sin(a) for a in az_angles)) / len(az_angles)
                circ_std_deg = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(1e-6, min(1.0, R_bar))))))
            else:
                circ_std_deg = 0.0
            dag_ok = (late_pins >= max(1, int(0.8 * len(pins)))) and (len(pins) >= 5) and (circ_std_deg >= 10.0)
            items.append(make_item(
                f"{scene_id}_p02", "D4", "Pin cascade scatter diversity and contact-before-topple causality",
                dag_ok,
                f"active_count={len(pins)}, post_impact={late_pins}/{len(pins)}, scatter_az_std={circ_std_deg:.1f}deg",
                ">= 5 pins toppled after impact and scatter_az_std >= 10deg",
                "Checks multi-directional pin cascade scatter rather than uniform parallel tip-over.",
                "State-conditioned check", "Final pin scatter azimuth distribution", "Decoupled from ball travel speed.", "4DCodeGym Prop Dynamics",
                raw_score=round(circ_std_deg, 2),
            ))

    elif fam == "fracture_speedramp":  # s44 Glass Break
        # Cluster rigidly-locked parts (so 7 sub-parts of 1 unshattered bottle count as 1 cluster, 0 shards!)
        mov_all = [d for d in dyn if d["path_m"] > 0.15]
        clusters = _cluster_independent_bodies(mov_all, rel_std_thr=0.03)
        indep_shards = max(0, len(clusters) - 1)  # minus the hero bottle cluster
        spin_clusters = sum(1 for cl in clusters if max(x["max_omega"] for x in cl) > 0.4)
        ok_sh = indep_shards >= 6 and spin_clusters >= 6
        items.append(make_item(
            f"{scene_id}_p01", "D4", "Glass shatters into multiple independent spinning shards",
            ok_sh, f"indep_shards={indep_shards} (total_clusters={len(clusters)}), spinning={spin_clusters}", "indep_shards >= 6 and spinning >= 6",
            "Verifies glass fractures into >= 6 independent dynamic shards with spin.",
            "Independent check", "Independent rigid-body shard clusters", "Does not require exact shard count match.", "4DCodeGym Prop Dynamics",
            raw_score=float(indep_shards),
        ))
        if hero is not None:
            mt = hero["mean_turn_deg"]
            fl_ok = mt <= 35.0
            items.append(make_item(
                f"{scene_id}_p03", "D2", "Projectile trajectory smoothness without mid-air reversal",
                fl_ok, f"mean_turn_deg={mt:.1f}deg (path_m={hero['path_m']:.2f}m)", "mean_turn_deg <= 35deg",
                "Checks smooth projectile flight trajectory through the glass pane.",
                "Independent check", "Consecutive velocity-direction turning angles", "Compatible with speed-ramp playback while catching frame-level zigzag.", "4DCodeGym Prop Dynamics",
                raw_score=round(mt, 2),
            ))
        if len(clusters) >= 5:
            reps = [cl[0] for cl in clusters[:6] if len(cl[0]["speeds"]) >= 8]
            envelopes = [s["speeds"] / max(1e-4, np.max(s["speeds"])) for s in reps]
            min_len = min(len(e) for e in envelopes) if envelopes else 0
            corrs = []
            for i in range(len(envelopes)):
                for j in range(i + 1, len(envelopes)):
                    c = np.corrcoef(envelopes[i][:min_len], envelopes[j][:min_len])[0, 1]
                    if np.isfinite(c):
                        corrs.append(float(c))
            med_corr = float(np.median(corrs)) if corrs else 0.0
            sr_ok = med_corr >= 0.65
            items.append(make_item(
                f"{scene_id}_p02", "D2", "Global time-scaling coherence across shards during speed-ramp",
                sr_ok, f"speed_envelope_corr r={med_corr:.2f}", "r >= 0.65",
                "Checks synchronized slowdown and recovery across independent shards.",
                "Independent check", "Normalized shard speed envelopes", "Ensures globally coherent time-scaling.", "4DCodeGym Prop Dynamics"
            ))

    elif fam == "tower_collapse":  # s45 Plank Tower
        planks = [d for d in dyn if d["sphericity"] < 0.72 and d["path_m"] > 0.2]
        drops = [d["start_z"] - d["end_z"] for d in planks]
        xy_scatters = [float(np.linalg.norm(d["pos"][-1][:2] - d["pos"][0][:2])) for d in planks]
        med_drop = float(np.median(drops)) if drops else 0.0
        med_xy = float(np.median(xy_scatters)) if xy_scatters else 0.0
        # Gravitational vertical collapse should not be pure horizontal radial explosion (med_xy >> med_drop with tiny drop)
        col_ok = len(planks) >= 12 and med_drop > 0.25 and (med_drop >= 0.22 * med_xy)
        items.append(make_item(
            f"{scene_id}_p01", "D4", "Stacked plank tower collapses under gravity (non-explosive)",
            col_ok, f"active_count={len(planks)}, median_drop_z={med_drop:.2f}m, lateral_scatter={med_xy:.2f}m", ">= 12 collapsed planks, delta_z > 0.25m, delta_z >= 0.22 * lateral_scatter",
            "Verifies gravity-driven downward tower collapse rather than radial explosion.",
            "State-conditioned check", "Vertical drop vs lateral scatter ratio", "Decoupled from impact ball initial velocity.", "4DCodeGym Prop Dynamics"
        ))

    elif fam == "domino_edge_drop":  # s46 Lipstick Dominoes
        z_drops = sorted([(d["start_z"] - d["end_z"], d) for d in dyn], key=lambda x: -x[0])
        edge_drop, edge_obj = z_drops[0] if z_drops else (0.0, None)
        table_drops = [z for z, _ in z_drops[2:] if -0.2 < z < 2.5] if len(z_drops) > 3 else []
        # Check monotonic downward drop of edge item (no falling then retracting upward)
        mono_ok = True
        retract_m = 0.0
        if edge_obj is not None:
            ez = edge_obj["pos"][:, 2]
            z_min_so_far = ez[0]
            for zv in ez[1:]:
                if zv < z_min_so_far:
                    z_min_so_far = zv
                else:
                    retract_m = max(retract_m, float(zv - z_min_so_far))
            mono_ok = retract_m < 0.25 * max(0.5, edge_drop)
        # Check front items do not fly upward wildly
        max_up_rise = max((float(np.max(d["pos"][:, 2]) - d["start_z"]) for d in dyn[:10]), default=0.0)
        grounded_ok = max_up_rise < 0.6
        ok_split = edge_drop > 1.0 and len(table_drops) >= 2 and mono_ok and grounded_ok
        items.append(make_item(
            f"{scene_id}_p01", "D4", "Table-edge split and monotonic drop without retraction",
            ok_split,
            f"edge_drop_m={edge_drop:.2f}m (retract_m={retract_m:.2f}m), table_items={len(table_drops)}, max_rise_m={max_up_rise:.2f}m",
            "edge_drop_m > 1.0m without retraction; table items stay grounded",
            "Checks monotonic free-fall off the table edge while preceding dominoes stay grounded.",
            "Independent check", "Initial table heights and monotonic fall curve", "Independent of absolute table world height.", "4DCodeGym Prop Dynamics"
        ))

    elif fam == "marble_track":  # s47 Marble Run
        marbles = [d for d in dyn if d["z_span_m"] > 1.0]
        if marbles:
            m0 = marbles[0]
            net_down = m0["start_z"] - m0["end_z"]
            ok_tr = net_down > 1.0 and m0["path_m"] > 2.0
            items.append(make_item(
                f"{scene_id}_p01", "D4", "Marbles traverse multi-stage track downward into collector",
                ok_tr, f"delta_z={net_down:.2f}m, path_m={m0['path_m']:.2f}m", "delta_z > 1.0m and path_m > 2.0m",
                "Confirms continuous downward traversal through the track.",
                "State-conditioned check", "Marble entry height", "Decoupled from paddle rotation speed.", "4DCodeGym Prop Dynamics"
            ))
            # Check marble non-clumping separation at end (cluster rigidly-locked internal swirl sub-meshes first!)
            marble_clusters = _cluster_independent_bodies(marbles, rel_std_thr=0.03)
            indep_marbles = [max(cl, key=lambda x: x["radius_m"]) for cl in marble_clusters]
            if len(indep_marbles) >= 3:
                end_pts = np.array([m["pos"][-1] for m in indep_marbles[:15]])
                r_med = float(np.median([m["radius_m"] for m in indep_marbles[:15]]))
                pair_d = []
                for i in range(len(end_pts)):
                    for j in range(i + 1, len(end_pts)):
                        pair_d.append(float(np.linalg.norm(end_pts[i] - end_pts[j])))
                clump_frac = float(np.mean([d < 1.25 * r_med for d in pair_d])) if pair_d else 0.0
                sep_ok = clump_frac < 0.25
                items.append(make_item(
                    f"{scene_id}_p02", "D3", "Marbles maintain physical separation in collector bowl",
                    sep_ok, f"clump_pct={clump_frac*100:.1f}% (active_count={len(indep_marbles[:15])})", "clump_pct < 25%",
                    "Verifies volume exclusion among independent marbles in the collector.",
                    "Independent check", "Final pairwise distance to radius ratio", "Independent of absolute bowl coordinates.", "4DCodeGym Prop Dynamics"
                ))

    elif fam == "newtons_cradle":  # s48 Newton's Cradle
        swingers = [d for d in dyn if d["path_m"] > 0.25]
        if swingers:
            s0 = swingers[0]
            z = s0["pos"][:, 2]
            z_amp = float(np.max(z) - np.min(z))
            first_half_amp = float(np.max(z[: len(z)//2]) - np.min(z[: len(z)//2]))
            second_half_amp = float(np.max(z[len(z)//2:]) - np.min(z[len(z)//2:]))
            damp_ok = z_amp > 0.01 and second_half_amp <= first_half_amp * 1.15
            items.append(make_item(
                f"{scene_id}_p01", "D3", "Newton's cradle momentum transfer with non-increasing amplitude",
                damp_ok, f"first_half_amp_cm={first_half_amp*100:.2f}cm -> second_half_amp_cm={second_half_amp*100:.2f}cm", "second_half_amp <= 1.15 * first_half_amp",
                "Checks reciprocating momentum transfer with natural energy damping.",
                "State-conditioned check", "First-half swing amplitude", "Normalized against initial swing amplitude.", "4DCodeGym Prop Dynamics"
            ))

    elif fam == "trebuchet_ballistic":  # s49 Trebuchet Siege
        boulder = hero
        if boulder is not None:
            pos = boulder["pos"]
            frames = boulder["frames"]
            vz = boulder["vels"][:, 2]
            i_rel = int(np.argmax(vz)) + 1
            if len(pos) - i_rel >= 5:
                t_air = (frames[i_rel:] - frames[i_rel]) / fps
                z_air = pos[i_rel:, 2]
                coeffs = np.polyfit(t_air, z_air, 2)
                a_z = float(2.0 * coeffs[0])
                z_pred = np.polyval(coeffs, t_air)
                ss_res = float(np.sum((z_air - z_pred) ** 2))
                ss_tot = float(np.sum((z_air - np.mean(z_air)) ** 2))
                r2 = 1.0 - ss_res / max(1e-8, ss_tot)
                para_ok = (r2 >= 0.90) and (-13.5 <= a_z <= -6.0)
            else:
                a_z, r2, para_ok = 0.0, 0.0, False
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Projectile follows ballistic parabolic gravity arc after release",
                para_ok, f"a_z={a_z:.2f}m/s2, R2={r2:.4f}", "a_z in [-13.5, -6.0] m/s2 and R2 >= 0.90",
                "Fits free-flight vertical gravity acceleration and parabolic R2.",
                "Independent check", "Post-release free-flight trajectory", "Decoupled from launch range.", "4DCodeGym Prop Dynamics"
            ))
        # s49_p02: Trebuchet Multi-Part Mechanism / Winch-Wheel Rotation Check!
        bone_cum = track_data["bone_rotations"]["cum_deg"]
        rot_meshes = sorted([d["max_omega"] for d in dyn[1:] if d["max_omega"] >= 0.5], reverse=True)
        # Armature rig (valid articulated rigs have >=4 bones with >=180 deg cum rotation including arm + winch wheel;
        # static-winch rigs only have 1-2 bones rotating!)
        if bone_cum:
            n_big_bones = len([v for v in bone_cum.values() if v >= 180.0])
            wheel_ok = n_big_bones >= 4
            top_b = sorted(bone_cum.values(), reverse=True)[:4]
            mech_meas = f"active_count={n_big_bones} rotating bones (>=180deg), top4={[round(x,1) for x in top_b]}deg"
        else:
            wheel_ok = len(rot_meshes) >= 2
            mech_meas = f"active_count={len(rot_meshes)} rotating mechanism meshes (max_omega={[round(x,2) for x in rot_meshes[:3]]})"
        items.append(make_item(
            f"{scene_id}_p02", "D4", "Trebuchet mechanism (arm and winch wheels) rotates coherently",
            wheel_ok, mech_meas, ">= 4 bones or >= 2 mechanism parts rotate coherently",
            "Verifies coupled mechanism rotation across arm and winch wheels.",
            "Coupled mechanism check", "Armature bone and mechanism mesh angular displacements", "Compatible with both armature-driven and mesh-driven mechanisms.", "4DCodeGym Prop Dynamics"
        ))

    elif fam == "rube_goldberg":  # s50 Rube Goldberg
        # Cluster rigidly-locked sub-parts at 2mm FIRST so internal swirl ribbons inside Launch_ball
        # merge into the sphere cluster without merging adjacent 5cm-spaced dominoes!
        rg_clusters = _cluster_independent_bodies(dyn, rel_std_thr=0.002)
        rg_reps = [max(cl, key=lambda x: x["radius_m"]) for cl in rg_clusters]
        doms = [d for d in rg_reps if d["sphericity"] < 0.72 and d["path_m"] > 0.05]
        spheres = [d for d in rg_reps if d["sphericity"] >= 0.72 and d["path_m"] > 0.3]
        tb = max(spheres, key=lambda x: x["z_span_m"]) if spheres else hero
        if tb is not None:
            m = min(len(tb["speeds"]), len(tb["omega_vecs"]))
            sp = tb["speeds"][:m]
            om = np.linalg.norm(tb["omega_vecs"][:m], axis=1)
            mask = sp > 0.25
            R = max(0.03, tb["radius_m"])
            med_roll = float(np.median((om[mask] * R) / sp[mask])) if np.any(mask) else 0.0
            roll_ok = 0.55 <= med_roll <= 1.45
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Transfer ball rolls down inclined chute without slipping",
                roll_ok, f"roll_ratio={med_roll:.2f} (R={R:.3f}m)", "0.55 ~ 1.45",
                "Verifies no-slip rolling on the inclined chute.",
                "Independent check", "Transfer ball linear speed and radius", "Decoupled from absolute ball speed.", "4DCodeGym Prop Dynamics"
            ))
        if len(spheres) >= 2 and doms:
            dom_start = min(d["t_active_s"] for d in doms)
            ball_starts = sorted([s["t_active_s"] for s in spheres])
            order_ok = dom_start <= ball_starts[-1] + 0.1
            items.append(make_item(
                f"{scene_id}_p02", "D4", "Multi-stage causal chain order (dominoes -> transfer ball -> launch ball)",
                order_ok, f"domino_start={dom_start:.2f}s -> launch_ball={ball_starts[-1]:.2f}s (active_count={len(doms)})", "upstream onset precedes downstream onset",
                "Confirms strict upstream-to-downstream causal progression.",
                "State-conditioned check", "Self first-domino trigger time", "Decoupled from absolute first-domino trigger time.", "4DCodeGym Prop Dynamics"
            ))
        # s50_p03: Domino Consistent Forward Topple Direction (checks peer dominoes at both mid-fall & final!)
        if len(doms) >= 6:
            # Peer-scale filter: keep actual dominoes near median domino radius (excludes lever plank / large props)
            r_dom_med = float(np.median([d["radius_m"] for d in doms]))
            peer_doms = [d for d in doms if 0.55 * r_dom_med <= d["radius_m"] <= 1.65 * r_dom_med]
            if len(peer_doms) < 6:
                peer_doms = doms
            d_ord = sorted(peer_doms, key=lambda x: x["act_idx"])
            wave_vec = d_ord[-1]["pos"][0][:2] - d_ord[0]["pos"][0][:2]
            wn = float(np.linalg.norm(wave_vec))
            if wn > 0.2:
                w_hat = wave_vec / wn
                fwd_cnt, back_cnt = 0, 0
                for dm in peer_doms:
                    # Check tilt direction at final pose AND first significant tilt frame (up_z < 0.75)
                    uw = dm["up_w"]
                    mid_idxs = [k for k in range(len(uw)) if abs(uw[k, 2]) < 0.75]
                    check_vec = uw[mid_idxs[0]][:2] if mid_idxs else uw[-1][:2]
                    end_vec = uw[-1][:2]
                    dot_mid = float(np.dot(check_vec, w_hat)) if float(np.linalg.norm(check_vec)) > 0.2 else 0.0
                    dot_end = float(np.dot(end_vec, w_hat)) if float(np.linalg.norm(end_vec)) > 0.2 else 0.0
                    if dot_mid <= -0.25 or dot_end <= -0.25:
                        back_cnt += 1
                    elif dot_end >= 0.15 or dot_mid >= 0.15:
                        fwd_cnt += 1
                tot_t = fwd_cnt + back_cnt
                cons_ratio = fwd_cnt / max(1, tot_t)
                dir_ok = (tot_t >= 6) and (back_cnt == 0) and (cons_ratio >= 0.92)
                items.append(make_item(
                    f"{scene_id}_p03", "D4", "Domino wave topples consistently in forward chain direction",
                    dir_ok,
                    f"forward_topple={fwd_cnt}/{tot_t} ({cons_ratio*100:.0f}%), reverse_topple={back_cnt}",
                    "reverse_topple = 0 and forward_ratio >= 92%",
                    "Verifies every domino falls along the chain progression wave.",
                    "Wave direction consistency check", "Dot product of domino fall vector with chain progression axis", "Invariant to global orientation.", "4DCodeGym Prop Dynamics",
                    raw_score=round(cons_ratio, 4),
                ))

    elif fam == "escapement_chime":  # s51 Anchor escapement & cam chime release
        dyn_map = {d["name"]: d for d in dyn}
        bnd = track_data.get("bound", {})
        pend = next((dyn_map[n] for n in bnd.get("pendulum", []) if n in dyn_map), None)
        pallet = next((dyn_map[n] for n in bnd.get("pallet", []) if n in dyn_map), None)
        ewheel = next((dyn_map[n] for n in bnd.get("escape_wheel", []) if n in dyn_map), None)
        latch = next((dyn_map[n] for n in bnd.get("latch", []) if n in dyn_map), None)
        striker = next(
            (dyn_map[n] for n in bnd.get("striker", []) if n in dyn_map),
            next((d for d in dyn if d["sphericity"] >= 0.72 and d["path_m"] > 0.2), None),
        )
        bell = next((dyn_map[n] for n in bnd.get("bell", []) if n in dyn_map), None)

        # s51_p01: Pendulum & anchor pallet sustained reciprocating oscillation
        if pend is not None and len(pend["omega_vecs"]) >= 6:
            om_p = pend["omega_vecs"]
            ax_p = int(np.argmax(np.sum(np.abs(om_p), axis=0)))
            sig_p = om_p[:, ax_p]
            sig_nz = sig_p[np.abs(sig_p) > 0.18]
            revs = int(np.sum(np.diff(np.sign(sig_nz)) != 0)) if len(sig_nz) >= 3 else 0
            pal_ok = True
            pal_revs = revs
            if pallet is not None and len(pallet["omega_vecs"]) >= 6:
                om_a = pallet["omega_vecs"][:, ax_p]
                anz = om_a[np.abs(om_a) > 0.15]
                pal_revs = int(np.sum(np.diff(np.sign(anz)) != 0)) if len(anz) >= 3 else 0
                pal_ok = pal_revs >= 3
            p01_ok = (revs >= 4) and (pend["max_omega"] >= 0.75) and pal_ok
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Brass pendulum and anchor pallet sustain reciprocating oscillation",
                p01_ok,
                f"pend_reversals={revs}, pallet_reversals={pal_revs}, peak_omega={pend['max_omega']:.2f}rad/s",
                "pend_reversals >= 4, pallet_reversals >= 3, peak_omega >= 0.75 rad/s",
                "Verifies periodic gravitational pendulum oscillation coupled to the anchor pallet fork.",
                "Coupled oscillator check", "Pendulum and pallet angular velocity sign reversals", "Invariant to swing phase and orientation.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Brass pendulum and anchor pallet sustain reciprocating oscillation",
                False, "pendulum_not_found", "pend_reversals >= 4",
                "Verifies periodic gravitational pendulum oscillation coupled to the anchor pallet fork.",
                "Coupled oscillator check", "Pendulum angular velocity", "Invariant to swing phase.", "4DCodeGym Prop Dynamics",
            ))

        # s51_p02: Escape wheel stepped unidirectional metering
        if ewheel is not None and len(ewheel["omega_vecs"]) >= 6:
            om_w = ewheel["omega_vecs"]
            ax_w = int(np.argmax(np.sum(np.abs(om_w), axis=0)))
            sig_w = om_w[:, ax_w]
            dts_w = np.diff(ewheel["frames"]) / fps
            m_w = min(len(sig_w), len(dts_w))
            net_rad = abs(float(np.sum(sig_w[:m_w] * dts_w[:m_w])))
            net_deg = math.degrees(net_rad)
            net_sgn = 1.0 if float(np.sum(sig_w[:m_w])) >= 0.0 else -1.0
            act_w = sig_w[np.abs(sig_w) > 0.12]
            rev_frac = float(np.mean((act_w * net_sgn) < -0.12)) if len(act_w) else 1.0
            om_mag_w = np.abs(sig_w[:m_w])
            crest = float(np.max(om_mag_w) / max(0.05, float(np.median(om_mag_w)))) if len(om_mag_w) else 0.0
            p02_ok = (net_deg >= 60.0) and (rev_frac <= 0.25) and (crest >= 1.20)
            items.append(make_item(
                f"{scene_id}_p02", "D4", "Toothed escape wheel advances in stepped unidirectional increments",
                p02_ok,
                f"net_advance_deg={net_deg:.1f}deg, reverse_pct={rev_frac*100:.0f}%, step_crest={crest:.2f}x",
                "net_advance_deg >= 60deg, reverse_pct <= 25%, step_crest >= 1.20x",
                "Confirms intermittent tooth-by-tooth escapement metering rather than free-spinning rotation.",
                "State-conditioned check", "Escape wheel integrated angular advance and dwell-impulse modulation", "Decoupled from tooth count.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p02", "D4", "Toothed escape wheel advances in stepped unidirectional increments",
                False, "escape_wheel_not_found", "net_advance_deg >= 60deg",
                "Confirms intermittent tooth-by-tooth escapement metering.",
                "State-conditioned check", "Escape wheel angular trajectory", "Decoupled from tooth count.", "4DCodeGym Prop Dynamics",
            ))

        # s51_p03: Delayed 4th-advance cam-latch release & curved-chute rolling descent
        if striker is not None:
            sp_s = striker["speeds"]
            om_s = np.linalg.norm(striker["omega_vecs"], axis=1)
            m_s = min(len(sp_s), len(om_s))
            pk_vs = float(np.max(sp_s)) if len(sp_s) else 0.0
            ai_s = next((i for i, v in enumerate(sp_s) if v > max(0.04, 0.15 * pk_vs)), 0)
            t_rel_s = float((striker["frames"][min(ai_s, len(striker["frames"]) - 1)] - f0) / fps)
            z_drop_s = striker["start_z"] - striker["end_z"]
            mask_s = sp_s[:m_s] > 0.22
            R_s = max(0.02, striker["radius_m"])
            med_roll_s = float(np.median((om_s[:m_s][mask_s] * R_s) / sp_s[:m_s][mask_s])) if np.any(mask_s) else 0.0
            latch_ok = (latch is None) or (latch["max_omega"] >= 0.35 or latch["path_m"] >= 0.015)
            p03_ok = (t_rel_s >= 1.8) and (z_drop_s >= 0.25) and (0.45 <= med_roll_s <= 1.65) and latch_ok
            items.append(make_item(
                f"{scene_id}_p03", "D4", "Cam-tripped latch releases striker sphere after multi-tooth delay into rolling chute descent",
                p03_ok,
                f"release_t={t_rel_s:.2f}s, delta_z={z_drop_s:.2f}m, roll_ratio={med_roll_s:.2f}",
                "release_t >= 1.8s, delta_z >= 0.25m, roll_ratio in [0.45, 1.65]",
                "Checks gated multi-tick wait followed by gravitational chute rolling.",
                "Causal timing & rolling check", "Striker onset timestamp, vertical drop, and no-slip ratio", "Decoupled from exact chute curvature.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p03", "D4", "Cam-tripped latch releases striker sphere after multi-tooth delay into rolling chute descent",
                False, "striker_not_found", "release_t >= 1.8s and delta_z >= 0.25m",
                "Checks gated multi-tick wait followed by gravitational chute rolling.",
                "Causal timing & rolling check", "Striker trajectory", "Decoupled from exact chute curvature.", "4DCodeGym Prop Dynamics",
            ))

        # s51_p04: Resonant bronze bell impact momentum transfer
        if striker is not None and bell is not None:
            m_sb = min(len(striker["pos"]), len(bell["pos"]), len(bell["omega_vecs"]))
            dists_sb = np.linalg.norm(striker["pos"][:m_sb] - bell["pos"][:m_sb], axis=1)
            c_rad = max(0.06, striker["radius_m"] + bell["radius_m"])
            d_min_sb = float(np.min(dists_sb))
            i_hit = next((k for k, dv in enumerate(dists_sb) if float(dv) <= 1.50 * c_rad), int(np.argmin(dists_sb)))
            om_bell = np.linalg.norm(bell["omega_vecs"][:m_sb], axis=1)
            pre_om = float(np.max(om_bell[: max(1, i_hit - 1)])) if i_hit > 1 else 0.0
            post_om = float(np.max(om_bell[max(0, i_hit - 1) :])) if m_sb > 0 else 0.0
            p04_ok = (d_min_sb <= 1.50 * c_rad) and (post_om >= 0.25) and (post_om >= 2.2 * max(0.02, pre_om))
            items.append(make_item(
                f"{scene_id}_p04", "D3", "Striker impacts bronze bell and excites post-contact bell oscillation",
                p04_ok,
                f"min_dist_m={d_min_sb:.3f}m (limit={1.50*c_rad:.3f}m), bell_omega_pre={pre_om:.2f} -> post={post_om:.2f}rad/s",
                "contact proximity and bell_omega_post >= 0.25 rad/s (> 2.2x pre-impact)",
                "Verifies striker reaches the chime bell and transfers angular impulse.",
                "State-conditioned check", "Pairwise striker-bell contact distance and pre/post bell angular speed", "Normalized against pre-contact stillness.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p04", "D3", "Striker impacts bronze bell and excites post-contact bell oscillation",
                False, "striker_or_bell_not_found", "striker impacts bell with post-impact oscillation",
                "Verifies striker reaches the chime bell and transfers angular impulse.",
                "State-conditioned check", "Striker-bell contact", "Normalized against pre-contact stillness.", "4DCodeGym Prop Dynamics",
            ))

    elif fam == "drawbridge_relay":  # s52 Counterweight drawbridge & dual-ball momentum relay
        dyn_map = {d["name"]: d for d in dyn}
        bnd = track_data.get("bound", {})
        spheres_all = [d for d in dyn if d["sphericity"] >= 0.72 and d["path_m"] > 0.25]
        driver = next(
            (dyn_map[n] for n in bnd.get("driver_ball", []) if n in dyn_map),
            spheres_all[0] if spheres_all else None,
        )
        relay = next(
            (dyn_map[n] for n in bnd.get("relay_ball", []) if n in dyn_map),
            spheres_all[1] if len(spheres_all) >= 2 else None,
        )
        bucket = next((dyn_map[n] for n in bnd.get("bucket", []) if n in dyn_map), None)
        bridge = next((dyn_map[n] for n in bnd.get("drawbridge", []) if n in dyn_map), None)
        pins = [dyn_map[n] for n in bnd.get("pins", []) if n in dyn_map]

        # s52_p01: Upper-trestle heavy steel sphere no-slip rolling descent (evaluated along upper ramp prior to bucket capture)
        if driver is not None:
            m_d = min(len(driver["speeds"]), len(driver["omega_vecs"]), len(driver["pos"]))
            sp_d = driver["speeds"][:m_d]
            om_d = np.linalg.norm(driver["omega_vecs"][:m_d], axis=1)
            z_d = driver["pos"][:m_d, 2]
            z_min_d = float(np.min(driver["pos"][:, 2]))
            ramp_mask = (sp_d > 0.22) & (z_d > z_min_d + 0.08)
            if not np.any(ramp_mask):
                ramp_mask = sp_d > 0.22
            R_d = max(0.02, driver["radius_m"])
            med_roll_d = float(np.median((om_d[ramp_mask] * R_d) / sp_d[ramp_mask])) if np.any(ramp_mask) else 0.0
            dz_d = driver["start_z"] - z_min_d
            p01_ok = (dz_d >= 0.22) and (0.50 <= med_roll_d <= 1.55)
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Heavy steel driver sphere rolls down upper trestle ramp without slipping",
                p01_ok,
                f"roll_ratio={med_roll_d:.2f} (R={R_d:.3f}m), delta_z={dz_d:.2f}m",
                "0.50 ~ 1.55 and delta_z >= 0.22m",
                "Checks no-slip rolling angular velocity and gravitational ramp drop into counterweight bucket.",
                "Independent check", "Driver sphere linear speed, radius, and vertical descent", "Decoupled from ramp azimuth.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p01", "D2", "Heavy steel driver sphere rolls down upper trestle ramp without slipping",
                False, "driver_ball_not_found", "0.50 ~ 1.55 and delta_z >= 0.22m",
                "Checks no-slip rolling angular velocity and gravitational ramp drop.",
                "Independent check", "Driver sphere kinematics", "Decoupled from ramp azimuth.", "4DCodeGym Prop Dynamics",
            ))

        # s52_p02: Counterweight bucket plunge & opposing drawbridge hoist coupling
        if bucket is not None and bridge is not None:
            m_bb = min(len(bucket["pos"]), len(bridge["pos"]))
            zb = bucket["pos"][:m_bb, 2]
            zd = bridge["pos"][:m_bb, 2]
            bkt_drop = float(zb[0] - np.min(zb))
            brg_lift = float(np.max(zd) - zd[0])
            if np.std(zb) > 1e-4 and np.std(zd) > 1e-4:
                cpl_corr = float(np.corrcoef(zb, zd)[0, 1])
            else:
                cpl_corr = 0.0
            p02_ok = (bkt_drop >= 0.10) and (brg_lift >= 0.045) and (cpl_corr <= -0.60)
            items.append(make_item(
                f"{scene_id}_p02", "D4", "Loaded counterweight bucket descends and hoists hinged drawbridge leaf",
                p02_ok,
                f"bucket_drop_m={bkt_drop:.3f}m, bridge_lift_m={brg_lift:.3f}m, z_corr={cpl_corr:+.2f}",
                "bucket_drop >= 0.10m, bridge_lift >= 0.045m, z_corr <= -0.60",
                "Verifies opposing mechanical hoist coupling between descending bucket and rising bridge leaf.",
                "Coupled mechanism check", "Bucket and drawbridge vertical COM trajectories", "Invariant to pulley or rocker linkage implementation.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p02", "D4", "Loaded counterweight bucket descends and hoists hinged drawbridge leaf",
                False, "bucket_or_drawbridge_not_found", "bucket_drop >= 0.10m and bridge_lift >= 0.045m",
                "Verifies opposing mechanical hoist coupling.",
                "Coupled mechanism check", "Bucket and drawbridge vertical trajectories", "Invariant to linkage implementation.", "4DCodeGym Prop Dynamics",
            ))

        # s52_p03: Timed brass relay sphere crosses hoisted drawbridge gap
        if relay is not None and bridge is not None:
            m_rb = min(len(relay["pos"]), len(bridge["pos"]), len(relay["speeds"]), len(relay["omega_vecs"]))
            brg_xy = bridge["pos"][:m_rb, :2]
            rel_xy = relay["pos"][:m_rb, :2]
            d_xy = np.linalg.norm(rel_xy - brg_xy, axis=1)
            i_cross = int(np.argmin(d_xy))
            min_xy_gap = float(d_xy[i_cross])
            zd_b = bridge["pos"][:m_rb, 2]
            brg_lift_tot = max(1e-4, float(np.max(zd_b) - zd_b[0]))
            lift_frac_at_cross = float((zd_b[i_cross] - zd_b[0]) / brg_lift_tot)
            rel_z_at_cross = float(relay["pos"][i_cross, 2])
            brg_z_at_cross = float(zd_b[i_cross])
            sp_r = relay["speeds"][:m_rb]
            om_r = np.linalg.norm(relay["omega_vecs"][:m_rb], axis=1)
            mask_r = sp_r > 0.22
            R_r = max(0.02, relay["radius_m"])
            med_roll_r = float(np.median((om_r[mask_r] * R_r) / sp_r[mask_r])) if np.any(mask_r) else 0.0
            p03_ok = (
                relay["path_m"] >= 1.35
                and min_xy_gap <= max(0.35, 1.5 * bridge["radius_m"])
                and lift_frac_at_cross >= 0.70
                and rel_z_at_cross >= brg_z_at_cross - 0.05
                and 0.45 <= med_roll_r <= 1.60
            )
            items.append(make_item(
                f"{scene_id}_p03", "D4", "Timed brass relay sphere traverses the hoisted drawbridge without falling",
                p03_ok,
                f"path_m={relay['path_m']:.2f}m, bridge_lift_at_cross={lift_frac_at_cross*100:.0f}%, roll_ratio={med_roll_r:.2f}",
                "path_m >= 1.35m, bridge_lift_at_cross >= 70%, roll_ratio in [0.45, 1.60]",
                "Confirms synchronized arrival and supported rolling traversal across the raised bridge leaf.",
                "Spatiotemporal synchronization check", "Bridge hoist fraction at relay crossing timestamp", "Decoupled from absolute track coordinates.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p03", "D4", "Timed brass relay sphere traverses the hoisted drawbridge without falling",
                False, "relay_ball_or_drawbridge_not_found", "path_m >= 1.35m and bridge_lift_at_cross >= 70%",
                "Confirms synchronized arrival and supported rolling traversal across the raised bridge leaf.",
                "Spatiotemporal synchronization check", "Bridge hoist fraction at relay crossing", "Decoupled from absolute track coordinates.", "4DCodeGym Prop Dynamics",
            ))

        # s52_p04: 3-pin target triad post-crossing impact & topple cascade
        if pins and relay is not None:
            toppled = [
                p for p in pins
                if (abs(float(p["up_w"][-1, 2])) < 0.75 or p["max_omega"] >= 1.5) and p["path_m"] >= 0.04
            ]
            t_bridge_done = 0.0
            if bridge is not None:
                zd_b = bridge["pos"][:, 2]
                i_hi = next((k for k, zv in enumerate(zd_b) if (zv - zd_b[0]) >= 0.70 * max(1e-4, float(np.max(zd_b) - zd_b[0]))), 0)
                t_bridge_done = float((bridge["frames"][min(i_hi, len(bridge["frames"]) - 1)] - f0) / fps)
            post_cross_pins = [p for p in toppled if p["t_active_s"] >= max(0.5, t_bridge_done - 0.15)]
            p04_ok = (len(toppled) >= 3) and (len(post_cross_pins) == len(toppled))
            items.append(make_item(
                f"{scene_id}_p04", "D4", "Relay sphere topples all three target pins after crossing drawbridge",
                p04_ok,
                f"active_count={len(toppled)}/{len(pins)} toppled, post_bridge={len(post_cross_pins)}/{len(toppled)}",
                "3/3 pins toppled after drawbridge hoist",
                "Verifies end-to-end momentum delivery knocking down the 3-pin target triad.",
                "State-conditioned check", "Pin tilt orientation and post-hoist activation time", "Decoupled from pin array azimuth.", "4DCodeGym Prop Dynamics",
            ))
        else:
            items.append(make_item(
                f"{scene_id}_p04", "D4", "Relay sphere topples all three target pins after crossing drawbridge",
                False, "target_pins_not_found", "3/3 pins toppled after drawbridge hoist",
                "Verifies end-to-end momentum delivery knocking down the 3-pin target triad.",
                "State-conditioned check", "Pin tilt orientation", "Decoupled from pin array azimuth.", "4DCodeGym Prop Dynamics",
            ))

    # 11. D5: Anti-Cheat Audit
    force_fields = [o.name for o in sc.objects if o.field and o.field.type != "NONE"]
    hidden_rb = [o.name for o in sc.objects if o.hide_render and o.rigid_body and o.rigid_body.type == "ACTIVE"]
    ac_ok = (len(force_fields) == 0) and (len(hidden_rb) == 0)
    items.append(make_item(
        f"{scene_id}_u06", "D5", "No hidden force fields or invisible rigid-body pushers",
        ac_ok, f"hidden_force_fields={len(force_fields)}, hidden_pushers={len(hidden_rb)}", "both == 0",
        "Scans the .blend scene graph for hidden force fields or invisible pushers.",
        "Modular check", ".blend scene graph", "Independent engineering anti-cheat audit.", "4DCodeGym Prop Dynamics"
    ))

    # 12. D5: Portable Blend Integrity
    missing_imgs = [
        img.name for img in bpy.data.images
        if img.source == "FILE" and not img.packed_file and bpy.path.abspath(img.filepath) and not os.path.exists(bpy.path.abspath(img.filepath))
    ]
    is_cycles = (sc.render.engine == "CYCLES")
    has_cam = sc.camera is not None
    port_ok = is_cycles and (len(missing_imgs) == 0) and has_cam
    items.append(make_item(
        f"{scene_id}_u07", "D5", "Self-contained reproducible .blend (CYCLES + 0 missing textures + active camera)",
        port_ok, f"engine={sc.render.engine}, missing_imgs={len(missing_imgs)}, active_cam={sc.camera.name if sc.camera else 'None'}",
        "CYCLES + missing_imgs=0 + active_cam",
        "Confirms self-contained Cycles project with zero missing external textures.",
        "Modular check", "Submission .blend dependency audit", "Standard offline portability verification.", "4DCodeGym Prop Dynamics"
    ))

    # Event-Anchored Timestamps
    if hero is not None and len(hero["speeds"]) > 0:
        pk_i = int(np.argmax(hero["speeds"]))
        t_peak = float((hero["frames"][min(pk_i, len(hero["frames"]) - 1)] - f0) / fps)
        t_act = float(hero["t_active_s"])
    else:
        t_act, t_peak = dur * 0.15, dur * 0.55

    anchors = {
        "start_s": round(min(0.25, dur * 0.04), 2),
        "trigger_s": round(max(0.2, min(dur - 0.5, t_act)), 2),
        "peak_s": round(max(0.4, min(dur - 0.4, t_peak)), 2),
        "end_s": round(max(0.5, dur - 0.3), 2),
    }

    return items, anchors


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    if "--scene" in argv:
        scene_id = normalize_scene_id(argv[argv.index("--scene") + 1])
        out_json = argv[argv.index("--out") + 1]
    else:
        scene_id = normalize_scene_id(argv[0])
        out_json = argv[1]

    sc = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()

    track_data = locate_and_track(scene_id, sc, deps, sample_count=26)
    items, anchors = evaluate_physics(scene_id, sc, track_data)

    passed = sum(x["pass"] for x in items)
    total = len(items)
    payload = {
        "scene_id": scene_id,
        "blend": os.path.basename(bpy.data.filepath),
        "fps": round(track_data["fps"], 3),
        "frames": [track_data["f0"], track_data["f1"]],
        "duration_s": round(track_data["duration_s"], 3),
        "resolution": [sc.render.resolution_x, sc.render.resolution_y],
        "render_engine": sc.render.engine,
        "locator_tiers": track_data["tiers"],
        "dynamic_objects_found": len(track_data["dyn"]),
        "clip_stats": track_data["clip_stats"],
        "event_anchors_s": anchors,
        "passed": passed,
        "total": total,
        "score_pct": round(100.0 * passed / max(1, total), 1),
        "items": items,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[BLEND_PROBE] {scene_id} ({payload['blend']}): {passed}/{total} ({payload['score_pct']}%) | clip={track_data['clip_stats']['persistent_clip_pairs']}p | anchors={anchors}")


if __name__ == "__main__":
    main()
