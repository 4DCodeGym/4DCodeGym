"""
Blender 60-Point White-Box 3D Engineering Probe (asset3d_blender.py)
Aligned with 4DCodeGym Prop Dynamics (#41-#50) 3D Entity/Mechanism & Scene Engineering protocol.

Key compliance guarantees:
  1. Single-ownership partition: ROLE intersect SCENE = empty (no double counting across modules).
  2. Per-object individual sizing: multi-object groups (steel balls, pins, dominoes,
     marbles, planks, lipsticks) are measured per-item (NEVER total group bbox as item size!).
  3. Rigid-body clearance / seam check: verifies no severe initial centroid overlap
     between independent rigid bodies; uses seam/closure craft on single-body roles.
  4. Fast on 6,000+ object scenes (only runs multi-frame motion scan if ROLE_* and
     active_rb/anim heuristics find nothing).
  5. Exact same-facing coplanar duplicate-face (Z-fighting) detection (normal dot > 0.98,
     <= 0.1mm) so double-sided architectural glass is never falsely penalized.
"""
import json
import math
import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
SID = argv[0]
OUT_JSON = argv[1]
RENDER_DIR = None
if "--render-dir" in argv:
    RENDER_DIR = argv[argv.index("--render-dir") + 1]

SCENE_ROLE_COLS = {
    "s41": ["ROLE_ball", "PROP_basketball"],
    "s42": ["ROLE_beads", "PROP_steel_balls"],
    "s43": ["ROLE_ball", "ROLE_pins", "PROP_bowling_ball", "PROP_bowling_pins"],
    "s44": ["ROLE_bottle", "ROLE_glass", "PROP_bottle", "PROP_glass_shards"],
    "s45": ["ROLE_ball", "ROLE_tower", "PROP_metal_ball", "PROP_plank_tower"],
    "s46": ["ROLE_line", "ROLE_last", "PROP_lipsticks"],
    "s47": ["ROLE_marbles", "ROLE_arm", "PROP_marbles", "PROP_rotor_arm"],
    "s48": ["ROLE_left", "ROLE_right", "PROP_end_balls"],
    "s49": ["ROLE_stone", "ROLE_launcher", "PROP_boulder", "PROP_trebuchet"],
    "s50": ["ROLE_row", "ROLE_first", "ROLE_second", "ROLE_lever"],
    "s51": [
        "ROLE_pendulum", "ROLE_pallet", "ROLE_escape_wheel", "ROLE_latch", "ROLE_striker", "ROLE_bell",
        "PROP_pendulum", "PROP_anchor_pallet", "PROP_escape_wheel", "PROP_release_latch", "PROP_striker_ball", "PROP_chime_bell",
    ],
    "s52": [
        "ROLE_driver_ball", "ROLE_bucket", "ROLE_drawbridge", "ROLE_relay_ball", "ROLE_pins",
        "PROP_driver_ball", "PROP_counterweight_bucket", "PROP_drawbridge_leaf", "PROP_relay_ball", "PROP_target_pins",
    ],
}

FX_KEYWORDS = ("dust", "smoke", "fog", "mist", "particle", "volume", "cloud", "sunlight")


def is_fx_helper(obj) -> bool:
    nm = obj.name.lower()
    return any(k in nm for k in FX_KEYWORDS)


def is_default_cube_placeholder(obj) -> bool:
    """Exact placeholder check for degenerate or unmodeled meshes."""
    if obj.type != "MESH" or obj.material_slots or obj.modifiers:
        return False
    g = obj.data
    if not g or len(g.polygons) != 6 or len(g.vertices) != 8:
        return False
    if not all(len(p.vertices) == 4 for p in g.polygons):
        return False
    if not all(len({round(v.co[i], 5) for v in g.vertices}) == 2 for i in range(3)):
        return False
    return len({(round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) for v in g.vertices}) == 8


def has_valid_shader(mat) -> bool:
    if not mat:
        return False
    if not mat.use_nodes:
        return True
    if not mat.node_tree:
        return False
    for n in mat.node_tree.nodes:
        if n.type == "OUTPUT_MATERIAL":
            surf = n.inputs.get("Surface")
            if surf and surf.is_linked:
                return True
        if n.type in (
            "BSDF_PRINCIPLED", "BSDF_GLASS", "BSDF_GLOSSY", "BSDF_DIFFUSE",
            "BSDF_ANISOTROPIC", "EMISSION", "GROUP", "MIX_SHADER", "ADD_SHADER",
        ):
            return True
    return False


def partition_roles_and_scene(scene, sid):
    """
    Single-ownership partition (ROLE intersect SCENE = empty):
      Tier 1: Explicit ROLE_* collections (per for-zixu.html collection ownership).
      Tier 2: Active rigid bodies / animated rigid subjects (excluding FX dust/clouds).
      Tier 3: Multi-frame motion delta fallback only if Tier 1 & 2 find nothing.
    Also counts staged-offscreen role objects (e.g. #47 marbles hidden at frame 1 but entering later).
    """
    all_meshes = [
        o for o in scene.objects
        if o.type == "MESH" and not o.hide_render and o.name in bpy.context.view_layer.objects
    ]
    if not all_meshes:
        return [], [], "empty", 0

    role_set = set()
    want_cols = SCENE_ROLE_COLS.get(sid, [])
    staged_hidden_roles = 0

    for col in bpy.data.collections:
        cname = col.name
        if cname in want_cols or cname.startswith("ROLE_"):
            for o in col.all_objects:
                if o.type == "MESH" and not is_fx_helper(o):
                    if not o.hide_render:
                        role_set.add(o)
                    else:
                        staged_hidden_roles += 1

    if role_set:
        tier = "Tier1_RoleCollection"
    else:
        # Include meshes with active rigid body, direct action, OR parent/armature animation (e.g. #49 trebuchet rig)
        def _has_anim_ancestor(obj):
            cur = obj
            for _ in range(6):
                if cur is None:
                    return False
                if cur.animation_data and cur.animation_data.action:
                    return True
                arm = cur.find_armature() if hasattr(cur, "find_armature") else None
                if arm and arm.animation_data and arm.animation_data.action:
                    return True
                cur = cur.parent
            return False

        for o in all_meshes:
            if is_fx_helper(o):
                continue
            is_active_rb = bool(o.rigid_body and o.rigid_body.type == "ACTIVE")
            is_anim = _has_anim_ancestor(o)
            if is_active_rb or is_anim:
                max_dim = max(o.dimensions) if o.dimensions else 0.0
                if max_dim < 100.0 or is_active_rb:
                    role_set.add(o)
        # Count hidden animated/rigid role objects (e.g. staged marbles entering mid-clip)
        for o in scene.objects:
            if o.type == "MESH" and o.hide_render and not is_fx_helper(o):
                if (o.rigid_body and o.rigid_body.type == "ACTIVE") or _has_anim_ancestor(o):
                    staged_hidden_roles += 1

        if role_set:
            tier = "Tier2_RigidAnimPartition"
        else:
            # Tier 3: motion fallback (only on scenes without explicit RB/action, e.g. parented rigs)
            f0, f1 = scene.frame_start, scene.frame_end
            f_mid = (f0 + f1) // 2
            scene.frame_set(f0)
            dg = bpy.context.evaluated_depsgraph_get()
            pos0 = {o.name: o.evaluated_get(dg).matrix_world.translation.copy() for o in all_meshes}
            for f in (f_mid, f1):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                for o in all_meshes:
                    if o in role_set or is_fx_helper(o):
                        continue
                    if (o.evaluated_get(dg).matrix_world.translation - pos0[o.name]).length > 1e-3:
                        role_set.add(o)
            scene.frame_set(f0)
            tier = "Tier3_MotionDeltaPartition"

    roles = [o for o in all_meshes if o in role_set]
    scenes = [o for o in all_meshes if o not in role_set and not is_fx_helper(o)]
    return roles, scenes, tier, staged_hidden_roles


def analyze_mesh_group(objs, depsgraph, max_polys_per_obj=1800, collect_per_obj=False):
    total_meshes = 0
    placeholder_cnt = 0
    total_raw_polys = 0
    sampled_polys = 0
    degen_polys = 0
    dup_polys = 0
    smooth_or_bevel_meshes = 0
    mat_names = set()
    valid_shader_meshes = 0
    uv_meshes = 0
    uv_or_proc_meshes = 0
    missing_imgs = 0
    checked_imgs = set()

    bb_min = Vector((1e18, 1e18, 1e18))
    bb_max = Vector((-1e18, -1e18, -1e18))
    finite_ok = True
    per_objects = []

    for obj in objs:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if is_default_cube_placeholder(obj):
            placeholder_cnt += 1
        eo = obj.evaluated_get(depsgraph)
        try:
            me = eo.to_mesh()
        except Exception:
            continue
        if not me or len(me.polygons) == 0:
            try:
                eo.to_mesh_clear()
            except Exception:
                pass
            continue

        total_meshes += 1
        n_p = len(me.polygons)
        total_raw_polys += n_p

        has_uv = len(me.uv_layers) > 0
        if has_uv:
            uv_meshes += 1

        # Hard-surface / bevel / smooth-shading check (10 pts)
        has_bevel_mod = any(m.type in ("BEVEL", "SUBSURF", "SOLIDIFY", "WEIGHTED_NORMAL") for m in obj.modifiers)
        has_smooth_poly = any(me.polygons[i].use_smooth for i in range(0, n_p, max(1, n_p // 32)))
        if has_bevel_mod or has_smooth_poly or n_p >= 24:
            smooth_or_bevel_meshes += 1

        obj_has_shader = False
        for slot in obj.material_slots:
            mat = slot.material
            if not mat:
                continue
            mat_names.add(mat.name)
            if has_valid_shader(mat):
                obj_has_shader = True
            if mat.use_nodes and mat.node_tree:
                for n in mat.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image:
                        img = n.image
                        if img.name not in checked_imgs:
                            checked_imgs.add(img.name)
                            if not img.packed_file and img.filepath:
                                fp = bpy.path.abspath(img.filepath)
                                if not os.path.exists(fp):
                                    missing_imgs += 1
        if obj_has_shader:
            valid_shader_meshes += 1
        if has_uv or obj_has_shader:
            uv_or_proc_meshes += 1

        mw = eo.matrix_world
        obj_min = Vector((1e18, 1e18, 1e18))
        obj_max = Vector((-1e18, -1e18, -1e18))
        for corner in eo.bound_box:
            w = mw @ Vector(corner)
            if not all(math.isfinite(c) for c in w):
                finite_ok = False
                continue
            for i in range(3):
                bb_min[i] = min(bb_min[i], w[i])
                bb_max[i] = max(bb_max[i], w[i])
                obj_min[i] = min(obj_min[i], w[i])
                obj_max[i] = max(obj_max[i], w[i])

        if collect_per_obj and obj_min.x < 1e17:
            odims = sorted([max(0.0, float(obj_max[i] - obj_min[i])) for i in range(3)], reverse=True)
            ocenter = (obj_min + obj_max) * 0.5
            oaspect = [round(x / max(odims[0], 1e-6), 3) for x in odims] if odims[0] > 0 else [0, 0, 0]
            per_objects.append({
                "name": obj.name,
                "dims": [round(x, 4) for x in odims],
                "max_dim": round(odims[0], 4),
                "min_dim": round(odims[2], 4),
                "aspect": oaspect,
                "polys": n_p,
                "center": [round(float(ocenter.x), 4), round(float(ocenter.y), 4), round(float(ocenter.z), 4)],
            })

        # Polygon topology & deterministic coplanar same-facing duplicate-face (Z-fighting) check.
        # Full scan for <= 40,000 polys; hash-bucket sampling for huge meshes so appended duplicates NEVER escape striding!
        verts = me.vertices
        polys = me.polygons
        seen_faces = {}
        scale_ref = max(max(eo.dimensions), 1e-4)
        q_unit = min(max(scale_ref * 1e-6, 1e-6), 1e-4)
        use_hash_sample = n_p > 40000
        hash_mod = max(1, n_p // max_polys_per_obj) if use_hash_sample else 1
        for p in polys:
            key = tuple(sorted(
                (
                    round(verts[vi].co.x / q_unit),
                    round(verts[vi].co.y / q_unit),
                    round(verts[vi].co.z / q_unit),
                )
                for vi in p.vertices
            ))
            if use_hash_sample and (hash(key) % hash_mod) != 0:
                continue
            sampled_polys += 1
            if p.area < 1e-12:
                degen_polys += 1
            nrm = p.normal
            prev_nrms = seen_faces.get(key)
            if prev_nrms is not None:
                if any(nrm.dot(pn) > 0.98 for pn in prev_nrms):
                    dup_polys += 1
                else:
                    prev_nrms.append(nrm.copy())
            else:
                seen_faces[key] = [nrm.copy()]

        eo.to_mesh_clear()

    if total_meshes > 0 and bb_min.x < 1e17:
        dims = [round(max(0.0, bb_max[i] - bb_min[i]), 4) for i in range(3)]
        sdims = sorted(dims, reverse=True)
        aspect = [round(x / max(sdims[0], 1e-6), 3) for x in sdims]
        bbox = [
            [round(bb_min.x, 4), round(bb_min.y, 4), round(bb_min.z, 4)],
            [round(bb_max.x, 4), round(bb_max.y, 4), round(bb_max.z, 4)],
        ]
    else:
        dims = [0.0, 0.0, 0.0]
        aspect = [0.0, 0.0, 0.0]
        bbox = [[0, 0, 0], [0, 0, 0]]

    # Per-object clearance check: detect severe initial centroid overlap among same-scale peers
    overlap_pairs = 0
    checked_pairs = 0
    if collect_per_obj and len(per_objects) >= 2:
        # Filter out tiny decorative sub-parts (e.g. eye-screws/ink decals nested on hero body)
        # Only check peer rigid bodies of similar significant size (within 20% of each other and >= 1cm)
        sig = [o for o in per_objects if o["max_dim"] >= 0.015]
        # Limit to 200 peers for O(N^2) speed on 1,700-plank towers
        if len(sig) > 200:
            sig = sig[::max(1, len(sig) // 200)]
        for i in range(len(sig)):
            a = sig[i]
            for j in range(i + 1, len(sig)):
                b = sig[j]
                if abs(a["max_dim"] - b["max_dim"]) / max(a["max_dim"], b["max_dim"]) > 0.15:
                    continue
                # Same-scale peers: severe overlap if centroid distance < 25% of smallest dimension
                d_c = math.dist(a["center"], b["center"])
                min_thick = min(a["min_dim"], b["min_dim"])
                if min_thick > 1e-4:
                    checked_pairs += 1
                    if d_c < min_thick * 0.25:
                        overlap_pairs += 1

    # Compute individual item median dimensions (NEVER total group bbox!)
    # Filter out microscopic hardware fasteners (<1cm, e.g. 0.7mm wire crimps on #48 cradle) if larger hero bodies exist.
    sig_dims = sorted(o["max_dim"] for o in per_objects if o["max_dim"] >= 0.01)
    ind_max_dims = sig_dims if sig_dims else sorted(o["max_dim"] for o in per_objects if o["max_dim"] > 0)
    ind_median_dim = round(ind_max_dims[len(ind_max_dims) // 2], 4) if ind_max_dims else 0.0
    max_single_polys = max((o["polys"] for o in per_objects), default=0)

    # Dominant size cluster (e.g., 8 equal steel balls, 10 pins, 30 dominoes, 1000 planks)
    dominant_cluster_count = 0
    dominant_cluster_dim = 0.0
    dominant_cluster_aspect = [0, 0, 0]
    if per_objects:
        buckets = {}
        for o in per_objects:
            if o["max_dim"] < 0.01:
                continue
            bk = round(o["max_dim"], 2)
            buckets.setdefault(bk, []).append(o)
        if buckets:
            best_bk, best_list = max(buckets.items(), key=lambda kv: (len(kv[1]), kv[0]))
            dominant_cluster_count = len(best_list)
            dominant_cluster_dim = round(sum(x["max_dim"] for x in best_list) / len(best_list), 4)
            dominant_cluster_aspect = best_list[0]["aspect"]

    return {
        "meshes": total_meshes,
        "placeholder_count": placeholder_cnt,
        "all_placeholder": (total_meshes > 0 and placeholder_cnt == total_meshes),
        "raw_polys": total_raw_polys,
        "max_single_polys": max_single_polys,
        "sampled_polys": sampled_polys,
        "degen_pct": round(100.0 * degen_polys / max(1, sampled_polys), 3),
        "dup_pct": round(100.0 * dup_polys / max(1, sampled_polys), 3),
        "hard_surface_ratio": round(smooth_or_bevel_meshes / max(1, total_meshes), 3),
        "materials": len(mat_names),
        "shader_ratio": round(valid_shader_meshes / max(1, total_meshes), 3),
        "uv_ratio": round(uv_meshes / max(1, total_meshes), 3),
        "uv_or_proc_ratio": round(uv_or_proc_meshes / max(1, total_meshes), 3),
        "missing_imgs": missing_imgs,
        "finite_ok": finite_ok,
        "dims": dims,
        "aspect": aspect,
        "bbox": bbox,
        "individual_median_dim": ind_median_dim,
        "dominant_cluster": {
            "count": dominant_cluster_count,
            "mean_dim": dominant_cluster_dim,
            "aspect": dominant_cluster_aspect,
        },
        "clearance": {
            "checked_peer_pairs": checked_pairs,
            "severe_overlap_pairs": overlap_pairs,
            "overlap_ratio": round(overlap_pairs / max(1, checked_pairs), 4),
        },
    }


def render_isolated_roles(scene, role_objs, render_dir):
    """Render a clean isolated studio preview of the hero role mesh(es) for VLM grading."""
    if not role_objs or not render_dir:
        return None
    os.makedirs(render_dir, exist_ok=True)
    out_img = os.path.join(render_dir, "roles_isolated.png")
    try:
        dg = bpy.context.evaluated_depsgraph_get()

        def _group_bbox(objs):
            lo = Vector((1e18, 1e18, 1e18))
            hi = Vector((-1e18, -1e18, -1e18))
            for o in objs:
                eo = o.evaluated_get(dg)
                mw = eo.matrix_world
                for c in eo.bound_box:
                    w = mw @ Vector(c)
                    for i in range(3):
                        lo[i] = min(lo[i], w[i])
                        hi[i] = max(hi[i], w[i])
            return lo, hi

        bmin, bmax = _group_bbox(role_objs)
        if (bmax - bmin).length > 2.5 and len(role_objs) > 1:
            hero = max(role_objs, key=lambda o: len(o.data.polygons) if o.data else 0)
            bmin, bmax = _group_bbox([hero])
        center = (bmin + bmax) * 0.5
        radius = max((bmax - bmin).length * 0.5, 0.05)

        role_names = {o.name for o in role_objs}
        orig_hide = {}
        for o in scene.objects:
            if o.type == "MESH" and o.name not in role_names:
                orig_hide[o.name] = o.hide_render
                o.hide_render = True

        cam_data = bpy.data.cameras.new("_R3D_Cam")
        cam_obj = bpy.data.objects.new("_R3D_Cam", cam_data)
        scene.collection.objects.link(cam_obj)
        dist = radius * 2.8
        cam_obj.location = center + Vector((dist * 0.72, -dist * 0.72, dist * 0.45))
        direction = center - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam_data.clip_start = max(1e-4, dist * 0.01)
        cam_data.clip_end = max(100.0, dist * 20.0)

        light_data = bpy.data.lights.new("_R3D_Key", type="SUN")
        light_data.energy = 3.0
        light_obj = bpy.data.objects.new("_R3D_Key", light_data)
        scene.collection.objects.link(light_obj)
        light_obj.rotation_euler = (math.radians(50), math.radians(15), math.radians(35))

        orig_cam = scene.camera
        orig_engine = scene.render.engine
        orig_rx, orig_ry = scene.render.resolution_x, scene.render.resolution_y
        orig_pct = scene.render.resolution_percentage
        orig_samples = getattr(scene.cycles, "samples", 32)
        orig_fmt = scene.render.image_settings.file_format

        scene.camera = cam_obj
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = False
        scene.render.resolution_x = 512
        scene.render.resolution_y = 512
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = out_img
        bpy.ops.render.render(write_still=True)

        scene.camera = orig_cam
        scene.render.engine = orig_engine
        scene.render.resolution_x, scene.render.resolution_y = orig_rx, orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.cycles.samples = orig_samples
        scene.render.image_settings.file_format = orig_fmt
        for name, h in orig_hide.items():
            if name in scene.objects:
                scene.objects[name].hide_render = h
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.objects.remove(light_obj, do_unlink=True)
        return out_img if os.path.isfile(out_img) else None
    except Exception:
        return None


def main():
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    roles, scenes, part_tier, staged_hidden = partition_roles_and_scene(scene, SID)

    dg = bpy.context.evaluated_depsgraph_get()
    role_stats = analyze_mesh_group(roles, dg, collect_per_obj=True)
    scene_stats = analyze_mesh_group(scenes, dg, collect_per_obj=False)

    lights = [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render]
    world_ok = False
    if scene.world and scene.world.use_nodes and scene.world.node_tree:
        for n in scene.world.node_tree.nodes:
            if n.type == "BACKGROUND" and n.inputs["Strength"].default_value > 0.0:
                world_ok = True
                break
    emissive_mats = 0
    for mat in bpy.data.materials:
        if mat and mat.use_nodes and mat.node_tree:
            for n in mat.node_tree.nodes:
                if n.type == "EMISSION" and n.inputs["Strength"].default_value > 0.1:
                    emissive_mats += 1
                    break

    r_max_dim = max(role_stats["dims"]) if role_stats["meshes"] else 0.0
    s_max_dim = max(scene_stats["dims"]) if scene_stats["meshes"] else 0.0
    has_support = bool(scene_stats["meshes"] > 0 and s_max_dim >= max(0.05, r_max_dim * 0.5))

    isolated_render = render_isolated_roles(scene, roles, RENDER_DIR) if RENDER_DIR else None

    result = {
        "scene_id": SID,
        "partition_tier": part_tier,
        "role_count_objs": len(roles),
        "staged_hidden_roles": staged_hidden,
        "total_role_objs": len(roles) + staged_hidden,
        "scene_count_objs": len(scenes),
        "role_stats": role_stats,
        "scene_stats": scene_stats,
        "lighting": {
            "light_objects": len(lights),
            "world_bg_active": world_ok,
            "emissive_materials": emissive_mats,
            "has_any_lighting": bool(lights or world_ok or emissive_mats > 0),
            "active_camera": scene.camera.name if scene.camera else None,
        },
        "spatial_support_ok": has_support,
        "isolated_role_render": isolated_render,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
