"""Headless Blender 5.2.2 Deterministic 3D View Renderer for VLM Visual Review.

Renders standardized, reproducible views directly from a candidate `submission.blend`:
  1. `role`: Isolates each `ROLE_*` collection into a neutral-studio light setup and
     renders 6 fixed turntable angles (0, 60, 120, 180, 240, 300 deg) plus a front
     upper-body close-up at 512x512 PNG.
  2. `scene`: Hides all `ROLE_*` foreground collections and renders clean-plate views
     from the active scene camera at the exact fixed `scene_frames` from `rubric.json`.

Usage:
    blender --background --factory-startup submission.blend \
        --python codegym/probes/render_3d_views.py -- role /tmp/views_out 1
    blender --background --factory-startup submission.blend \
        --python codegym/probes/render_3d_views.py -- scene /tmp/views_out 57,169,282,394
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

TURNTABLE_ANGLES_DEG = (0, 60, 120, 180, 240, 300)


def _collection_objects(col) -> list:
    objs = list(col.objects)
    for child in col.children:
        objs.extend(_collection_objects(child))
    seen = set()
    uniq = []
    for o in objs:
        if o.as_pointer() not in seen:
            seen.add(o.as_pointer())
            uniq.append(o)
    return uniq


def _world_bbox(objs, deps) -> tuple[Vector, Vector] | None:
    pts = []
    for obj in objs:
        if obj.type != "MESH" or obj.hide_render:
            continue
        eo = obj.evaluated_get(deps)
        mw = eo.matrix_world
        for corner in eo.bound_box:
            pts.append(mw @ Vector(corner))
    if not pts:
        return None
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _look_at(cam_obj, target: Vector) -> None:
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _configure_neutral_world(scene) -> None:
    world = bpy.data.worlds.new("CodeGymNeutralStudio")
    world.use_nodes = True
    nt = world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (0.38, 0.39, 0.42, 1.0)
        bg.inputs[1].default_value = 0.85
    scene.world = world


def _add_studio_lights(scene, center: Vector, radius: float) -> list:
    specs = [
        ("CG_Key", (1.6, -1.8, 1.5), 140.0 * (radius ** 2), (1.0, 0.98, 0.95)),
        ("CG_Fill", (-1.8, -1.2, 0.9), 75.0 * (radius ** 2), (0.92, 0.95, 1.0)),
        ("CG_Rim", (0.2, 2.0, 1.6), 95.0 * (radius ** 2), (1.0, 1.0, 1.0)),
    ]
    created = []
    for name, offset, energy, col in specs:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = max(25.0, float(energy))
        ldata.size = max(0.5, radius * 1.4)
        ldata.color = col
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = center + Vector(offset) * radius
        _look_at(lobj, center)
        scene.collection.objects.link(lobj)
        created.append(lobj)
    return created


def render_role_turntables(out_dir: Path, frame: int, res: int = 512, samples: int = 24) -> dict:
    scene = bpy.context.scene
    scene.frame_set(frame)
    deps = bpy.context.evaluated_depsgraph_get()
    role_colls = sorted(
        [c for c in bpy.data.collections if c.name.startswith("ROLE_")],
        key=lambda c: c.name,
    )
    manifest: dict[str, list[str]] = {}
    if not role_colls:
        return manifest

    orig_hide = {o.as_pointer(): o.hide_render for o in scene.objects}
    orig_world = scene.world
    orig_cam = scene.camera

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    _configure_neutral_world(scene)
    cam_data = bpy.data.cameras.new("CodeGymTurntableCam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("CodeGymTurntableCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    for col in role_colls:
        slot = col.name
        c_objs = _collection_objects(col)
        c_ptrs = {o.as_pointer() for o in c_objs}
        for o in scene.objects:
            if o.as_pointer() == cam_obj.as_pointer():
                continue
            o.hide_render = (o.as_pointer() not in c_ptrs) or orig_hide.get(o.as_pointer(), False)

        deps.update()
        bb = _world_bbox(c_objs, deps)
        if bb is None:
            manifest[slot] = []
            continue
        bmin, bmax = bb
        center = 0.5 * (bmin + bmax)
        diag = max((bmax - bmin).length, 0.2)
        radius = 0.5 * diag
        dist = radius * 2.75

        lights = _add_studio_lights(scene, center, radius)
        rendered: list[str] = []
        slot_dir = out_dir / "role" / slot
        slot_dir.mkdir(parents=True, exist_ok=True)

        for deg in TURNTABLE_ANGLES_DEG:
            rad = math.radians(deg)
            cam_obj.location = Vector((
                center.x + dist * math.sin(rad),
                center.y - dist * math.cos(rad),
                center.z + radius * 0.28,
            ))
            _look_at(cam_obj, center)
            fp = slot_dir / f"view_{deg:03d}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            rendered.append(str(fp))

        # Front upper-body / face close-up
        head_target = Vector((center.x, center.y, bmin.z + 0.72 * (bmax.z - bmin.z)))
        cam_obj.location = Vector((center.x, center.y - radius * 1.45, head_target.z + radius * 0.08))
        _look_at(cam_obj, head_target)
        fp_cu = slot_dir / "closeup_front.png"
        scene.render.filepath = str(fp_cu)
        bpy.ops.render.render(write_still=True)
        rendered.append(str(fp_cu))

        for lobj in lights:
            bpy.data.objects.remove(lobj, do_unlink=True)
        manifest[slot] = rendered

    scene.camera = orig_cam
    scene.world = orig_world
    for o in scene.objects:
        if o.as_pointer() in orig_hide:
            o.hide_render = orig_hide[o.as_pointer()]
    return manifest


def render_scene_cleanplates(out_dir: Path, frames: list[int], width: int = 640, height: int = 360, samples: int = 24) -> list[str]:
    scene = bpy.context.scene
    if scene.camera is None:
        for sc in bpy.data.scenes:
            if sc.camera is not None:
                scene = sc
                break

    role_ptrs = set()
    role_rigs = set()
    for col in bpy.data.collections:
        if col.name.startswith("ROLE_"):
            for o in _collection_objects(col):
                role_ptrs.add(o.as_pointer())
                if o.type == "ARMATURE":
                    role_rigs.add(o)
    for o in scene.objects:
        if o.type == "MESH" and not any(c.name.startswith("PROP_") for c in o.users_collection):
            if o.find_armature() in role_rigs or o.parent in role_rigs:
                role_ptrs.add(o.as_pointer())

    orig_hide = {o.as_pointer(): o.hide_render for o in scene.objects}
    for o in scene.objects:
        if o.as_pointer() in role_ptrs:
            o.hide_render = True

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    if scene.camera is None:
        fallback_cam = next((o for o in scene.objects if o.type == "CAMERA"), None)
        if fallback_cam is not None:
            scene.camera = fallback_cam

    marker_cams = {int(mk.frame): mk.camera for mk in scene.timeline_markers if mk.camera is not None}
    sorted_mk = sorted(marker_cams.keys())

    sdir = out_dir / "scene"
    sdir.mkdir(parents=True, exist_ok=True)
    rendered: list[str] = []
    for fno in frames:
        scene.frame_set(int(fno))
        active_cam = scene.camera
        for mf in sorted_mk:
            if mf <= int(fno):
                active_cam = marker_cams[mf]
            else:
                break
        if active_cam is None:
            continue
        scene.camera = active_cam
        fp = sdir / f"cleanplate_f{int(fno):04d}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        rendered.append(str(fp))

    for o in scene.objects:
        if o.as_pointer() in orig_hide:
            o.hide_render = orig_hide[o.as_pointer()]
    return rendered


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    mode = argv[0].strip().lower()
    out_dir = Path(argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = argv[2] if len(argv) > 2 else "1"

    if mode == "role":
        res = render_role_turntables(out_dir, frame=int(spec))
    elif mode == "scene":
        frames = [int(x) for x in spec.split(",") if x.strip()]
        res = render_scene_cleanplates(out_dir, frames=frames)
    else:
        raise ValueError(f"Unknown render mode: {mode}")

    (out_dir / f"{mode}_views_manifest.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
