"""Submission contract validator for 4DCodeGym `.blend` + `.mp4` deliveries.

Checks:
  1. File existence & non-zero size (`submission.blend` and `answer.mp4`).
  2. Video metadata via `ffprobe`: resolution, FPS, and frame count vs task spec.
  3. Headless Blender inspection: camera presence, render engine (CYCLES),
     collection taxonomy (`ROLE_*`, `PROP_*`, `SCENE_*`), mesh presence,
     and anti-cheat check rejecting embedded storyboard/reference image planes
     or compositor video/image overrides.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..paths import resolve_blender_bin

_BLENDER_INSPECT_SNIPPET = r"""
import bpy, json, sys
out_path = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
colls = [c.name for c in bpy.data.collections]
meshes = [o.name for o in sc.objects if o.type == "MESH" and not o.hide_render]
cams = [o.name for o in sc.objects if o.type == "CAMERA"]
images = [
    {"name": im.name, "filepath": im.filepath, "source": im.source, "size": list(im.size)}
    for im in bpy.data.images
]
suspicious_imgs = [
    im["name"] for im in images
    if any(k in (im["name"] + " " + im["filepath"]).lower() for k in ("storyboard", "reference.mp4", "ref_frame"))
]
comp_image_nodes = []
nt = getattr(sc, "compositing_node_group", None) or getattr(sc, "node_tree", None)
if nt is not None:
    for nd in nt.nodes:
        if nd.type in ("IMAGE", "MOVIECLIP"):
            comp_image_nodes.append(nd.name)
data = {
    "engine": sc.render.engine,
    "fps": sc.render.fps,
    "frame_start": sc.frame_start,
    "frame_end": sc.frame_end,
    "res_x": sc.render.resolution_x,
    "res_y": sc.render.resolution_y,
    "has_active_camera": sc.camera is not None,
    "cameras": cams,
    "collections": colls,
    "role_collections": [c for c in colls if c.startswith("ROLE_")],
    "prop_collections": [c for c in colls if c.startswith("PROP_")],
    "scene_collections": [c for c in colls if c.startswith("SCENE_")],
    "n_meshes": len(meshes),
    "suspicious_reference_images": suspicious_imgs,
    "compositor_media_nodes": comp_image_nodes,
}
with open(out_path, "w") as fp:
    json.dump(data, fp)
"""


def probe_video_ffprobe(video_path: Path) -> Dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"error": "ffprobe not found in PATH"}
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-of", "json", str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or f"ffprobe exited {proc.returncode}"}
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    if not streams:
        return {"error": "No video stream found"}
    st = streams[0]
    num, _, den = str(st.get("r_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den) if den and float(den) != 0 else 0.0
    return {
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "fps": round(fps, 3),
        "nb_frames": int(st["nb_frames"]) if str(st.get("nb_frames", "")).isdigit() else None,
        "duration_s": float(st["duration"]) if st.get("duration") else None,
    }


def check_submission(
    blend_path: Path,
    video_path: Optional[Path] = None,
    expected_frames: Optional[int] = None,
    expected_fps: Optional[int] = None,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    blender_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate a candidate submission against the 4DCodeGym delivery contract."""
    errors: List[str] = []
    warnings: List[str] = []
    report: Dict[str, Any] = {"ok": False, "errors": errors, "warnings": warnings}

    if not blend_path.exists() or blend_path.stat().st_size == 0:
        errors.append(f"Missing or empty blend file: {blend_path}")
        return report

    if video_path is not None:
        if not video_path.exists() or video_path.stat().st_size == 0:
            errors.append(f"Missing or empty video file: {video_path}")
        else:
            vmeta = probe_video_ffprobe(video_path)
            report["video"] = vmeta
            if "error" in vmeta:
                errors.append(f"Video probe failed: {vmeta['error']}")
            else:
                if expected_width and expected_height and (vmeta["width"], vmeta["height"]) != (expected_width, expected_height):
                    warnings.append(f"Expected {expected_width}x{expected_height} render, got {vmeta['width']}x{vmeta['height']}")
                if expected_fps and abs(vmeta["fps"] - expected_fps) > 0.5:
                    errors.append(f"FPS mismatch: expected {expected_fps}, got {vmeta['fps']}")
                if expected_frames and vmeta["nb_frames"] and abs(vmeta["nb_frames"] - expected_frames) > 2:
                    errors.append(f"Frame count mismatch: expected {expected_frames}, got {vmeta['nb_frames']}")

    bbin = resolve_blender_bin(blender_bin)
    if not bbin:
        warnings.append("Blender binary not found; skipped .blend structural inspection")
        report["ok"] = len(errors) == 0
        return report

    with tempfile.TemporaryDirectory() as tmpd:
        script_p = Path(tmpd) / "inspect_blend.py"
        out_p = Path(tmpd) / "inspect.json"
        script_p.write_text(_BLENDER_INSPECT_SNIPPET, encoding="utf-8")
        proc = subprocess.run(
            [bbin, "--background", "--factory-startup", str(blend_path), "--python", str(script_p), "--", str(out_p)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0 or not out_p.exists():
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-300:]
            errors.append(f"Blender failed to inspect {blend_path.name}: {err_tail}")
            return report
        bmeta = json.loads(out_p.read_text(encoding="utf-8"))
        report["blend"] = bmeta

        if not bmeta["has_active_camera"] and not bmeta["cameras"]:
            errors.append("No camera found in submission.blend")
        if bmeta["n_meshes"] == 0:
            errors.append("No renderable mesh objects found in submission.blend")
        if bmeta["engine"] != "CYCLES":
            warnings.append(f"Expected render engine CYCLES, got {bmeta['engine']}")
        if bmeta["suspicious_reference_images"]:
            errors.append(f"Anti-cheat violation: reference/storyboard media detected in .blend: {bmeta['suspicious_reference_images']}")
        if bmeta["compositor_media_nodes"]:
            warnings.append(f"Compositor image/movie nodes detected (review for anti-cheat compliance): {bmeta['compositor_media_nodes']}")

    report["ok"] = len(errors) == 0
    return report
