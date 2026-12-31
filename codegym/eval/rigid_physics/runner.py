"""Single-submission Prop Dynamics & Rigid-Body Physics evaluation runner (#41-#50)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import time
from typing import Optional

from ...paths import resolve_blender_bin
from .registry import SCENES, normalize_scene_id
from .scoring import score_items_3tier
from .asset3d_eval import evaluate_rigid_3d_assets
from .video_probe import eval_video_file


def evaluate_rigid_submission(
    scene_id: str | int,
    blend_path: pathlib.Path,
    video_path: Optional[pathlib.Path] = None,
    ref_video_path: Optional[pathlib.Path] = None,
    condition: str = "v2v-without_assets",
    blender_bin: Optional[str] = None,
    timeout_s: int = 360,
    with_3d: bool = True,
) -> dict:
    """Run headless Blender 3D physics probe + video probe and return Prop Dynamics score."""
    sid = normalize_scene_id(scene_id)
    cfg = SCENES[sid]
    blend_p = pathlib.Path(blend_path)
    if not blend_p.is_file():
        raise FileNotFoundError(f"Blend file not found: {blend_p}")
    if video_path is not None and not pathlib.Path(video_path).is_file():
        raise FileNotFoundError(f"Submission video not found: {video_path}")
    if ref_video_path is not None and not pathlib.Path(ref_video_path).is_file():
        raise FileNotFoundError(f"Reference video not found: {ref_video_path}")

    bbin = resolve_blender_bin(blender_bin)
    if not bbin:
        raise FileNotFoundError("Blender binary not found. Set BLENDER_BIN or install Blender 5.2.2.")

    t0 = time.time()
    probe_script = pathlib.Path(__file__).resolve().parent / "blend_probe.py"
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_json = pathlib.Path(tf.name)

    cmd = [
        bbin, "--background", "--factory-startup", str(blend_p),
        "--python", str(probe_script), "--",
        "--scene", sid,
        "--out", str(tmp_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    try:
        if proc.returncode != 0 or not tmp_json.exists() or tmp_json.stat().st_size == 0:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
            raise RuntimeError(f"Blender physics probe failed (rc={proc.returncode}): {err_tail}")
        blend_res = json.loads(tmp_json.read_text(encoding="utf-8"))
    finally:
        tmp_json.unlink(missing_ok=True)

    items = list(blend_res.get("items", []))
    video_res = None
    if video_path is not None and pathlib.Path(video_path).exists():
        exp_dur = cfg.get("spec_duration_s") or blend_res.get("duration_s")
        track = "v2v" if "v2v" in condition.lower() else ("s2v" if "s2v" in condition.lower() else "t2v")
        video_res = eval_video_file(sid, pathlib.Path(video_path), expected_dur_s=exp_dur, track=track, ref_video_path=ref_video_path)
        items.extend(video_res.get("items", []))

    scored = score_items_3tier(items, condition=condition)
    s4d = float(scored["score_100"])
    asset3d = None
    combined_100 = s4d
    if with_3d:
        ref_m = video_res.get("ref_metrics") if isinstance(video_res, dict) else None
        asset3d = evaluate_rigid_3d_assets(
            sid, blend_p, condition=condition, blender_bin=bbin, timeout_s=timeout_s, ref_metrics=ref_m
        )
        if asset3d.get("applicable") and asset3d.get("roles_100") is not None and asset3d.get("scene_100") is not None:
            combined_100 = round(0.40 * s4d + 0.30 * float(asset3d["roles_100"]) + 0.30 * float(asset3d["scene_100"]), 2)

    return {
        "scene": sid,
        "title": cfg["title"],
        "condition": condition,
        "score_100": combined_100,
        "s4d_score_100": s4d,
        "asset3d": asset3d,
        "scoring": scored,
        "blend_summary": {k: v for k, v in blend_res.items() if k != "items"},
        "video_summary": {k: v for k, v in video_res.items() if k != "items"} if video_res else None,
        "items": items,
        "elapsed_s": round(time.time() - t0, 2),
    }
