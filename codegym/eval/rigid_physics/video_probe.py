"""Video temporal stability, exposure, and V2V alignment checks."""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile

import numpy as np
from PIL import Image

from .ref_compare import compare_video_to_reference


def probe_video_meta(mp4_path: pathlib.Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        str(mp4_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    dur = float(st.get("duration") or d.get("format", {}).get("duration") or 0.0)
    rfr = st.get("r_frame_rate", "24/1")
    num, den = (rfr.split("/") + ["1"])[:2]
    fps = float(num) / max(float(den), 1.0)
    return {
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "fps": round(fps, 3),
        "duration_s": round(dur, 3),
        "nb_frames": int(st.get("nb_frames") or round(dur * fps)),
    }


def rgb_to_lab(arr_u8: np.ndarray):
    rgb = arr_u8.astype(np.float32) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f = lambda t: np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)
    fx, fy, fz = f(x), f(y), f(z)
    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return l_ch, a_ch, b_ch


def eval_video_file(
    scene_id: str,
    mp4_path: pathlib.Path,
    expected_dur_s: float | None = None,
    track: str = "v2v",
    ref_video_path: pathlib.Path | None = None,
) -> dict:
    meta = probe_video_meta(mp4_path)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(mp4_path), "-vf", "fps=12,scale=320:-2", f"{td}/f_%04d.png"],
            check=True,
        )
        imgs = sorted(pathlib.Path(td).glob("f_*.png"))
        l_maps, l_means, l_stds, a_means, b_means, mag_ratios = [], [], [], [], [], []
        for p in imgs:
            arr = np.array(Image.open(p).convert("RGB"))
            l_ch, a_ch, b_ch = rgb_to_lab(arr)
            l_maps.append(l_ch)
            l_means.append(float(np.mean(l_ch)))
            l_stds.append(float(np.std(l_ch)))
            a_means.append(float(np.mean(a_ch)))
            b_means.append(float(np.mean(b_ch)))
            r, g, bl = arr[..., 0], arr[..., 1], arr[..., 2]
            mag_ratios.append(float(np.mean((r > 200) & (bl > 200) & (g < 45))) * 100.0)

        osc = []
        for i in range(1, len(l_maps) - 1):
            mae_prev = float(np.mean(np.abs(l_maps[i] - l_maps[i - 1])))
            mae_next = float(np.mean(np.abs(l_maps[i + 1] - l_maps[i])))
            if mae_prev < 11.0 and mae_next < 11.0:
                osc.append(abs(l_means[i] - 0.5 * (l_means[i - 1] + l_means[i + 1])))

        flicker_p95 = float(np.percentile(osc, 95)) if osc else 0.0
        flicker_spikes = sum(1 for x in osc if x > 3.0)
        flicker_ok = flicker_p95 <= 2.2 and flicker_spikes <= 3

        med_l = float(np.median(l_means)) if l_means else 0.0
        med_std = float(np.median(l_stds)) if l_stds else 0.0
        med_a = float(np.median(a_means)) if a_means else 0.0
        med_b = float(np.median(b_means)) if b_means else 0.0
        max_mag = float(np.max(mag_ratios)) if mag_ratios else 0.0
        light_ok = 15.0 <= med_l <= 90.0 and med_std >= 8.0 and max_mag < 0.5

        items = [
            {
                "id": f"{scene_id}_v01",
                "dim": "D8",
                "name": "Cut-aware temporal stability (2nd-order CIELAB L* flicker)",
                "pass": 1 if flicker_ok else 0,
                "measured": f"p95={flicker_p95:.2f} L*, spikes={flicker_spikes}",
                "threshold": "p95 <= 2.2 L* and spikes <= 3",
                "judge": "deterministic_video",
            },
            {
                "id": f"{scene_id}_v02",
                "dim": "D12",
                "name": "Exposure, contrast, and zero missing-texture magenta artifacts",
                "pass": 1 if light_ok else 0,
                "measured": f"L*={med_l:.1f}, std={med_std:.1f}, a*={med_a:+.1f}, b*={med_b:+.1f}, magenta_pct={max_mag:.2f}%",
                "threshold": "L* in [15,90], std >= 8, magenta_pct < 0.5%",
                "judge": "deterministic_video",
            },
        ]

        if expected_dur_s is not None and expected_dur_s > 0:
            dur_diff = abs(meta["duration_s"] - expected_dur_s)
            dur_ok = dur_diff <= max(0.5, 0.08 * expected_dur_s)
            items.append({
                "id": f"{scene_id}_v03",
                "dim": "D5",
                "name": "Rendered video duration matches .blend timeline",
                "pass": 1 if dur_ok else 0,
                "measured": f"video_s={meta['duration_s']:.2f}s vs blend_s={expected_dur_s:.2f}s (diff={dur_diff:.2f}s)",
                "threshold": "diff <= max(0.5s, 8%)",
                "judge": "deterministic_video",
            })

    ref_metrics = compare_video_to_reference(mp4_path, ref_video_path=ref_video_path, track=track)
    if ref_metrics is not None:
        st_dyn_val = round(0.55 * ref_metrics["st_motion_raw"] + 0.45 * ref_metrics["st_motion_blur"], 4)
        fg_dyn_val = round(0.45 * st_dyn_val + 0.30 * ref_metrics["fg_edge_cov"] + 0.25 * ref_metrics["fg_struct_zncc"], 4)
        time_env_val = round(0.50 * ref_metrics["st_motion_blur"] + 0.30 * ref_metrics["motion_corr"] + 0.20 * ref_metrics["motion_mag_ratio"], 4)
        color_light_val = round(0.65 * ref_metrics["color_block_16x9"] + 0.35 * ref_metrics["tone_match"], 4)

        items.extend([
            {
                "id": f"{scene_id}_r01",
                "dim": "D2",
                "name": "Spatiotemporal frame-difference trajectory & foreground dynamic alignment",
                "pass": 1 if fg_dyn_val >= 0.85 else 0,
                "raw_score": fg_dyn_val,
                "measured": f"st_cos={st_dyn_val:.3f} (raw={ref_metrics['st_motion_raw']:.3f}, blur={ref_metrics['st_motion_blur']:.3f}), fg_edge={ref_metrics['fg_edge_cov']:.3f}, score={fg_dyn_val:.3f}",
                "threshold": "score >= 0.96 full, <= 0.20 zero",
                "judge": "deterministic_ref_video",
            },
            {
                "id": f"{scene_id}_r02",
                "dim": "D3",
                "name": "Temporal motion-envelope correlation & amplitude match",
                "pass": 1 if time_env_val >= 0.85 else 0,
                "raw_score": time_env_val,
                "measured": f"env_corr={ref_metrics['motion_corr']:.3f}, mag_ratio={ref_metrics['motion_mag_ratio']:.3f}, score={time_env_val:.3f}",
                "threshold": "score >= 0.96 full, <= 0.20 zero",
                "judge": "deterministic_ref_video",
            },
            {
                "id": f"{scene_id}_r03",
                "dim": "D3",
                "name": "Peak-action event timestamp phase alignment",
                "pass": 1 if ref_metrics["peak_t_err"] <= 0.08 else 0,
                "raw_score": ref_metrics["peak_t_err"],
                "measured": f"dt={ref_metrics['peak_t_err']:.3f} (cand_fg={ref_metrics['cand_fg_motion']:.2f} vs ref_fg={ref_metrics['ref_fg_motion']:.2f})",
                "threshold": "dt <= 0.03 full, >= 0.30 zero",
                "judge": "deterministic_ref_video",
            },
            {
                "id": f"{scene_id}_r04",
                "dim": "D8",
                "name": "Multi-frame bidirectional edge contour coverage (160x90)",
                "pass": 1 if ref_metrics["bidir_edge_cov"] >= 0.85 else 0,
                "raw_score": ref_metrics["bidir_edge_cov"],
                "measured": f"coverage={ref_metrics['bidir_edge_cov']:.3f}",
                "threshold": "coverage >= 0.95 full, <= 0.18 zero",
                "judge": "deterministic_ref_video",
            },
            {
                "id": f"{scene_id}_r05",
                "dim": "D8",
                "name": "Camera framing & global spatial composition consistency (ZNCC)",
                "pass": 1 if ref_metrics["struct_zncc"] >= 0.85 else 0,
                "raw_score": ref_metrics["struct_zncc"],
                "measured": f"ZNCC={ref_metrics['struct_zncc']:.3f}",
                "threshold": "ZNCC >= 0.96 full, <= 0.20 zero",
                "judge": "deterministic_ref_video",
            },
            {
                "id": f"{scene_id}_r06",
                "dim": "D12",
                "name": "16x9 color-block & CIELAB lighting/tone fidelity",
                "pass": 1 if color_light_val >= 0.85 else 0,
                "raw_score": color_light_val,
                "measured": f"color_16x9={ref_metrics['color_block_16x9']:.3f}, tone={ref_metrics['tone_match']:.3f}, score={color_light_val:.3f}",
                "threshold": "score >= 0.95 full, <= 0.18 zero",
                "judge": "deterministic_ref_video",
            },
        ])

    return {
        "video": mp4_path.name,
        "meta": meta,
        "ref_metrics": ref_metrics,
        "passed": sum(x["pass"] for x in items),
        "total": len(items),
        "items": items,
    }
