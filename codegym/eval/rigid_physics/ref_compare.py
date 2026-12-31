"""Live video-to-reference signature comparison for Prop Dynamics V2V tasks."""
from __future__ import annotations

import pathlib
import subprocess
from typing import Any, Dict, Optional

import cv2
import numpy as np


def _probe_duration(video_path: pathlib.Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ]
    try:
        return max(0.2, float(subprocess.check_output(cmd, text=True, timeout=20).strip()))
    except Exception:
        return 10.0


def _extract_uniform_rgb(video_path: pathlib.Path, n: int = 25, w: int = 160, h: int = 90) -> np.ndarray:
    dur = _probe_duration(video_path)
    fps = max(1.0, (n + 2) / dur)
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", f"fps={fps:.4f},scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd, timeout=60)
    arr = np.frombuffer(raw, dtype=np.uint8)
    nf = len(arr) // (w * h * 3)
    if nf == 0:
        raise RuntimeError(f"Failed to decode frames from {video_path}")
    frames = arr[: nf * w * h * 3].reshape(nf, h, w, 3)
    if nf == n:
        return frames.copy()
    idx = np.linspace(0, nf - 1, n).round().astype(int)
    return frames[idx].copy()


def _edge_map_and_orient(rgb_u8: np.ndarray, mag_thr: float = 28.0):
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mask = mag > mag_thr
    inv = 1.0 / (mag + 1e-6)
    return mask, gx * inv, gy * inv, g


def _bidir_contour_coverage(
    ref_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    dist_px: float = 1.5,
    cos_thr: float = 0.7071,
) -> float:
    rm, rux, ruy, _ = _edge_map_and_orient(ref_rgb)
    cm, cux, cuy, _ = _edge_map_and_orient(cand_rgb)
    if roi_mask is not None:
        rb = roi_mask > 0
        rm = rm & rb
        cm = cm & rb

    nr, nc = int(rm.sum()), int(cm.sum())
    if nr == 0 and nc == 0:
        return 1.0
    if nr == 0 or nc == 0:
        return 0.0

    def _one_way(src_m, sux, suy, dst_m, dux, duy) -> float:
        inv_dst = (~dst_m).astype(np.uint8)
        dist, labels = cv2.distanceTransformWithLabels(inv_dst, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        dst_ys, dst_xs = np.where(dst_m)
        sy, sx = np.where(src_m)
        near = dist[sy, sx] <= dist_px
        if not np.any(near):
            return 0.0
        lbls = np.clip(labels[sy[near], sx[near]] - 1, 0, len(dst_ys) - 1)
        dot = np.abs(sux[sy[near], sx[near]] * dux[dst_ys[lbls], dst_xs[lbls]] + suy[sy[near], sx[near]] * duy[dst_ys[lbls], dst_xs[lbls]])
        return int(np.sum(dot >= cos_thr)) / float(len(sy))

    return 0.5 * (_one_way(rm, rux, ruy, cm, cux, cuy) + _one_way(cm, cux, cuy, rm, rux, ruy))


def _zncc(a: np.ndarray, b: np.ndarray, roi_mask: Optional[np.ndarray] = None) -> float:
    va = (a[roi_mask > 0] if roi_mask is not None else a.reshape(-1)).astype(np.float32)
    vb = (b[roi_mask > 0] if roi_mask is not None else b.reshape(-1)).astype(np.float32)
    if va.size < 8:
        return 0.0
    va -= va.mean()
    vb -= vb.mean()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-6:
        return 1.0 if float(np.linalg.norm(va - vb)) < 1e-3 else 0.0
    return float(max(0.0, min(1.0, np.dot(va, vb) / denom)))


def _color_block_match(ref_rgb: np.ndarray, cand_rgb: np.ndarray, tol: float = 16.0, roi_mask: Optional[np.ndarray] = None) -> float:
    rb = cv2.resize(ref_rgb, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32)
    cb = cv2.resize(cand_rgb, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32)
    ok = np.max(np.abs(rb - cb), axis=-1) <= tol
    if roi_mask is not None:
        rm = cv2.resize(roi_mask.astype(np.float32), (16, 9), interpolation=cv2.INTER_AREA) > 0.25
        if rm.sum() > 0:
            return float(ok[rm].mean())
    return float(ok.mean())


def extract_video_signature(video_path: pathlib.Path) -> Dict[str, Any]:
    """Extract reference video spatiotemporal, edge, and CIELAB descriptors on the fly."""
    frames25 = _extract_uniform_rgb(video_path, n=25, w=160, h=90)
    idx12 = np.linspace(0, 24, 12).round().astype(int)
    rgb12 = frames25[idx12]
    gray25 = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames25]).astype(np.float32)
    diff24 = np.abs(np.diff(gray25, axis=0))

    max_diff = np.max(diff24, axis=0)
    fg_raw = (max_diff > 10.0).astype(np.uint8)
    fg_mask = cv2.dilate(fg_raw, np.ones((7, 7), np.uint8), iterations=1)
    if fg_mask.mean() < 0.02:
        fg_mask = np.ones_like(fg_mask)

    fg_bool = fg_mask > 0
    fg_mot24 = np.array([float(diff24[i][fg_bool].mean()) for i in range(24)], dtype=np.float32)
    peak_t = (int(np.argmax(fg_mot24)) + 0.5) / 24.0

    l_means, l_stds, l_spans, a_means, b_means, edge_dens, lap_vars = [], [], [], [], [], [], []
    for f in rgb12:
        lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch = lab[..., 0] * (100.0 / 255.0)
        a_ch = lab[..., 1] - 128.0
        b_ch = lab[..., 2] - 128.0
        l_means.append(float(l_ch.mean()))
        l_stds.append(float(l_ch.std()))
        l_spans.append(float(np.percentile(l_ch, 95) - np.percentile(l_ch, 5)))
        a_means.append(float(a_ch.mean()))
        b_means.append(float(b_ch.mean()))
        em, _, _, g = _edge_map_and_orient(f)
        edge_dens.append(float(em.mean()))
        lap_vars.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))

    return {
        "rgb12": rgb12,
        "fg_mask": fg_mask,
        "fg_mot24": fg_mot24,
        "diff24": diff24,
        "peak_t": peak_t,
        "L_mean": float(np.median(l_means)),
        "L_std": float(np.median(l_stds)),
        "L_span": float(np.median(l_spans)),
        "a_mean": float(np.median(a_means)),
        "b_mean": float(np.median(b_means)),
        "edge_density": float(np.median(edge_dens)),
        "laplacian_var": float(np.median(lap_vars)),
    }


def compare_video_to_reference(
    video_path: pathlib.Path,
    ref_video_path: Optional[pathlib.Path] = None,
    track: str = "v2v",
) -> Optional[Dict[str, float]]:
    """Compare candidate video against a caller-supplied V2V reference video."""
    if track != "v2v" or not video_path or not pathlib.Path(video_path).is_file():
        return None
    if ref_video_path is None or not pathlib.Path(ref_video_path).is_file():
        return None

    ref = extract_video_signature(pathlib.Path(ref_video_path))
    cand_frames25 = _extract_uniform_rgb(pathlib.Path(video_path), n=25, w=160, h=90)
    idx12 = np.linspace(0, 24, 12).round().astype(int)
    cand_rgb12 = cand_frames25[idx12]
    fg_mask = ref["fg_mask"]
    fg_bool = fg_mask > 0

    g_edges, fg_edges, g_znccs, fg_znccs, cblocks, fg_cblocks = [], [], [], [], [], []
    l_means, l_stds, l_spans, a_means, b_means, edge_dens, lap_vars = [], [], [], [], [], [], []

    for r_rgb, c_rgb in zip(ref["rgb12"], cand_rgb12):
        g_edges.append(_bidir_contour_coverage(r_rgb, c_rgb))
        fg_edges.append(_bidir_contour_coverage(r_rgb, c_rgb, roi_mask=fg_mask))
        rg = cv2.cvtColor(r_rgb, cv2.COLOR_RGB2GRAY)
        cg = cv2.cvtColor(c_rgb, cv2.COLOR_RGB2GRAY)
        g_znccs.append(_zncc(rg, cg))
        fg_znccs.append(_zncc(rg, cg, roi_mask=fg_mask))
        cblocks.append(_color_block_match(r_rgb, c_rgb))
        fg_cblocks.append(_color_block_match(r_rgb, c_rgb, roi_mask=fg_mask))

        lab = cv2.cvtColor(c_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch = lab[..., 0] * (100.0 / 255.0)
        l_means.append(float(l_ch.mean()))
        l_stds.append(float(l_ch.std()))
        l_spans.append(float(np.percentile(l_ch, 95) - np.percentile(l_ch, 5)))
        a_means.append(float((lab[..., 1] - 128.0).mean()))
        b_means.append(float((lab[..., 2] - 128.0).mean()))
        em, _, _, g = _edge_map_and_orient(c_rgb)
        edge_dens.append(float(em.mean()))
        lap_vars.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))

    cand_gray25 = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in cand_frames25]).astype(np.float32)
    cand_diff24 = np.abs(np.diff(cand_gray25, axis=0))
    cand_fg_mot24 = np.array([float(cand_diff24[i][fg_bool].mean()) for i in range(24)], dtype=np.float32)
    ref_fg_mot24 = ref["fg_mot24"]

    if np.std(ref_fg_mot24) > 1e-5 and np.std(cand_fg_mot24) > 1e-5:
        motion_corr = max(0.0, float(np.corrcoef(ref_fg_mot24, cand_fg_mot24)[0, 1]))
    else:
        motion_corr = 0.0

    ref_m = float(np.mean(ref_fg_mot24))
    cand_m = float(np.mean(cand_fg_mot24))
    motion_mag_ratio = min(cand_m / max(ref_m, 1e-4), ref_m / max(cand_m, 1e-4)) if cand_m > 0.02 else 0.0

    r_c = ref_fg_mot24 - float(np.mean(ref_fg_mot24))
    c_c = cand_fg_mot24 - float(np.mean(cand_fg_mot24))
    if cand_m > 0.02 and np.std(r_c) > 1e-5 and np.std(c_c) > 1e-5:
        best_lag, best_x = 0, -1e9
        for lag in range(-8, 9):
            a = r_c[: 24 - lag] if lag >= 0 else r_c[-lag:]
            b = c_c[lag:] if lag >= 0 else c_c[: 24 + lag]
            if len(a) >= 12:
                dn_x = float(np.linalg.norm(a) * np.linalg.norm(b))
                val = float(np.dot(a, b) / dn_x) if dn_x > 1e-6 else -1.0
                if val > best_x:
                    best_x, best_lag = val, lag
        t_grid = (np.arange(24, dtype=np.float32) + 0.5) / 24.0
        com_r = float(np.sum(t_grid * np.maximum(0.0, ref_fg_mot24)) / max(1e-5, float(np.sum(np.maximum(0.0, ref_fg_mot24)))))
        com_c = float(np.sum(t_grid * np.maximum(0.0, cand_fg_mot24)) / max(1e-5, float(np.sum(np.maximum(0.0, cand_fg_mot24)))))
        peak_t_err = min(1.0, 0.55 * (abs(best_lag) / 24.0) + 0.45 * abs(com_c - com_r))
    elif cand_m <= 0.02:
        peak_t_err = 1.0
    else:
        cand_peak_t = (int(np.argmax(cand_fg_mot24)) + 0.5) / 24.0
        peak_t_err = abs(cand_peak_t - float(ref["peak_t"]))

    r_flat = np.maximum(0.0, ref["diff24"] - 3.0).reshape(-1)
    c_flat = np.maximum(0.0, cand_diff24 - 3.0).reshape(-1)
    dn = float(np.linalg.norm(r_flat) * np.linalg.norm(c_flat))
    st_motion_raw = float(np.dot(r_flat, c_flat) / dn) if dn > 1e-6 else (1.0 if float(np.linalg.norm(r_flat)) < 1e-3 else 0.0)
    f_sims = []
    for i in range(24):
        a = cv2.GaussianBlur(np.maximum(0.0, ref["diff24"][i] - 3.0), (5, 5), 1.2).reshape(-1)
        b = cv2.GaussianBlur(np.maximum(0.0, cand_diff24[i] - 3.0), (5, 5), 1.2).reshape(-1)
        na = float(np.linalg.norm(a))
        if na > 1.0:
            nb = float(np.linalg.norm(b))
            f_sims.append(float(np.dot(a, b) / (na * nb)) if nb > 1e-6 else 0.0)
    st_motion_blur = float(np.mean(f_sims)) if f_sims else st_motion_raw

    med_l, med_std, med_span = float(np.median(l_means)), float(np.median(l_stds)), float(np.median(l_spans))
    med_a, med_b = float(np.median(a_means)), float(np.median(b_means))
    tone_match = float(
        0.35 * max(0.0, 1.0 - abs(med_l - ref["L_mean"]) / 28.0)
        + 0.25 * max(0.0, 1.0 - abs(med_std - ref["L_std"]) / 16.0)
        + 0.20 * max(0.0, 1.0 - abs(med_span - ref["L_span"]) / 32.0)
        + 0.20 * max(0.0, 1.0 - float(np.hypot(med_a - ref["a_mean"], med_b - ref["b_mean"])) / 24.0)
    )

    return {
        "bidir_edge_cov": round(float(np.mean(g_edges)), 4),
        "fg_edge_cov": round(float(np.mean(fg_edges)), 4),
        "struct_zncc": round(float(np.mean(g_znccs)), 4),
        "fg_struct_zncc": round(float(np.mean(fg_znccs)), 4),
        "color_block_16x9": round(float(np.mean(cblocks)), 4),
        "fg_color_block": round(float(np.mean(fg_cblocks)), 4),
        "motion_corr": round(float(motion_corr), 4),
        "motion_mag_ratio": round(float(motion_mag_ratio), 4),
        "st_motion_raw": round(float(st_motion_raw), 4),
        "st_motion_blur": round(float(st_motion_blur), 4),
        "peak_t_err": round(float(peak_t_err), 4),
        "cand_fg_motion": round(float(cand_m), 4),
        "ref_fg_motion": round(float(ref_m), 4),
        "tone_match": round(float(tone_match), 4),
    }
