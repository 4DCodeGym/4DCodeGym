"""Video illumination, render stability, visual cut detection, and DINOv2 gate."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def analyze_video_shots(video_path: Path, shots: list[dict[str, Any]], fps: float) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    per_shot: dict[str, dict[str, float]] = {}
    visual_cuts_s: list[float] = []

    for s in shots:
        sid = str(s["id"])
        f0 = max(0, int(round(float(s["start_s"]) * vfps)))
        f1 = min(n_tot - 1, max(f0, int(round(float(s["end_s"]) * vfps))))
        idxs = np.linspace(f0, f1, min(24, max(2, f1 - f0 + 1)), dtype=int)
        grays = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
            grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
        if not grays:
            per_shot[sid] = {
                "luma_med": 0.0,
                "luma_std": 0.0,
                "clipped": 1.0,
                "flat": 1.0,
                "flicker": 1.0,
                "spike": 1.0,
                "active_ratio": 0.0,
            }
            continue
        arr = np.stack(grays, axis=0)
        means = arr.mean(axis=(1, 2))
        stds = arr.std(axis=(1, 2))
        clipped = float(np.mean((arr < 0.01) | (arr > 0.99)))
        flat = float(np.mean(stds < 0.006))
        if len(arr) >= 2:
            diffs = np.abs(np.diff(arr, axis=0))
            mean_diffs = np.abs(np.diff(means))
            flicker = float(np.median(mean_diffs))
            spike = float(np.max(mean_diffs) - flicker) if len(mean_diffs) else 0.0
            active_ratio = float(np.mean(np.max(diffs, axis=(1, 2)) > (2.0 / 255.0)))
        else:
            flicker, spike, active_ratio = 0.0, 0.0, 0.0

        per_shot[sid] = {
            "luma_med": round(float(np.median(arr)), 4),
            "luma_std": round(float(np.median(stds)), 4),
            "clipped": round(clipped, 4),
            "flat": round(flat, 4),
            "flicker": round(flicker, 5),
            "spike": round(spike, 5),
            "active_ratio": round(active_ratio, 4),
        }

    # Global visual cut detection at 4 fps
    step = max(1, int(round(vfps / 4.0)))
    prev_hist = None
    for idx in range(0, n_tot, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < 0.45:
                visual_cuts_s.append(round(idx / vfps, 3))
        prev_hist = hist

    cap.release()
    return {"fps": vfps, "frame_count": n_tot, "shots": per_shot, "visual_cuts_s": visual_cuts_s}


DEFAULT_DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"


def _load_dinov2(model_name: str, device: str):
    import torch

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Prefer canonical timm DINOv2 ViT-S/14 (518px) when model_name is not a HuggingFace repo ID
    if "/" not in model_name:
        try:
            import timm
            from timm.data import resolve_model_data_config, create_transform

            model = timm.create_model(model_name, pretrained=True, num_classes=0).to(dev).eval()
            cfg = resolve_model_data_config(model)
            tfm = create_transform(**cfg, is_training=False)
            return ("timm", tfm), model, dev
        except ImportError:
            model_name = "facebook/dinov2-small"

    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    return ("hf", proc), model, dev


def _embed_images(images_rgb: list[np.ndarray], proc, model, dev: str) -> np.ndarray:
    import torch
    from PIL import Image

    backend, handler = proc
    vecs = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(images_rgb), bs):
            batch = images_rgb[i : i + bs]
            if backend == "timm":
                xs = torch.stack([handler(Image.fromarray(img)) for img in batch]).to(dev)
                cls = model(xs)
            else:
                inp = handler(images=batch, return_tensors="pt").to(dev)
                out = model(**inp)
                cls = out.last_hidden_state[:, 0, :]
            cls = cls / cls.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            vecs.append(cls.cpu().numpy())
    return np.concatenate(vecs, axis=0)


def compute_dino_gate(
    video_path: Path,
    rubric: dict[str, Any],
    media_dir: Path | None,
    condition: str = "without_assets",
    model_name: str = DEFAULT_DINO_MODEL,
    device: str = "auto",
) -> float | None:
    gate = rubric.get("motion", {}).get("dino_gate", {})
    if gate.get("enabled"):
        policy = gate.get("policy")
    elif condition == "with_assets" and gate.get("with_assets_enabled"):
        policy = gate.get("with_assets_policy", "supplied_assets_nn")
    else:
        return None
    if media_dir is None or not media_dir.is_dir():
        raise FileNotFoundError("Public media directory required for DINOv2 visual gate")
    shots = rubric.get("shots", [])
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open candidate video: {video_path}")
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or rubric.get("fps", 24))
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read_rgb(frame_idx: int) -> np.ndarray | None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n_tot - 1, frame_idx)))
        ok, bgr = cap.read()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None

    proc, model, dev = _load_dinov2(model_name, device)

    if policy == "storyboard_midpoints":
        boards = sorted(media_dir.glob("storyboard_*.png"))
        if not boards:
            cap.release()
            raise FileNotFoundError(f"No storyboard_*.png found in {media_dir}")
        sims = []
        for idx, bp in enumerate(boards):
            bgr = cv2.imread(str(bp))
            if bgr is None:
                continue
            ref_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            shot = shots[idx] if idx < len(shots) else shots[-1]
            s_a, s_b = float(shot["start_s"]), float(shot["end_s"])
            t_mid = 0.5 * (s_a + s_b)
            # Strictly clamp ±0.5s search window inside the shot boundaries (no cross-shot leakage)
            t_lo = max(s_a, t_mid - 0.5)
            t_hi = min(s_b, t_mid + 0.5)
            f_lo = max(0, int(round(t_lo * vfps)))
            f_hi = min(n_tot - 1, max(f_lo, int(round(t_hi * vfps))))
            cand_frames = [f for f in (read_rgb(int(k)) for k in np.linspace(f_lo, f_hi, min(9, max(1, f_hi - f_lo + 1)), dtype=int)) if f is not None]
            if not cand_frames:
                continue
            embs = _embed_images([ref_rgb] + cand_frames, proc, model, dev)
            cos = embs[1:] @ embs[0]
            sims.append(float(np.clip(np.max(cos), 0.0, 1.0)))
        cap.release()
        return round(100.0 * float(np.mean(sims)), 4) if sims else 0.0

    if policy == "reference_2fps":
        ref_mp4 = media_dir / "reference.mp4"
        if not ref_mp4.is_file():
            cap.release()
            raise FileNotFoundError(f"Reference video not found: {ref_mp4}")
        rcap = cv2.VideoCapture(str(ref_mp4))
        rfps = float(rcap.get(cv2.CAP_PROP_FPS) or vfps)
        rn = int(rcap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = min(rn / max(rfps, 1e-6), n_tot / max(vfps, 1e-6))
        ts = np.arange(0.0, max(dur, 0.1), 0.5)
        ref_imgs, cand_imgs = [], []
        for t in ts:
            rcap.set(cv2.CAP_PROP_POS_FRAMES, min(rn - 1, int(round(t * rfps))))
            ok, rbgr = rcap.read()
            cimg = read_rgb(int(round(t * vfps)))
            if ok and cimg is not None:
                ref_imgs.append(cv2.cvtColor(rbgr, cv2.COLOR_BGR2RGB))
                cand_imgs.append(cimg)
        rcap.release()
        cap.release()
        if not ref_imgs:
            return 0.0
        er = _embed_images(ref_imgs, proc, model, dev)
        ec = _embed_images(cand_imgs, proc, model, dev)
        cos = np.clip(np.sum(er * ec, axis=1), 0.0, 1.0)
        return round(100.0 * float(np.mean(cos)), 4)

    if policy == "supplied_assets_nn":
        ref_imgs = []
        ref_mp4 = media_dir / "reference.mp4"
        if ref_mp4.is_file():
            rcap = cv2.VideoCapture(str(ref_mp4))
            rfps = float(rcap.get(cv2.CAP_PROP_FPS) or vfps)
            rn = int(rcap.get(cv2.CAP_PROP_FRAME_COUNT))
            rdur = rn / max(rfps, 1e-6)
            for t in np.arange(0.0, max(rdur, 0.1), 0.5):
                rcap.set(cv2.CAP_PROP_POS_FRAMES, min(rn - 1, int(round(t * rfps))))
                ok, rbgr = rcap.read()
                if ok:
                    ref_imgs.append(cv2.cvtColor(rbgr, cv2.COLOR_BGR2RGB))
            rcap.release()
        else:
            for rp in sorted(media_dir.glob("asset_ref_*.png")):
                bgr = cv2.imread(str(rp))
                if bgr is not None:
                    ref_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cdur = n_tot / max(vfps, 1e-6)
        cand_imgs = [f for f in (read_rgb(int(round(t * vfps))) for t in np.arange(0.0, max(cdur, 0.1), 0.5)) if f is not None]
        cap.release()
        if not ref_imgs:
            return None
        if not cand_imgs:
            return 0.0
        er = _embed_images(ref_imgs, proc, model, dev)
        ec = _embed_images(cand_imgs, proc, model, dev)
        sim_mat = np.clip(ec @ er.T, 0.0, 1.0)
        return round(100.0 * float(np.mean(np.max(sim_mat, axis=1))), 4)

    cap.release()
    return None
