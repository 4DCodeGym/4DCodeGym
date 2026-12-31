"""40-point two-stage VLM visual evaluation rubric and client."""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

CHARACTER_VISUAL_RUBRIC: Dict[str, Any] = {
    "track": "3d_character_visual",
    "max_points": 40.0,
    "views": "6-view isolated neutral-studio turntable renders + face/feature close-ups",
    "groups": [
        {
            "name": "Surface & Material Fidelity",
            "points": 20.0,
            "axes": [
                ("Primary Material Response", 4.8),
                ("Micro-Detail Scale & Hierarchy", 4.8),
                ("Surface Variation & Growth Logic", 4.0),
                ("Edge Trim & Coating Finish", 3.2),
                ("Adjacent Material Contrast", 3.2),
            ],
        },
        {
            "name": "Character Identity & Art Direction",
            "points": 20.0,
            "axes": [
                ("Silhouette & Character Identity", 4.0),
                ("Face & Key Feature Craft", 4.0),
                ("Functional Gear / Anatomy", 4.0),
                ("Color Hierarchy & Focal Balance", 4.0),
                ("Cross-Region Artistic Cohesion", 4.0),
            ],
        },
    ],
}

SCENE_VISUAL_RUBRIC: Dict[str, Any] = {
    "track": "3d_scene_visual",
    "max_points": 40.0,
    "views": "Foreground-stripped clean-plate renders aligned to shot keyframes",
    "groups": [
        {
            "name": "Visual Realism & Lighting",
            "points": 20.0,
            "axes": [
                ("Lighting & Sculptural Shading", 4.8),
                ("Material Credibility", 4.8),
                ("Shadow Grounding & Contact", 4.0),
                ("Surface Detail & Wear", 3.2),
                ("Atmospheric Depth & Layering", 3.2),
            ],
        },
        {
            "name": "Artistic Direction & Storytelling",
            "points": 20.0,
            "axes": [
                ("Environmental Identity", 4.0),
                ("Color Palette & Contrast", 4.0),
                ("Mood & Atmosphere", 4.0),
                ("Environmental Storytelling", 4.0),
                ("Cross-Shot Visual Unity", 4.0),
            ],
        },
    ],
}


def _normalize_axis_name(raw_axis: str, axis_weights: Dict[str, float]) -> str:
    if raw_axis in axis_weights:
        return raw_axis
    low = raw_axis.strip().lower()
    for k in axis_weights:
        if k.lower() == low:
            return k
    raise KeyError(f"Unknown rubric axis: {raw_axis}")


def score_two_stage_verdicts(
    verdicts: Sequence[Dict[str, Any]],
    rubric: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministically aggregate 0 / 0.5 / 1 per-item verdicts into a 40-point score."""
    axis_weights: Dict[str, float] = {}
    for grp in rubric["groups"]:
        for name, pts in grp["axes"]:
            axis_weights[name] = float(pts)

    by_axis: Dict[str, List[float]] = {k: [] for k in axis_weights}
    for item in verdicts:
        ax = _normalize_axis_name(str(item["axis"]), axis_weights)
        tier = float(item["tier"])
        if tier not in (0.0, 0.5, 1.0):
            raise ValueError(f"Tier must be one of {{0.0, 0.5, 1.0}}, got {tier}")
        by_axis[ax].append(tier)

    breakdown = {}
    total = 0.0
    for ax, max_pts in axis_weights.items():
        vals = by_axis[ax]
        rate = sum(vals) / len(vals) if vals else 0.0
        pts = max_pts * rate
        breakdown[ax] = dict(rate=round(rate, 4), points=round(pts, 4), max=max_pts, n_items=len(vals))
        total += pts
    return dict(total=round(total, 4), max=float(rubric["max_points"]), breakdown=breakdown)


def _encode_image_data_url(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def call_vlm_judge(
    system_prompt: str,
    user_payload: Dict[str, Any],
    image_paths: Sequence[Path],
    modality: str,
    reference_image_paths: Sequence[Path] = (),
    model: Optional[str] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Call an OpenAI-compatible VLM endpoint with modality-aware input validation."""
    mode = modality.lower().strip()
    if mode in ("t2v", "s2v") and len(reference_image_paths) > 0:
        raise ValueError(f"Reference frames are only supported for V2V visual review, not {mode.upper()}")

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY must be set to invoke VLM visual judging.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model_name = model or os.environ.get("CODEGYM_VLM_MODEL", "gpt-4o")

    content: List[Dict[str, Any]] = [{"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)}]
    for p in image_paths:
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(Path(p))}})
    if mode == "v2v":
        for p in reference_image_paths:
            content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(Path(p))}})

    body = {
        "model": model_name,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return json.loads(data["choices"][0]["message"]["content"])



def call_two_stage_vlm_judge(
    rubric: Dict[str, Any],
    scene_criteria: Sequence[Any],
    image_paths: Sequence[Path],
    modality: str,
    reference_image_paths: Sequence[Path] = (),
    stage1_model: Optional[str] = None,
    stage2_model: Optional[str] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Run the canonical two-stage blind VLM visual evaluation protocol.

    Official benchmark configuration:
      - Stage 1 (Blind visual evidence extraction): GPT-6.3 Astra
      - Stage 2 (Checklist verdict grading):        GPT-6.2 Sol
    Override via `CODEGYM_VLM_STAGE1_MODEL` / `CODEGYM_VLM_STAGE2_MODEL` (or `CODEGYM_VLM_MODEL`).
    """
    m1 = stage1_model or os.environ.get("CODEGYM_VLM_STAGE1_MODEL") or os.environ.get("CODEGYM_VLM_MODEL", "gpt-4o")
    m2 = stage2_model or os.environ.get("CODEGYM_VLM_STAGE2_MODEL") or os.environ.get("CODEGYM_VLM_MODEL", "gpt-4o")

    sys_s1 = (
        "You are Stage 1 (Blind Visual Observer) of a 3D CG evaluation pipeline. "
        "Describe only directly observable material, lighting, silhouette, proportion, and craft evidence "
        "across the provided images for each rubric axis. Do NOT assign scores or guess model identities. "
        'Return JSON: {"observations": [{"axis": str, "evidence": str}]}.'
    )
    obs = call_vlm_judge(
        sys_s1,
        {"rubric": rubric, "scene_criteria": list(scene_criteria)},
        image_paths,
        modality=modality,
        reference_image_paths=reference_image_paths,
        model=m1,
        timeout_s=timeout_s,
    )

    sys_s2 = (
        "You are Stage 2 (Blind Verdict Judge) of a 3D CG evaluation pipeline. "
        "Using the Stage 1 visual observations, rubric axes, scene criteria, and rendered views, "
        "grade every rubric axis strictly with tier in {0.0, 0.5, 1.0}. "
        'Return JSON: {"verdicts": [{"axis": str, "tier": float, "reason": str}]}.'
    )
    verdicts_resp = call_vlm_judge(
        sys_s2,
        {"rubric": rubric, "scene_criteria": list(scene_criteria), "stage1_observations": obs.get("observations", [])},
        image_paths,
        modality=modality,
        reference_image_paths=reference_image_paths,
        model=m2,
        timeout_s=timeout_s,
    )
    cleaned = []
    for item in verdicts_resp.get("verdicts", []):
        raw_t = float(item.get("tier", 0.0))
        snapped = 0.0 if raw_t < 0.25 else (0.5 if raw_t < 0.75 else 1.0)
        cleaned.append({"axis": str(item.get("axis", "")), "tier": snapped, "reason": str(item.get("reason", ""))})
    scored = score_two_stage_verdicts(cleaned, rubric)
    scored["stage1_model"] = m1
    scored["stage2_model"] = m2
    return scored
