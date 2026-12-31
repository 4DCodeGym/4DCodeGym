"""Continuous physics violation scoring for 4D Motion."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

LIMITS: dict[str, float] = {
    "sink": 0.01,
    "scene": 0.02,
    "self": 0.015,
    "pen": 0.02,
}


def intensity(sensor: str, depth: float, height: float) -> float:
    if sensor not in LIMITS:
        return 1.0
    if not (math.isfinite(depth) and height > 0.0 and math.isfinite(height)):
        return 0.0
    return min(4.0, max(0.0, (depth - LIMITS[sensor]) / max(0.025 * height, LIMITS[sensor])))


def peak_units(x: float, power: float = 0.5) -> float:
    return x if x <= 1.0 else x**power


def _is_float_exempt(segment: str, role: str, t_s: float, exemptions: list[dict[str, Any]]) -> bool:
    for ex in exemptions:
        seg_ok = ex.get("segment") in ("*", segment)
        role_ok = ex.get("role") in ("*", role)
        if not (seg_ok and role_ok):
            continue
        t0, t1 = ex.get("start_s"), ex.get("end_s")
        if t0 is None or t1 is None:
            return True
        if float(t0) - 1e-4 <= t_s <= float(t1) + 1e-4:
            return True
    return False


def _segment_at(t_s: float, shots: list[dict[str, Any]]) -> str:
    for s in shots:
        if float(s["start_s"]) - 1e-4 <= t_s <= float(s["end_s"]) + 1e-4:
            return str(s["id"])
    return str(shots[-1]["id"]) if shots else "s1"


def evaluate_physics(
    probe: dict[str, Any],
    rubric: dict[str, Any],
    share: float = 0.25,
    power: float = 0.5,
    joint_slack: float = 0.10,
) -> dict[str, Any]:
    frames = probe.get("frames", [])
    n_frames = max(1, len(frames))
    shots = rubric.get("shots", [])
    roles_cfg = rubric.get("roles", {})
    phys_cfg = rubric.get("motion", {}).get("physics", {})
    share = float(phys_cfg.get("share", share))
    power = float(phys_cfg.get("power", power))
    exemptions = phys_cfg.get("support_exemptions", [])

    role_heights: dict[str, float] = {}
    for r, meta in roles_cfg.items():
        nom = float(meta.get("nominal_height_m", 1.65))
        obs = sorted(
            float(fr["phys"][r]["height"])
            for fr in frames
            if r in fr.get("phys", {}) and float(fr["phys"][r].get("height", 0.0)) > 0.05
        )
        med = obs[len(obs) // 2] if obs else nom
        role_heights[r] = sorted([0.5 * nom, med, 1.5 * nom])[1] if obs else nom

    groups: dict[str, dict[int, tuple[float, str]]] = defaultdict(dict)

    def take(group: str, f: int, val: float, source: str) -> None:
        if val > 0.0 and (val, source) > groups[group].get(f, (0.0, "")):
            groups[group][f] = (min(4.0, val), source)

    for fr in frames:
        f_idx = int(fr["f"])
        t_s = float(fr["t"])
        seg = _segment_at(t_s, shots)
        p_map = fr.get("phys", {})
        for r, pd in p_map.items():
            h = role_heights.get(r, max(float(pd.get("height", 1.0)), 0.2))
            sink_d = float(pd.get("sink", 0.0))
            if sink_d > LIMITS["sink"]:
                take(f"ground/{r}", f_idx, intensity("sink", sink_d, h), f"physics/{seg}/{r}/sink")
            scene_d = float(pd.get("scene", 0.0))
            if scene_d > LIMITS["scene"]:
                take("environment", f_idx, intensity("scene", scene_d, h), f"physics/{seg}/{r}/scene")
            float_gap = float(pd.get("float", 0.0))
            if float_gap > max(0.08 * h, 0.06) and not _is_float_exempt(seg, r, t_s, exemptions):
                take(f"ground/{r}", f_idx, 1.0, f"physics/{seg}/{r}/float")
            if bool(pd.get("skate", False)):
                take(f"skate/{r}", f_idx, 1.0, f"physics/{seg}/{r}/skate")
            jd = float(pd.get("joint_drift", 0.0))
            if jd > joint_slack:
                take(f"joint/{r}", f_idx, min(1.0, (jd - joint_slack) / 0.2), f"physics/{seg}/{r}/joint")

        for pair_key, d_pen in fr.get("pen", {}).items():
            ra, rb = pair_key.split("__", 1)
            h_min = min(role_heights.get(ra, 1.0), role_heights.get(rb, 1.0))
            val = intensity("pen", float(d_pen), h_min)
            if val > 0.0:
                take(f"pen/{ra}+{rb}", f_idx, val, f"physics/{seg}/{pair_key}/pen")

    detail: dict[str, dict[str, Any]] = {}
    weights: dict[str, float] = {}
    for grp, cells in groups.items():
        if not cells:
            continue
        peak = max(v for v, _ in cells.values())
        mean = sum(v for v, _ in cells.values()) / n_frames
        peak_f = min(f for f, (v, _) in cells.items() if v == peak)
        detail[grp] = {
            "peak": round(peak, 4),
            "mean": round(mean, 5),
            "frame": peak_f,
            "source": cells[peak_f][1],
            "active_frames": len(cells),
        }
        weights[grp] = round(10.0 * (share * peak_units(peak, power) + mean), 6)

    gross = round(math.fsum(weights.values()), 6)
    return {"gross": gross, "weights": weights, "detail": detail}
