"""Prop Dynamics continuous scoring engine."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

CORE_PENALTY_SUFFIXES = ("_u01", "_u02", "_u03", "_u06", "_u08", "_u09", "_u10", "_u11")
SANITY_PENALTY_SUFFIXES = (
    "_u01", "_u02", "_u03", "_u04", "_u05", "_u06", "_u07",
    "_u08", "_u09", "_u10", "_u11",
    "_v01", "_v02", "_v03",
)
REF_SUFFIXES = ("_r01", "_r02", "_r03", "_r04", "_r05", "_r06")

PENALTY_CAPS: Dict[str, float] = {
    "_u08": 12.0,
    "_u09": 10.0,
    "_u10": 10.0,
    "_u11": 8.0,
    "_u01": 8.0,
    "_u04": 15.0,
    "_u06": 15.0,
    "_u02": 6.0,
    "_u03": 10.0,
    "_u05": 6.0,
    "_u07": 6.0,
    "_v01": 6.0,
    "_v02": 6.0,
    "_v03": 6.0,
}
TOTAL_PENALTY_CAP = 25.0


def _extract_first_float(text: str, pattern: str) -> Optional[float]:
    m = re.search(pattern, text or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _linear_up(val: float, zero_at: float, full_at: float) -> float:
    if val >= full_at:
        return 1.0
    if val <= zero_at:
        return 0.0
    return round((val - zero_at) / (full_at - zero_at), 4)


def _linear_down(val: float, full_max: float, zero_at: float) -> float:
    if val <= full_max:
        return 1.0
    if val >= zero_at:
        return 0.0
    return round((zero_at - val) / (zero_at - full_max), 4)


def _strict_up(val: float, zero_at: float, full_at: float, gamma: float = 1.8) -> float:
    if val >= full_at:
        return 1.0
    if val <= zero_at:
        return 0.0
    u = (val - zero_at) / (full_at - zero_at)
    return round(u ** gamma, 4)


def _strict_down(val: float, full_max: float, zero_at: float, gamma: float = 1.6) -> float:
    if val <= full_max:
        return 1.0
    if val >= zero_at:
        return 0.0
    u = (zero_at - val) / (zero_at - full_max)
    return round(u ** gamma, 4)


def _linear_band(val: float, lo_zero: float, lo_full: float, hi_full: float, hi_zero: float) -> float:
    if lo_full <= val <= hi_full:
        return 1.0
    if val < lo_full:
        return 0.0 if val <= lo_zero else round((val - lo_zero) / (lo_full - lo_zero), 4)
    return 0.0 if val >= hi_zero else round((hi_zero - val) / (hi_zero - hi_full), 4)


def compute_item_achievement(item: dict) -> Tuple[float, dict]:
    iid = item.get("id", "")
    measured = str(item.get("measured", ""))
    passed = int(item.get("pass", 0))
    suffix = "_" + iid.split("_")[-1] if "_" in iid else iid

    basis = {
        "zero": "Below physical/objective tolerance floor",
        "partial": "Linear/power interpolation within transition band",
        "full": f"Meets full threshold ({item.get('threshold', 'pass')})",
    }

    if suffix == "_r01":
        v = item.get("raw_score")
        if v is None:
            v = _extract_first_float(measured, r"score=([0-9.]+)") or 0.0
        return _strict_up(float(v), 0.20, 0.96, gamma=2.0), basis
    if suffix == "_r02":
        v = item.get("raw_score")
        if v is None:
            v = _extract_first_float(measured, r"score=([0-9.]+)") or 0.0
        return _strict_up(float(v), 0.20, 0.96, gamma=2.0), basis
    if suffix == "_r03":
        v = item.get("raw_score")
        if v is None:
            v = _extract_first_float(measured, r"dt=([0-9.]+)")
            v = 1.0 if v is None else v
        return _strict_down(float(v), 0.03, 0.30, gamma=1.6), basis
    if suffix == "_r04":
        v = item.get("raw_score")
        if v is None:
            v = _extract_first_float(measured, r"coverage=([0-9.]+)") or 0.0
        return _strict_up(float(v), 0.18, 0.95, gamma=2.0), basis
    if suffix == "_r05":
        v = item.get("raw_score")
        if v is None:
            v = _extract_first_float(measured, r"ZNCC=([0-9.]+)") or 0.0
        return _strict_up(float(v), 0.20, 0.96, gamma=2.0), basis
    if suffix == "_r06":
        v = item.get("raw_score")
        if v is None:
            v = _extract_first_float(measured, r"score=([0-9.]+)") or 0.0
        return _strict_up(float(v), 0.18, 0.95, gamma=2.0), basis

    if suffix == "_u08":
        if passed:
            return 1.0, basis
        sev = item.get("raw_score")
        if sev is None:
            p = _extract_first_float(measured, r"persist_clip_pairs=([0-9.]+)") or 0.0
            m = _extract_first_float(measured, r"peak_clip_pairs=([0-9.]+)") or 0.0
            sev = p + 0.5 * m
        return _linear_down(float(sev), 2.5, 16.0), basis

    if suffix == "_u09":
        if passed:
            return 1.0, basis
        zsp = _extract_first_float(measured, r"zero_spin_pct=([0-9.]+)%") or 0.0
        neg = _extract_first_float(measured, r"reverse_pct=([0-9.]+)%") or 0.0
        cos = _extract_first_float(measured, r"cos=([+-]?[0-9.]+)")
        if zsp >= 85.0:
            return 0.15, basis
        if cos is not None and cos <= -0.20:
            return 0.0, basis
        if cos is not None and cos < 0.40:
            return _linear_up(cos, -0.20, 0.40), basis
        if neg > 28.0:
            return _linear_down(neg, 28.0, 75.0), basis
        return _linear_down(zsp, 50.0, 95.0), basis

    if suffix == "_u10":
        if passed:
            return 1.0, basis
        sev = item.get("raw_score")
        if sev is not None:
            return _linear_down(float(sev), 0.5, 6.0), basis
        return 0.3, basis

    if suffix == "_u11":
        if passed:
            return 1.0, basis
        prem = item.get("raw_score")
        if prem is not None:
            return _linear_down(float(prem), 0.0, 4.0), basis
        return 0.0, basis

    if suffix == "_u01":
        if passed:
            return 1.0, basis
        v = _extract_first_float(measured, r"P90=([0-9.]+)%") or _extract_first_float(measured, r"drift_pct=([0-9.]+)%")
        return (_linear_down(v, 5.0, 25.0) if v is not None else 0.0), basis

    if suffix == "_u02":
        if passed:
            return 1.0, basis
        v = _extract_first_float(measured, r"drift_mm=([0-9.]+)mm")
        return (_linear_down(v, 2.0, 20.0) if v is not None else 0.0), basis

    if suffix in ("_u03", "_u06"):
        return (1.0 if passed else 0.0), basis

    if suffix == "_u04":
        if passed:
            return 1.0, basis
        path_m = _extract_first_float(measured, r"path_m=([0-9.]+)m")
        return (_linear_up(path_m, 0.005, 0.05) if path_m is not None else 0.0), basis

    if suffix == "_u05":
        if passed:
            return 1.0, basis
        v = _extract_first_float(measured, r"speed_ratio=([0-9.]+)x")
        return (_linear_down(v, 6.5, 12.0) if v is not None else 0.0), basis

    if suffix == "_u07":
        if passed:
            return 1.0, basis
        hits = int("CYCLES" in measured.upper()) + int("missing_imgs=0" in measured) + int("active_cam=" in measured and "active_cam=None" not in measured)
        return round(hits / 3.0, 4), basis

    if suffix == "_v01":
        if passed:
            return 1.0, basis
        v = _extract_first_float(measured, r"p95=([0-9.]+)")
        return (_linear_down(v, 2.2, 5.0) if v is not None else 0.0), basis

    if suffix == "_v02":
        if passed:
            return 1.0, basis
        mag = _extract_first_float(measured, r"magenta_pct=([0-9.]+)%")
        if mag is not None and mag >= 0.5:
            return _linear_down(mag, 0.5, 2.0), basis
        l_val = _extract_first_float(measured, r"L\*=([0-9.]+)")
        return (_linear_band(l_val, 5.0, 15.0, 90.0, 98.0) if l_val is not None else 0.3), basis

    if suffix == "_v03":
        if passed:
            return 1.0, basis
        vd = _extract_first_float(measured, r"video_s=([0-9.]+)s")
        bd = _extract_first_float(measured, r"blend_s=([0-9.]+)s")
        if vd is not None and bd and bd > 0:
            return _linear_down(abs(vd - bd) / bd, 0.08, 0.25), basis
        return 0.0, basis

    if passed:
        return 1.0, basis

    rest_e = _extract_first_float(measured, r"e=([0-9.]+)")
    if rest_e is not None:
        return _linear_up(rest_e, 0.04, 0.22), basis

    roll = _extract_first_float(measured, r"roll_ratio=([0-9.]+)")
    if roll is not None:
        return _linear_band(roll, 0.25, 0.55, 1.45, 2.20), basis

    az_std = _extract_first_float(measured, r"scatter_az_std=([0-9.]+)deg")
    if az_std is not None:
        return _linear_up(az_std, 2.0, 10.0), basis

    ind_sh = _extract_first_float(measured, r"indep_shards=([0-9]+)")
    if ind_sh is not None:
        return _linear_up(ind_sh, 0.0, 6.0), basis

    m_turn = _extract_first_float(measured, r"mean_turn_deg=([0-9.]+)deg")
    if m_turn is not None:
        return _linear_down(m_turn, 35.0, 72.0), basis

    az = _extract_first_float(measured, r"a_z=([-0-9.]+)")
    r2 = _extract_first_float(measured, r"R2=([0-9.]+)")
    if az is not None and r2 is not None:
        return round(0.5 * _linear_up(r2, 0.45, 0.88) + 0.5 * _linear_band(az, -20.0, -13.5, -6.0, -1.5), 4), basis
    if az is not None:
        return _linear_band(az, -18.0, -12.0, -7.0, -2.0), basis
    if r2 is not None:
        return _linear_up(r2, 0.45, 0.85), basis

    if "reverse_topple=" in measured:
        cons = item.get("raw_score") or 0.0
        back = _extract_first_float(measured, r"reverse_topple=([0-9]+)") or 0.0
        if back >= 1:
            return round(max(0.0, float(cons) * 0.5 - 0.1 * back), 4), basis
        return _linear_up(float(cons), 0.50, 0.92), basis

    if "start_dist_m=" in measured:
        dist = _extract_first_float(measured, r"start_dist_m=([0-9.]+)m") or 0.0
        om = _extract_first_float(measured, r"peak_omega=([0-9.]+)rad/s") or 0.0
        return round(_linear_up(dist, 0.40, 0.58) * _linear_up(om, 0.3, 1.0), 4), basis

    cnt = _extract_first_float(measured, r"active_count=([0-9]+)")
    if cnt is not None:
        return _linear_up(cnt, 0.0, 5.0), basis

    return 0.0, basis


def score_items_3tier(items: List[dict], condition: str = "v2v-without_assets") -> dict:
    """Aggregate deterministic physics & V2V reference items into a [0, 100] Prop Dynamics score."""
    if not items:
        return {
            "score_100": 0.0,
            "base_points": 0.0,
            "physics_penalty": 0.0,
            "penalty_breakdown": {},
            "max_penalty": TOTAL_PENALTY_CAP,
            "tier_counts": {"full": 0, "partial": 0, "zero": 0},
            "pillars": {"physics": 0.0, "fg_timing": 0.0, "visual": 0.0},
            "scoring_engine": "prop_dynamics",
        }

    has_ref = any(any(it.get("id", "").endswith(s) for s in REF_SUFFIXES) for it in items)
    is_with_assets = "with_assets" in (condition or "") and "without_assets" not in (condition or "")

    pos_phys: List[dict] = []
    pos_ref: Dict[str, dict] = {}
    pos_univ: List[dict] = []
    penalties: List[dict] = []

    for it in items:
        iid = it.get("id", "")
        suf = "_" + iid.split("_")[-1] if "_" in iid else iid
        if suf in REF_SUFFIXES:
            pos_ref[suf] = it
        elif suf in SANITY_PENALTY_SUFFIXES:
            if has_ref or suf in CORE_PENALTY_SUFFIXES:
                penalties.append(it)
            else:
                pos_univ.append(it)
        else:
            pos_phys.append(it)

    def _split_budget(group: List[dict], total: float) -> None:
        if not group:
            return
        raw = [round(total / len(group), 6) for _ in group]
        diff = round(total - sum(raw), 6)
        raw[-1] = round(raw[-1] + diff, 6)
        for it, mp in zip(group, raw):
            it["role"] = "score"
            it["max_points"] = mp

    if has_ref:
        if is_with_assets:
            phys_b = 35.0
            ref_weights = {"_r01": 28.0, "_r02": 15.0, "_r03": 9.0, "_r04": 5.0, "_r05": 4.0, "_r06": 4.0}
        else:
            phys_b = 30.0
            ref_weights = {"_r01": 18.0, "_r02": 12.0, "_r03": 8.0, "_r04": 14.0, "_r05": 9.0, "_r06": 9.0}

        present_ref_w = sum(ref_weights[s] for s in pos_ref)
        target_ref_total = round(100.0 - (phys_b if pos_phys else 0.0), 6)
        if pos_phys:
            _split_budget(pos_phys, phys_b)
        if pos_ref and present_ref_w > 0:
            sufs = list(pos_ref.keys())
            allocs = [round(target_ref_total * ref_weights[s] / present_ref_w, 6) for s in sufs]
            allocs[-1] = round(allocs[-1] + (target_ref_total - sum(allocs)), 6)
            for s, mp in zip(sufs, allocs):
                pos_ref[s]["role"] = "score"
                pos_ref[s]["max_points"] = mp
        scored_items = pos_phys + list(pos_ref.values())
    else:
        if pos_phys and pos_univ:
            _split_budget(pos_phys, 60.0)
            _split_budget(pos_univ, 40.0)
        elif pos_phys:
            _split_budget(pos_phys, 100.0)
        else:
            _split_budget(pos_univ, 100.0)
        scored_items = pos_phys + pos_univ

    base_earned = 0.0
    tier_counts = {"full": 0, "partial": 0, "zero": 0}
    pillars = {"physics": 0.0, "fg_timing": 0.0, "visual": 0.0}

    for it in scored_items:
        ach, basis = compute_item_achievement(it)
        earned = round(it["max_points"] * ach, 6)
        tier = "full" if ach >= 0.9999 else ("zero" if ach <= 0.0001 else "partial")
        it["achievement"] = ach
        it["tier"] = tier
        it["earned_points"] = earned
        it["scoring_basis"] = basis
        base_earned += earned
        tier_counts[tier] += 1

        iid = it.get("id", "")
        suf = "_" + iid.split("_")[-1] if "_" in iid else iid
        if suf in ("_r01", "_r02", "_r03"):
            pillars["fg_timing"] += earned
        elif suf in ("_r04", "_r05", "_r06"):
            pillars["visual"] += earned
        else:
            pillars["physics"] += earned

    total_ded = 0.0
    penalty_breakdown: Dict[str, float] = {}
    for it in penalties:
        ach, basis = compute_item_achievement(it)
        unachieved = round(1.0 - ach, 4)
        iid = it.get("id", "")
        suf = "_" + iid.split("_")[-1] if "_" in iid else iid
        cap = PENALTY_CAPS.get(suf, 8.0)
        it["role"] = "penalty"
        it["max_points"] = 0.0
        it["max_deduction"] = cap
        it["achievement"] = ach
        it["scoring_basis"] = basis
        if suf == "_u06" and ach < 1.0:
            ded = cap
            it["tier"] = "anticheat_violation"
        elif suf == "_u04" and ach <= 0.0001:
            ded = cap
            it["tier"] = "static_mesh_penalty"
        elif unachieved <= 0.0001:
            ded = 0.0
            it["tier"] = "clean"
        else:
            ded = round(cap * unachieved, 2)
            it["tier"] = "severe_violation" if unachieved >= 0.999 else "physics_anomaly"
        it["deduction_points"] = ded
        if ded > 0:
            total_ded += ded
            penalty_breakdown[suf.lstrip("_")] = ded

    phys_penalty = round(min(TOTAL_PENALTY_CAP, total_ded), 2)
    base_points = round(base_earned, 2)
    final_100 = round(max(0.0, base_points - phys_penalty), 2)

    return {
        "score_100": final_100,
        "base_points": base_points,
        "physics_penalty": phys_penalty,
        "penalty_breakdown": penalty_breakdown,
        "max_penalty": TOTAL_PENALTY_CAP,
        "tier_counts": tier_counts,
        "pillars": {k: round(v, 2) for k, v in pillars.items()},
        "scoring_engine": "prop_dynamics",
    }
