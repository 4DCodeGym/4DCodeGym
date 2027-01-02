"""Prop Dynamics (#41-#50) 3D Entity/Mechanism & Scene Engineering Evaluator.

Matches the official 4DCodeGym Prop Dynamics without_assets protocol:
  - with_assets:    100% * s4d (deterministic physics + video alignment)
  - without_assets: 0.40 * s4d + 0.30 * roles_100 + 0.30 * scene_100
where roles_100 and scene_100 evaluate the submitted .blend's rigid-body entity
modeling (60-pt engineering normalized to 100, or combined with 40-pt VLM visual
when enabled) and scene environment modeling (60-pt engineering minus duplicate-face
deduction).
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import tempfile
from typing import Any, Dict, Optional

from .registry import SCENES, normalize_scene_id
from ...paths import resolve_blender_bin

RIGID_ENTITY_SPECS: Dict[str, Dict[str, Any]] = {
    "s41": {"min_parts": 1, "multi_body": False, "desc": "Standard basketball (diameter ~0.24m)"},
    "s42": {"min_parts": 8, "multi_body": True, "desc": "8 equal-diameter reflective steel spheres"},
    "s43": {"min_parts": 11, "multi_body": True, "desc": "1 bowling ball + 10 standard bowling pins"},
    "s44": {"min_parts": 2, "multi_body": True, "desc": "1 bottle + fractured window glass shards"},
    "s45": {"min_parts": 20, "multi_body": True, "desc": "1 metal impact sphere + stacked wooden plank tower"},
    "s46": {"min_parts": 7, "multi_body": True, "desc": "Row of standing dominoes / lipsticks"},
    "s47": {"min_parts": 2, "multi_body": False, "desc": "Colored marbles + multi-tier central rotor shaft"},
    "s48": {"min_parts": 2, "multi_body": True, "desc": "Left and right equal-diameter pendulum steel spheres"},
    "s49": {"min_parts": 2, "multi_body": False, "desc": "Launched boulder + wooden counterweight trebuchet"},
    "s50": {"min_parts": 32, "multi_body": True, "desc": "30 dominoes + metal sphere + glass ball + lever arm"},
    "s51": {"min_parts": 6, "multi_body": True, "desc": "Brass pendulum + anchor pallet + toothed escape wheel + release latch + steel striker sphere + bronze bell"},
    "s52": {"min_parts": 7, "multi_body": True, "desc": "Steel driver sphere + counterweight bucket + hinged drawbridge leaf + brass relay sphere + 3 target pins"},
}


def _lin_up(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if val >= hi else 0.0
    return round(max(0.0, min(1.0, (val - lo) / (hi - lo))), 4)


def _lin_down(val: float, good: float, bad: float) -> float:
    if bad <= good:
        return 1.0 if val <= good else 0.0
    return round(max(0.0, min(1.0, (bad - val) / (bad - good))), 4)


def _strict_up(val: float, lo: float, hi: float, gamma: float = 1.8) -> float:
    if hi <= lo:
        return 1.0 if val >= hi else 0.0
    t = max(0.0, min(1.0, (val - lo) / (hi - lo)))
    return round(t ** gamma, 4)


def _log_richness(val: float, ref_val: float, ref_cap: float = 50000.0, floor_val: float = 1.0) -> float:
    eff_ref = max(floor_val, min(float(ref_val), ref_cap))
    v = max(0.0, float(val))
    if v >= eff_ref:
        return 1.0
    return round(max(0.0, min(1.0, math.log1p(v) / max(math.log1p(eff_ref), 1e-6))), 4)


def score_entity_engineering_60(
    sid: str,
    raw: Dict[str, Any],
    ref_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute deterministic 60-point Blender Entity/Mechanism engineering score."""
    rs = raw["role_stats"]
    spec = RIGID_ENTITY_SPECS.get(sid, {"min_parts": 1, "multi_body": False, "desc": "Primary rigid entity"})
    total_parts = int(raw.get("total_role_objs", rs["meshes"]))
    has_v2v = ref_metrics is not None

    if rs["meshes"] == 0 or rs["all_placeholder"] or not rs["finite_ok"]:
        reason = (
            "Missing role/mechanism meshes"
            if rs["meshes"] == 0
            else ("Default 6-face cube placeholder only" if rs["all_placeholder"] else "Non-finite bounding box")
        )
        return {
            "schema": "entity_mechanism_eng60_v2",
            "eng_60": 0.0,
            "eng_pct": 0.0,
            "disqualified": True,
            "reason": reason,
            "items": [],
        }

    items = []

    # 1. Scale & proportion sanity (10 pts)
    ind_dim = float(rs.get("individual_median_dim") or 0.0)
    dom_cl = rs.get("dominant_cluster", {})
    r_scale = (
        1.0
        if (0.005 <= ind_dim <= 25.0 or float(dom_cl.get("mean_dim", 0.0)) >= 0.005)
        else _lin_up(ind_dim, 0.0005, 0.005)
    )
    ph_ratio = rs["placeholder_count"] / max(1, rs["meshes"])
    if ph_ratio >= 0.25:
        r_scale = round(r_scale * _lin_down(ph_ratio, 0.25, 0.85), 4)
    items.append({"id": "e_scale", "max_points": 10.0, "achievement": r_scale, "earned_points": round(10.0 * r_scale, 2)})

    # 2. Key parts count, mesh richness & foreground contour coverage (12 pts)
    min_parts = int(spec["min_parts"])
    r_cnt = 1.0 if total_parts >= min_parts else _lin_up(total_parts, 0, min_parts)
    r_poly = _log_richness(rs["raw_polys"], 2000.0, ref_cap=80000.0, floor_val=24.0) ** 1.5
    if has_v2v and "fg_edge_cov" in ref_metrics:
        r_fg_edge = _strict_up(float(ref_metrics["fg_edge_cov"]), 0.18, 0.95, gamma=1.9)
        r_parts = round(r_cnt * (0.35 * r_poly + 0.65 * r_fg_edge), 4)
    else:
        r_parts = round(0.45 * r_cnt + 0.55 * r_poly, 4)
    items.append({"id": "e_parts", "max_points": 12.0, "achievement": r_parts, "earned_points": round(12.0 * r_parts, 2)})

    # 3. Assembly & foreground spatial alignment (8 pts)
    r_sup = 1.0 if (rs["finite_ok"] and raw.get("spatial_support_ok", True)) else 0.4
    if has_v2v and "fg_struct_zncc" in ref_metrics:
        r_fg_st = _strict_up(float(ref_metrics["fg_struct_zncc"]), 0.18, 0.95, gamma=1.9)
        r_asm = round(r_sup * r_fg_st, 4)
    else:
        r_asm = r_sup
    items.append({"id": "e_assembly", "max_points": 8.0, "achievement": r_asm, "earned_points": round(8.0 * r_asm, 2)})

    # 4. Hard-surface, normals & bevel detail (10 pts)
    r_deg = _lin_down(rs["degen_pct"], 2.5, 15.0)
    r_dup = _lin_down(rs["dup_pct"], 2.0, 20.0)
    hs_ok = (rs.get("max_single_polys", rs["raw_polys"]) >= 64) or (rs.get("hard_surface_ratio", 0.0) >= 0.4)
    r_hs = 1.0 if hs_ok else _lin_up(rs.get("hard_surface_ratio", 0.0), 0.0, 0.4)
    r_surf = round(0.35 * r_deg + 0.25 * r_dup + 0.40 * r_hs, 4)
    if has_v2v and "detail_ratio" in ref_metrics:
        r_det = _strict_up(float(ref_metrics["detail_ratio"]), 0.25, 0.95, gamma=1.8)
        r_surf = round(r_surf * r_det, 4)
    items.append({"id": "e_hard_surface", "max_points": 10.0, "achievement": r_surf, "earned_points": round(10.0 * r_surf, 2)})

    # 5. Moving clearance & seam craft (7 pts)
    ov_pairs = int(rs.get("severe_overlap_pairs", 0))
    r_clr = 1.0 if ov_pairs == 0 else _lin_down(ov_pairs, 0, max(3, total_parts // 2))
    items.append({"id": "e_clearance", "max_points": 7.0, "achievement": r_clr, "earned_points": round(7.0 * r_clr, 2)})

    # 6. UV & textures (6 pts)
    r_uv = _lin_up(rs["uv_or_proc_ratio"], 0.2, 0.8)
    r_miss = _lin_down(rs["missing_imgs"], 0, 3)
    r_tex = round(r_uv * r_miss, 4)
    if has_v2v and "fg_color_block" in ref_metrics:
        r_cb = _strict_up(float(ref_metrics["fg_color_block"]), 0.12, 0.94, gamma=1.8)
        r_tex = round(r_tex * r_cb, 4)
    items.append({"id": "e_uv_tex", "max_points": 6.0, "achievement": r_tex, "earned_points": round(6.0 * r_tex, 2)})

    # 7. Material parameters & shading response (7 pts)
    r_sh = 1.0 if (rs["materials"] >= 1 and rs["shader_ratio"] >= 0.5) else _lin_up(rs["shader_ratio"], 0.0, 0.5)
    r_mat = round(r_sh * (0.40 + 0.60 * _log_richness(rs["materials"], 3.0, ref_cap=12.0, floor_val=1.0)), 4)
    if has_v2v and "tone_match" in ref_metrics:
        r_tone = _strict_up(float(ref_metrics["tone_match"]), 0.25, 0.95, gamma=1.8)
        r_mat = round(r_mat * r_tone, 4)
    items.append({"id": "e_material", "max_points": 7.0, "achievement": r_mat, "earned_points": round(7.0 * r_mat, 2)})

    eng_60 = round(sum(x["earned_points"] for x in items), 2)
    eng_pct = round(100.0 * eng_60 / 60.0, 2)
    return {
        "schema": "entity_mechanism_eng60_v2",
        "eng_60": eng_60,
        "eng_pct": eng_pct,
        "disqualified": False,
        "items": items,
    }


def score_scene_engineering_60(
    raw: Dict[str, Any],
    ref_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute deterministic 60-point Blender Scene & Props engineering score (minus dup deduction)."""
    ss = raw["scene_stats"]
    lt = raw.get("lighting") or raw.get("lighting_camera") or {"has_any_lighting": False, "active_camera": None}
    has_v2v = ref_metrics is not None

    if ss["meshes"] == 0 or ss["all_placeholder"] or not ss["finite_ok"]:
        return {
            "schema": "scene_v51_eng60_v2",
            "eng_60": 0.0,
            "eng_pct": 0.0,
            "dup_pct": 0.0,
            "dup_deduction": 0.0,
            "disqualified": True,
            "items": [],
        }

    items = []

    # 1. Spatial layout & contour alignment (12 pts)
    s1_base = 1.0 if (ss["finite_ok"] and raw.get("spatial_support_ok", True)) else 0.5
    if has_v2v and "bidir_edge_cov" in ref_metrics:
        s1_cov = _strict_up(float(ref_metrics["bidir_edge_cov"]), 0.18, 0.95, gamma=1.9)
        s1 = round(s1_base * s1_cov, 4)
    else:
        s1 = s1_base
    items.append({"id": "s_layout", "max_points": 12.0, "achievement": s1, "earned_points": round(12.0 * s1, 2)})

    # 2. Static fixtures & prop geometry (18 pts)
    r_sm = _log_richness(ss["meshes"], 4.0, ref_cap=30.0, floor_val=1.0)
    r_sp = _log_richness(ss["raw_polys"], 2000.0, ref_cap=80000.0, floor_val=24.0) ** 1.3
    if has_v2v and "struct_zncc" in ref_metrics:
        r_zncc = _strict_up(float(ref_metrics["struct_zncc"]), 0.18, 0.96, gamma=1.9)
        s2 = round(0.18 * r_sm + 0.22 * r_sp + 0.60 * r_zncc, 4)
    else:
        s2 = round(0.45 * r_sm + 0.55 * r_sp, 4)
    items.append({"id": "s_prop_geo", "max_points": 18.0, "achievement": s2, "earned_points": round(18.0 * s2, 2)})

    # 3. Topology & high-frequency detail (10.8 pts)
    s3_clean = _lin_down(ss["degen_pct"], 2.5, 15.0)
    if has_v2v and "detail_ratio" in ref_metrics:
        s3 = round(s3_clean * _strict_up(float(ref_metrics["detail_ratio"]), 0.25, 0.95, gamma=1.8), 4)
    else:
        s3 = s3_clean
    items.append({"id": "s_topology", "max_points": 10.8, "achievement": s3, "earned_points": round(10.8 * s3, 2)})

    # 4. UV, textures & 16x9 color-block fidelity (9.6 pts)
    s4_uv = _lin_up(ss["uv_or_proc_ratio"], 0.2, 0.8)
    s4_miss = _lin_down(ss["missing_imgs"], 0, 3)
    if has_v2v and "color_block_16x9" in ref_metrics:
        s4 = round(s4_miss * s4_uv * _strict_up(float(ref_metrics["color_block_16x9"]), 0.12, 0.94, gamma=1.8), 4)
    else:
        s4 = round(s4_uv * s4_miss, 4)
    items.append({"id": "s_uv_tex", "max_points": 9.6, "achievement": s4, "earned_points": round(9.6 * s4, 2)})

    # 5. Material layering, lighting & tonal response (9.6 pts)
    r_mat_rich = _log_richness(ss["materials"], 3.0, ref_cap=20.0, floor_val=1.0)
    s5_sh = 1.0 if (ss["materials"] >= 1 and ss["shader_ratio"] >= 0.5) else _lin_up(ss["shader_ratio"], 0.0, 0.5)
    s5_lit = (0.7 if lt["has_any_lighting"] else 0.0) + (0.3 if lt["active_camera"] else 0.0)
    s5_eng = round(0.55 * (s5_sh * (0.35 + 0.65 * r_mat_rich)) + 0.45 * s5_lit, 4)
    if has_v2v and "tone_match" in ref_metrics:
        s5 = round(s5_eng * _strict_up(float(ref_metrics["tone_match"]), 0.25, 0.95, gamma=1.8), 4)
    else:
        s5 = s5_eng
    items.append({"id": "s_mat_resp", "max_points": 9.6, "achievement": s5, "earned_points": round(9.6 * s5, 2)})

    dup_x = float(ss["dup_pct"])
    dup_ded = 0.0 if dup_x < 2.0 else (5.0 if dup_x >= 20.0 else round(min(5.0, dup_x / 4.0), 2))
    eng_60 = round(sum(x["earned_points"] for x in items), 2)
    eng_pct = round(max(0.0, 100.0 * eng_60 / 60.0 - dup_ded), 2)
    return {
        "schema": "scene_v51_eng60_v2",
        "eng_60": eng_60,
        "eng_pct": eng_pct,
        "dup_pct": dup_x,
        "dup_deduction": dup_ded,
        "disqualified": False,
        "items": items,
    }


def evaluate_rigid_3d_assets(
    scene_id: object,
    blend_path: pathlib.Path,
    condition: str = "v2v-without_assets",
    blender_bin: Optional[str] = None,
    timeout_s: int = 360,
    ref_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Prop Dynamics 3D Entity + Scene engineering evaluation (skipped on with_assets)."""
    cond_l = str(condition or "v2v-without_assets").lower()
    if "with_assets" in cond_l and "without_assets" not in cond_l:
        return {"applicable": False, "reason": "with_assets uses supplied 3D assets (scored 100% on 4D physics)", "roles_100": None, "scene_100": None}

    sid = normalize_scene_id(scene_id)
    bbin = resolve_blender_bin(blender_bin)
    if not bbin:
        raise FileNotFoundError("Blender binary not found. Set BLENDER_BIN or install Blender 5.2.2.")

    probe_script = pathlib.Path(__file__).resolve().parent / "asset3d_blender.py"
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_json = pathlib.Path(tf.name)

    cmd = [
        bbin, "--background", "--factory-startup", str(blend_path),
        "--python", str(probe_script), "--",
        sid, str(tmp_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    try:
        if proc.returncode != 0 or not tmp_json.exists() or tmp_json.stat().st_size == 0:
            tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
            raise RuntimeError(f"Blender rigid 3D probe failed (rc={proc.returncode}): {tail}")
        raw = json.loads(tmp_json.read_text(encoding="utf-8"))
    finally:
        tmp_json.unlink(missing_ok=True)

    role_eng = score_entity_engineering_60(sid, raw, ref_metrics=ref_metrics)
    scene_eng = score_scene_engineering_60(raw, ref_metrics=ref_metrics)
    return {
        "applicable": True,
        "scene": sid,
        "roles_100": role_eng["eng_pct"],
        "scene_100": scene_eng["eng_pct"],
        "roles_engineering": role_eng,
        "scene_engineering": scene_eng,
        "partition_tier": raw.get("partition_tier"),
    }
