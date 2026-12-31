"""3D Asset Fidelity scoring (character and scene engineering)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

ROLE_PILLAR_WEIGHTS = (0.30, 0.45, 0.25)
ROLE_FINE_CURV_MIX = (0.20, 0.80)
ROLE_NONQUAD_GATE = (0.50, 0.50)

SCENE_PILLAR_WEIGHTS = (0.50, 0.50)
SCENE_GEO_BLEND = (0.40, 0.60)
SCENE_MESH_MIX = (0.50, 0.50)
SCENE_NONCONV_GATE = (0.50, 0.50)
SCENE_RELIEF_SUB_WEIGHTS = (0.35, 0.25, 0.20, 0.20)

PRODUCTION_POLISH_EXPONENT = 1.65


def quantile_recall(a: np.ndarray, b: np.ndarray) -> float:
    """Compute clipped quantile recall of `a` against `b`."""
    x = np.sort(np.asarray(a, dtype=float), axis=0)
    y = np.sort(np.asarray(b, dtype=float), axis=0)
    if len(x) == 0 or len(y) == 0:
        return 1.0
    if len(x) != len(y):
        n = min(len(x), len(y))
        grid = (np.arange(n) + 0.5) / n
        x = np.asarray([np.interp(grid, (np.arange(len(x)) + 0.5) / len(x), col) for col in x.T]).T
        y = np.asarray([np.interp(grid, (np.arange(len(y)) + 0.5) / len(y), col) for col in y.T]).T
    den = float(y.sum())
    if den <= 1e-8:
        return 1.0
    return float(min(1.0, max(0.0, np.minimum(x, y).sum() / den)))


def extract_normal_views(
    norm_frames: Sequence,
    scale_idx: int = 0,
    bins: Sequence[int] = (1, 2),
) -> List[np.ndarray]:
    views_per_frame = []
    for frame in norm_frames:
        if frame is None:
            continue
        arr = np.asarray(frame, dtype=float)[:, scale_idx, :]
        tot = arr.sum(axis=1)
        valid = tot >= 64
        if int(valid.sum()) < 3:
            continue
        views_per_frame.append(arr[valid][:, list(bins)] / tot[valid, None])
    return views_per_frame


def extract_rgb_scales(rgb_views: Sequence) -> List[Optional[np.ndarray]]:
    out: List[Optional[np.ndarray]] = []
    for s in range(3):
        rows = [v[s] for v in rgb_views if v and v[s] is not None]
        out.append(np.asarray(rows, dtype=float) if len(rows) >= 3 else None)
    return out


def extract_component_freeform(geo_obs: Sequence[dict]) -> List[Optional[Dict[str, float]]]:
    out: List[Optional[Dict[str, float]]] = []
    for obs in geo_obs:
        comps = obs.get("components", {})
        if not comps:
            out.append(None)
            continue
        arr = np.asarray(list(comps.values()), dtype=float)
        area = arr[:, 0]
        wt = float(area.sum())
        if wt <= 1e-9:
            out.append(None)
            continue
        p = area / wt
        if arr.shape[1] == 3:
            convex = np.clip(arr[:, 1], 0.0, 1.0)
            efit = np.clip(arr[:, 2], 0.0, 1.0)
        else:
            convex = np.clip(arr[:, 4], 0.0, 1.0)
            efit = np.clip(arr[:, 5], 0.0, 1.0)
        non_conv = float((p * (1.0 - convex)).sum())
        non_quad = float((p * (1.0 - efit)).sum())
        prim_blob = float(p[(convex >= 0.85) & (efit >= 0.80)].sum())
        out.append(dict(non_quad=non_quad, non_conv=non_conv, prim_blob=prim_blob))
    return out


def compute_role_signals(
    cand_norm: Sequence,
    ref_norm: Sequence,
    cand_rgb: Sequence,
    ref_rgb: Sequence,
    cand_geo: Sequence[dict],
    ref_geo: Sequence[dict],
) -> Dict[str, float]:
    va = extract_normal_views(cand_norm, scale_idx=0, bins=(1, 2))
    vr = extract_normal_views(ref_norm, scale_idx=0, bins=(1, 2))
    g_fine = max((quantile_recall(u, v) for u in va for v in vr), default=1.0) if (va and vr) else 1.0

    pa = extract_rgb_scales(cand_rgb)
    pr = extract_rgb_scales(ref_rgb)
    p_list = [quantile_recall(a, b) for a, b in zip(pa, pr) if a is not None and b is not None]
    p_orient = float(np.mean(p_list)) if p_list else 1.0

    fa = [x for x in extract_component_freeform(cand_geo) if x is not None]
    fr = [x for x in extract_component_freeform(ref_geo) if x is not None]
    if fa and fr:
        g_nonquad = max(
            min(1.0, a["non_quad"] / r["non_quad"]) if r["non_quad"] > 0.05 else 1.0
            for a in fa for r in fr
        )
        g_nonconv = max(
            min(1.0, a["non_conv"] / r["non_conv"]) if r["non_conv"] > 0.02 else 1.0
            for a in fa for r in fr
        )
        prim_blob = float(np.mean([a["prim_blob"] for a in fa]))
    else:
        g_nonquad = 1.0
        g_nonconv = 1.0
        prim_blob = 0.0

    return dict(
        g_fine=float(np.clip(g_fine, 0.0, 1.0)),
        g_nonquad=float(np.clip(g_nonquad, 0.0, 1.0)),
        g_nonconv=float(np.clip(g_nonconv, 0.0, 1.0)),
        p_orient=float(np.clip(p_orient, 0.0, 1.0)),
        prim_blob=prim_blob,
    )


def score_role_slot(
    base_axes: Sequence[float],
    ref_caps: Sequence[float],
    sig: Dict[str, float],
    exponent: float = PRODUCTION_POLISH_EXPONENT,
) -> Dict[str, float]:
    b = np.asarray(base_axes, dtype=float)
    c = np.asarray(ref_caps, dtype=float)
    if len(b) != 7 or len(c) != 7:
        raise ValueError(f"Expected 7 role engineering axes, got {len(b)} and {len(c)}")
    base_sum = float(b.sum())

    c_str = float(c[:3].sum())
    p_struct = float(np.clip(b[:3].sum() / c_str, 0.0, 1.0)) if c_str > 1e-9 else 1.0
    p_ax3 = float(np.clip(b[3] / c[3], 0.0, 1.0)) if c[3] > 1e-9 else 1.0
    c_crf = float(c[4:].sum())
    p_crf_raw = float(np.clip(b[4:].sum() / c_crf, 0.0, 1.0)) if c_crf > 1e-9 else 1.0

    w_str, w_geo, w_crf = ROLE_PILLAR_WEIGHTS
    m_ax3, m_gf = ROLE_FINE_CURV_MIX
    g_fl, g_sp = ROLE_NONQUAD_GATE

    p_geo_base = m_ax3 * p_ax3 + m_gf * sig["g_fine"]
    anti_prim_gate = g_fl + g_sp * math.sqrt(sig["g_nonquad"])
    p_geo = float(np.clip(p_geo_base * anti_prim_gate, 0.0, 1.0))
    p_craft = float(np.clip(p_crf_raw * math.sqrt(sig["p_orient"]), 0.0, 1.0))

    raw_3pillar = (p_struct ** w_str) * (p_geo ** w_geo) * (p_craft ** w_crf)
    final_score = float(60.0 * (raw_3pillar ** exponent))

    return dict(
        final=final_score,
        base_sum=base_sum,
        p_struct=p_struct,
        p_geo=p_geo,
        p_craft=p_craft,
        anti_prim_gate=anti_prim_gate,
    )


def compute_scene_signals(
    cand_relief: Dict[str, np.ndarray],
    ref_relief: Dict[str, np.ndarray],
    cand_mesh_rec: Optional[dict],
    ref_mesh_rec: Optional[dict],
) -> Dict[str, float]:
    ref_geo2 = ref_relief["geo"][:, 2] if ref_relief["geo"].ndim == 2 else ref_relief["geo"]
    use = (ref_relief["w"].mean(axis=1) >= 24) & (ref_geo2 > 0.1)

    sh_a = cand_relief["shape"].astype(float) / np.maximum(600.0, cand_relief["den"].astype(float)[:, None, None])
    sh_r = ref_relief["shape"].astype(float) / np.maximum(600.0, ref_relief["den"].astype(float)[:, None, None])
    jn_a = cand_relief["join"].astype(float) / np.maximum(600.0, cand_relief["den"].astype(float)[:, None, None])
    jn_r = ref_relief["join"].astype(float) / np.maximum(600.0, ref_relief["den"].astype(float)[:, None, None])

    def iou_channels(a: np.ndarray, b: np.ndarray, chs: Sequence[int]) -> float:
        x, y = a[:, list(chs), :], b[:, list(chs), :]
        mi = np.minimum(x, y).sum(axis=2)
        ma = np.maximum(x, y).sum(axis=2)
        act = (y.sum(axis=2) > 0) & use[:, None]
        if not act.any():
            return 1.0
        rat = mi / np.maximum(ma, 1e-15)
        good = act.any(axis=1)
        return float(np.mean((rat * act).sum(axis=1)[good] / act.sum(axis=1)[good]))

    sh1 = iou_channels(sh_a, sh_r, (0, 1))
    sh3 = iou_channels(sh_a, sh_r, (2, 3))
    jn1 = iou_channels(jn_a, jn_r, (0, 1))
    n_views = sh_a.shape[0]
    dep_a = sh_a.reshape(n_views, 6, 6, 6)[:, :4, :, 2:].reshape(n_views, 4, -1)
    dep_r = sh_r.reshape(n_views, 6, 6, 6)[:, :4, :, 2:].reshape(n_views, 4, -1)
    dep = iou_channels(dep_a, dep_r, (0, 1, 2, 3))
    w0, w1, w2, w3 = SCENE_RELIEF_SUB_WEIGHTS
    p_geo_relief = float(np.clip(w0 * sh1 + w1 * sh3 + w2 * jn1 + w3 * dep, 0.0, 1.0))

    def extract_mesh_stats(rec: Optional[dict]) -> Optional[dict]:
        if not rec:
            return None
        fs = [f for f in rec.get("frames", []) if f and not f.get("empty") and f.get("valid_px", 0) >= 64]
        if not fs:
            return None
        h1 = np.array([np.array(f["hists"][0], float) / max(sum(f["hists"][0]), 1) for f in fs])
        return dict(
            h1=h1,
            non_conv=float(np.mean([f["non_conv"] for f in fs])),
            prim_blob=float(np.mean([f["prim_blob"] for f in fs])),
            n_objs=float(np.mean([f["n_objs"] for f in fs])),
        )

    ca = extract_mesh_stats(cand_mesh_rec)
    cr = extract_mesh_stats(ref_mesh_rec)
    if cr is None:
        s_fine1 = s_det1 = s_nconv = 1.0
        n_vis_objs = ca["n_objs"] if ca is not None else 0.0
        prim_blob = ca["prim_blob"] if ca is not None else 0.0
    elif ca is None:
        s_fine1 = s_det1 = s_nconv = 0.0
        n_vis_objs = 0.0
        prim_blob = 0.0
    else:
        s_fine1 = quantile_recall(ca["h1"][:, [1, 2]], cr["h1"][:, [1, 2]])
        s_det1 = quantile_recall(ca["h1"][:, [1, 2, 3, 4, 5]], cr["h1"][:, [1, 2, 3, 4, 5]])
        s_nconv = min(1.0, ca["non_conv"] / cr["non_conv"]) if cr["non_conv"] > 0.05 else 1.0
        n_vis_objs = ca["n_objs"]
        prim_blob = ca["prim_blob"]

    m0, m1 = SCENE_MESH_MIX
    nc_fl, nc_sp = SCENE_NONCONV_GATE
    s_mesh_fine = float(np.clip((m0 * s_fine1 + m1 * s_det1) * (nc_fl + nc_sp * math.sqrt(s_nconv)), 0.0, 1.0))

    b_rel, b_mesh = SCENE_GEO_BLEND
    p_geo_unified = float(np.clip(b_rel * p_geo_relief + b_mesh * s_mesh_fine, 0.0, 1.0))

    return dict(
        sh1=sh1,
        sh3=sh3,
        jn1=jn1,
        dep=dep,
        p_geo_relief=p_geo_relief,
        s_fine1=s_fine1,
        s_det1=s_det1,
        s_nconv=s_nconv,
        s_mesh_fine=s_mesh_fine,
        p_geo_unified=p_geo_unified,
        n_vis_objs=n_vis_objs,
        prim_blob=prim_blob,
    )


def score_scene_engineering(
    base_scene_score: float,
    sig: Dict[str, float],
    exponent: float = PRODUCTION_POLISH_EXPONENT,
) -> Dict[str, float]:
    f0 = float(np.clip(base_scene_score / 60.0, 0.0, 1.0))
    w0, w1 = SCENE_PILLAR_WEIGHTS
    coupled = (f0 ** w0) * (sig["p_geo_unified"] ** w1)
    final_score = float(60.0 * (coupled ** exponent))
    return dict(
        final=final_score,
        base_scene=float(base_scene_score),
        p_geo_unified=sig["p_geo_unified"],
        s_mesh_fine=sig["s_mesh_fine"],
    )


def _match_role_collection(
    slot: str,
    role_probe_roles: Dict[str, dict],
    alias_collection: Optional[str] = None,
) -> Optional[dict]:
    """Match a rubric role slot (e.g., 'boy') to a probed `ROLE_*` collection."""
    s_low = slot.lower()
    exact_keys: List[str] = []
    if alias_collection:
        exact_keys.append(alias_collection)
    exact_keys.extend((f"ROLE_{slot}", slot, f"role_{s_low}"))
    for k in exact_keys:
        for rk, rv in role_probe_roles.items():
            if rk.lower() == k.lower():
                return rv
    stems = [s_low]
    if alias_collection:
        ast = alias_collection.lower().removeprefix("role_")
        if ast and ast not in stems:
            stems.append(ast)
    for rk, rv in role_probe_roles.items():
        stem = rk.lower().removeprefix("role_")
        if any(st in stem or stem in st for st in stems):
            return rv
    non_empty = [rv for rv in role_probe_roles.values() if rv and not rv.get("empty")]
    return non_empty[0] if len(non_empty) == 1 else None


def evaluate_3d_from_probes(
    role_probe: Dict[str, Any],
    scene_probe: Dict[str, Any],
    ref_stats: Dict[str, Any],
    role_aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute 60-point 3D Character and 3D Scene engineering scores against `ref_3d_stats.json`.

    Uses the exact normal-curvature quantile recall, anti-primitive freeform gate, and
    camera-frustum Z-buffer mesh-detail formulas against pre-extracted statistical reference
    signatures (no Oracle `.blend` required).
    """
    probed_roles = role_probe.get("roles", {}) if isinstance(role_probe, dict) else {}
    ref_roles = ref_stats.get("role", {})

    role_slots: Dict[str, Any] = {}
    role_scores: List[float] = []
    aliases = role_aliases or {}
    for slot, rref in sorted(ref_roles.items()):
        cand = _match_role_collection(slot, probed_roles, alias_collection=aliases.get(slot))
        if not cand or cand.get("empty") or not cand.get("normal_hists"):
            role_slots[slot] = dict(engineering_60=0.0, empty=True, g_fine=0.0, g_nonquad=0.0)
            role_scores.append(0.0)
            continue

        # Normal-curvature quantile recall across the 12 orthographic views (per-frame max, canonical fidelity_core)
        na_arr = np.asarray(cand["normal_hists"], dtype=float)
        na_frames = [na_arr] if na_arr.ndim == 3 else list(na_arr)
        nr_arr = np.asarray(rref["normal_hists"], dtype=float)
        nr_frames = [nr_arr] if nr_arr.ndim == 3 else list(nr_arr)
        va = extract_normal_views(na_frames)
        vr = extract_normal_views(nr_frames)
        if va and vr:
            g_fine = float(np.clip(max(quantile_recall(u, v) for u in va for v in vr), 0.0, 1.0))
        else:
            g_fine = 0.0

        # Anti-primitive freeform ratio against reference freeform summary
        ref_nq = float(rref.get("freeform", {}).get("non_quad", 0.0))
        cand_nq = float(cand.get("non_quad", 0.0))
        g_nonquad = float(np.clip(cand_nq / max(ref_nq, 1e-6), 0.0, 1.0)) if ref_nq > 0.02 else 1.0

        # Oriented shading micro-detail (from rendered views rgb_hists when available, else fine-normal orientation)
        p_orient = g_fine
        if cand.get("rgb_hists") and rref.get("rgb_hists"):
            ra = extract_rgb_scales(cand["rgb_hists"])
            rr = extract_rgb_scales(rref["rgb_hists"])
            ps = [quantile_recall(a, b) for a, b in zip(ra, rr) if a is not None and b is not None]
            if ps:
                p_orient = float(np.clip(np.mean(ps), 0.0, 1.0))

        # Real 7-axis Blender structural/topology/craft measurements (dual-pose rig actuation, reset, UV/PBR)
        ref_caps = np.asarray(rref.get("caps") or [5.0, 10.0, 10.0, 15.0, 10.0, 0.0, 10.0], dtype=float)
        if cand.get("b_axes") and len(cand["b_axes"]) == 7:
            b_ratios = np.clip(np.asarray(cand["b_axes"], dtype=float), 0.0, 1.0)
            b_vec = b_ratios * ref_caps
            scored_r = score_role_slot(b_vec, ref_caps, dict(g_fine=g_fine, g_nonquad=g_nonquad, p_orient=p_orient))
            eng_60 = scored_r["final"]
            p_struct = scored_r["p_struct"]
            g_geo = scored_r["p_geo"]
            p_craft = scored_r["p_craft"]
        else:
            # Fallback for minimal unit-test probes without b_axes
            g_geo = float(np.clip(g_fine * (0.50 + 0.50 * math.sqrt(g_nonquad)), 0.0, 1.0))
            p_struct = 1.0 if int(cand.get("triangles", 0)) >= 64 else float(cand.get("triangles", 0)) / 64.0
            p_craft = float(np.clip(math.sqrt(max(p_orient, 0.0)), 0.0, 1.0))
            eng_60 = 60.0 * float((max(p_struct, 0.0) ** 0.30 * max(g_geo, 0.0) ** 0.45 * max(p_craft, 0.0) ** 0.25) ** PRODUCTION_POLISH_EXPONENT)

        role_slots[slot] = dict(
            engineering_60=round(eng_60, 4),
            empty=False,
            triangles=int(cand.get("triangles", 0)),
            g_fine=round(g_fine, 5),
            g_nonquad=round(g_nonquad, 5),
            p_struct=round(float(p_struct), 5),
            p_geo=round(float(g_geo), 5),
            p_craft=round(float(p_craft), 5),
            p_orient=round(float(p_orient), 5),
            non_quad=round(cand_nq, 5),
            prim_blob=round(float(cand.get("prim_blob", 0.0)), 5),
        )
        role_scores.append(eng_60)

    role_eng_60 = round(float(np.mean(role_scores)), 4) if role_scores else None

    # Scene 60-point engineering score via real candidate relief + Z-buffer mesh signals + Blender base_scene_60
    ref_scene = ref_stats.get("scene", {})
    ref_mesh = ref_scene.get("mesh")
    ref_relief_raw = ref_scene.get("relief")
    if ref_relief_raw:
        ref_relief = {k: np.asarray(v, dtype=float) for k, v in ref_relief_raw.items()}
        cand_relief_raw = scene_probe.get("relief") if isinstance(scene_probe, dict) else None
        if cand_relief_raw:
            cand_relief = {k: np.asarray(v, dtype=float) for k, v in cand_relief_raw.items()}
            ssig = compute_scene_signals(cand_relief, ref_relief, scene_probe, ref_mesh)
            p_geo_use = float(ssig["p_geo_unified"])
        else:
            # Minimal probe without relief maps: evaluate mesh fidelity without fake relief=1.0 inflation
            zero_relief = {k: np.zeros_like(v) for k, v in ref_relief.items()}
            ssig = compute_scene_signals(zero_relief, ref_relief, scene_probe, ref_mesh)
            p_geo_use = float(ssig["s_mesh_fine"])

        base_s60 = scene_probe.get("base_scene_60") if isinstance(scene_probe, dict) else None
        if base_s60 is not None:
            scored_s = score_scene_engineering(float(base_s60), {**ssig, "p_geo_unified": p_geo_use})
            scene_eng_60 = round(scored_s["final"], 4)
        else:
            f0 = 1.0 if ssig["n_vis_objs"] > 0 else 0.0
            scene_eng_60 = round(60.0 * float((f0 ** 0.50 * max(p_geo_use, 0.0) ** 0.50) ** PRODUCTION_POLISH_EXPONENT), 4)
    else:
        ssig = {}
        scene_eng_60 = 0.0

    return dict(
        scene_id=ref_stats.get("scene_id"),
        slug=ref_stats.get("slug"),
        character_engineering_60=role_eng_60,
        character_slots=role_slots,
        scene_engineering_60=scene_eng_60,
        scene_signals={k: round(float(v), 5) for k, v in ssig.items()},
    )
