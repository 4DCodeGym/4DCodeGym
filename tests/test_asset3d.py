"""Unit tests for 3D Asset Fidelity scoring, native mesh libraries, and VLM rubric."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import numpy as np
import pytest

from codegym.eval.asset3d import (
    compute_role_signals,
    quantile_recall,
    score_role_slot,
    score_scene_engineering,
)
from codegym.eval.vlm_rubric import SCENE_VISUAL_RUBRIC, call_vlm_judge, score_two_stage_verdicts
from codegym.native_libs import build_native
from codegym.probes.role_mesh_probe import component_stats


def test_quantile_recall_exact_self_and_no_excess_bonus():
    ref = np.array([[0.10, 0.20], [0.15, 0.25], [0.20, 0.30], [0.25, 0.35]])
    assert math.isclose(quantile_recall(ref, ref), 1.0, abs_tol=1e-9)
    assert math.isclose(quantile_recall(ref * 5.0, ref), 1.0, abs_tol=1e-9)
    assert quantile_recall(ref * 0.2, ref) < 0.3


def test_role_reference_exact_60():
    norm = [np.full((12, 3, 6), 100.0)]
    rgb = [[np.full((6, 4), 0.2), np.full((6, 4), 0.2), np.full((6, 4), 0.2)]]
    geo = [{"components": {"0": [10.0, 0.2, 0.2]}}]
    sig = compute_role_signals(norm, norm, rgb, rgb, geo, geo)
    caps = [10.0, 10.0, 10.0, 10.0, 7.0, 7.0, 6.0]
    res = score_role_slot(caps, caps, sig)
    assert math.isclose(res["final"], 60.0, abs_tol=1e-6)


def test_anti_primitive_gate_penalizes_sphere_cheat():
    norm = [np.full((12, 3, 6), 100.0)]
    rgb = [[np.full((6, 4), 0.2), np.full((6, 4), 0.2), np.full((6, 4), 0.2)]]
    ref_geo = [{"components": {"0": [10.0, 0.1, 0.1]}}]
    sphere_geo = [{"components": {"0": [10.0, 0.99, 0.99]}}]
    sig = compute_role_signals(norm, norm, rgb, rgb, sphere_geo, ref_geo)
    caps = [10.0, 10.0, 10.0, 10.0, 7.0, 7.0, 6.0]
    res_ref = score_role_slot(caps, caps, compute_role_signals(norm, norm, rgb, rgb, ref_geo, ref_geo))
    res_sphere = score_role_slot(caps, caps, sig)
    assert res_sphere["anti_prim_gate"] < 0.60
    assert res_sphere["final"] < res_ref["final"] - 10.0


def test_scene_reference_exact_60():
    res = score_scene_engineering(60.0, {"p_geo_unified": 1.0, "s_mesh_fine": 1.0})
    assert math.isclose(res["final"], 60.0, abs_tol=1e-6)


def test_vlm_rubric_scoring_and_modality_guard():
    axes = [name for grp in SCENE_VISUAL_RUBRIC["groups"] for name, _ in grp["axes"]]
    full = score_two_stage_verdicts([{"axis": a, "tier": 1.0} for a in axes], SCENE_VISUAL_RUBRIC)
    assert math.isclose(full["total"], 40.0, abs_tol=1e-6)
    half = score_two_stage_verdicts([{"axis": a, "tier": 0.5} for a in axes], SCENE_VISUAL_RUBRIC)
    assert math.isclose(half["total"], 20.0, abs_tol=1e-6)

    with pytest.raises(ValueError, match="only supported for V2V"):
        call_vlm_judge("sys", {}, [Path("a.png")], modality="t2v", reference_image_paths=[Path("r.png")])
    with pytest.raises(ValueError, match="only supported for V2V"):
        call_vlm_judge("sys", {}, [Path("a.png")], modality="s2v", reference_image_paths=[Path("r.png")])


def test_native_libraries_and_component_stats():
    libs = build_native(force=False)
    assert set(libs.keys()) == {"mesh_probe.so", "normal_curvature.so", "scene_frustum_rast.so"}
    for path in libs.values():
        assert path.is_file() and path.stat().st_size > 0
        assert ctypes.CDLL(str(path)) is not None

    v = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.float32,
    )
    t = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]],
        dtype=np.int32,
    )
    labels = np.zeros(len(t), dtype=np.int32)
    exp = np.ones(len(t), dtype=np.float64) * 10.0
    stats = component_stats(v, t, labels, exp)
    assert stats["regions"] == 1
    assert "0" in stats["components"]



def test_scene_empty_agent_mesh_scores_zero() -> None:
    from codegym.eval.asset3d import compute_scene_signals

    relief = {
        "geo": np.ones((12, 3), dtype=float),
        "w": np.full((12, 4), 100.0, dtype=float),
        "den": np.full((12,), 1000.0, dtype=float),
        "shape": np.ones((12, 6, 36), dtype=float) * 10.0,
        "join": np.ones((12, 4, 24), dtype=float) * 10.0,
    }
    cr = {
        "frames": [
            {
                "valid_px": 256,
                "hists": [[10, 20, 30, 40], [10, 20, 30, 40]],
                "q50": 0.4,
                "q90": 0.8,
                "non_conv": 0.35, "prim_blob": 0.1, "n_objs": 5,
            }
        ]
    }
    ca_empty = {"frames": [{"empty": True, "valid_px": 0}]}
    out = compute_scene_signals(relief, relief, ca_empty, cr)
    assert out["s_fine1"] == 0.0
    assert out["s_det1"] == 0.0
    assert out["s_nconv"] == 0.0
    assert out["s_mesh_fine"] == 0.0


def test_evaluate_3d_from_probes_self_check_60() -> None:
    import ast
    from codegym.eval.asset3d import evaluate_3d_from_probes

    # Verify deterministic view renderer compiles cleanly
    ast.parse((Path(__file__).resolve().parents[1] / "codegym/probes/render_3d_views.py").read_text(encoding="utf-8"))

    ref_h = np.zeros((12, 3, 6), dtype=float)
    ref_h[:, :, 1] = 25.0
    ref_h[:, :, 2] = 25.0
    ref_h[:, :, 3] = 50.0
    frame_rec = {
        "frame": 50,
        "valid_px": 512,
        "n_objs": 6,
        "non_conv": 0.45,
        "non_quad": 0.65,
        "prim_blob": 0.10,
        "hists": [[10, 20, 25, 20, 15, 10], [10, 20, 25, 20, 15, 10]],
        "empty": False,
    }
    ref_stats = {
        "scene_id": 1,
        "slug": "scene_01_cliffside_chase",
        "role": {
            "boy": {
                "normal_hists": ref_h.tolist(),
                "freeform": {"non_quad": 0.70, "non_conv": 0.50, "prim_blob": 0.10},
                "caps": [5.0, 10.0, 10.0, 15.0, 10.0, 0.0, 10.0],
            }
        },
        "scene": {
            "frames": [50],
            "mesh": {"frames": [frame_rec]},
            "relief": {
                "geo": np.ones((12, 3), dtype=float).tolist(),
                "w": np.full((12, 4), 100.0, dtype=float).tolist(),
                "den": np.full((12,), 1000.0, dtype=float).tolist(),
                "shape": (np.ones((12, 6, 36), dtype=float) * 10.0).tolist(),
                "join": (np.ones((12, 4, 24), dtype=float) * 10.0).tolist(),
            },
        },
    }
    role_probe = {
        "frame": 1,
        "roles": {
            "ROLE_boy": {
                "empty": False,
                "triangles": 2400,
                "non_quad": 0.70,
                "prim_blob": 0.10,
                "normal_hists": ref_h.tolist(),
            }
        },
    }
    scene_probe = {"frames": [frame_rec]}
    res = evaluate_3d_from_probes(role_probe, scene_probe, ref_stats)
    assert math.isclose(res["character_engineering_60"], 60.0, abs_tol=1e-3), res
    assert math.isclose(res["scene_engineering_60"], 60.0, abs_tol=1e-3), res


def test_evaluate_3d_role_aliases():
    import numpy as np
    from codegym.eval.asset3d import evaluate_3d_from_probes

    ref_h = np.zeros((12, 3, 6), dtype=float); ref_h[:, :, 1] = 25.0; ref_h[:, :, 2] = 25.0; ref_h[:, :, 3] = 50.0; hist = ref_h.tolist()
    ref_stats = {
        "role": {
            "hero": {"normal_hists": hist, "freeform": {"non_quad": 0.5}},
            "crow": {"normal_hists": hist, "freeform": {"non_quad": 0.5}},
        },
        "scene": {"mesh": {"frames": {}}, "relief": None},
    }
    role_probe = {
        "roles": {
            "ROLE_einar": {"empty": False, "triangles": 500, "non_quad": 0.5, "normal_hists": hist},
            "ROLE_huginn": {"empty": False, "triangles": 400, "non_quad": 0.5, "normal_hists": hist},
        }
    }
    res = evaluate_3d_from_probes(
        role_probe,
        {"frames": {}},
        ref_stats,
        role_aliases={"hero": "ROLE_einar", "crow": "ROLE_huginn"},
    )
    assert res["character_engineering_60"] == 60.0
    assert res["character_slots"]["hero"]["empty"] is False
    assert res["character_slots"]["crow"]["empty"] is False


def test_unrigged_placeholder_cube_not_inflated():
    import numpy as np
    from codegym.eval.asset3d import evaluate_3d_from_probes

    ref_h = np.zeros((12, 3, 6), dtype=float)
    ref_h[:, :, 1] = 25.0
    ref_h[:, :, 2] = 25.0
    ref_h[:, :, 3] = 50.0
    ref_stats = {
        "role": {"boy": {"normal_hists": ref_h.tolist(), "freeform": {"non_quad": 0.7}, "caps": [5, 10, 10, 15, 10, 0, 10]}},
        "scene": {"mesh": {"frames": []}, "relief": None},
    }
    # Real probe emitting b_axes=[0, 0, 0, 1, 0, 0, 0] for an unrigged, untextured 64-tri box
    role_probe = {
        "roles": {
            "ROLE_boy": {
                "empty": False,
                "triangles": 64,
                "non_quad": 0.0,
                "normal_hists": ref_h.tolist(),
                "b_axes": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            }
        }
    }
    res = evaluate_3d_from_probes(role_probe, {"frames": [], "base_scene_60": 0.0}, ref_stats)
    assert res["character_engineering_60"] == 0.0
    assert res["scene_engineering_60"] == 0.0
