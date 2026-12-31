"""Unit tests for 4D Motion scoring."""
from __future__ import annotations

import math

from codegym.eval.motion import score_motion


def test_reference_exact_100_t2v_and_v2v():
    rows = [
        ("completion", 40.0, 40.0),
        ("tracking", 20.0, 20.0),
        ("camera", 25.0, 25.0),
        ("lighting", 15.0, 15.0),
    ]
    res_t2v = score_motion(rows, gross_physics_deduction=0.0, dino_score=None)
    res_v2v = score_motion(rows, gross_physics_deduction=0.0, dino_score=100.0)
    assert math.isclose(res_t2v["motion"], 100.0, abs_tol=1e-12)
    assert math.isclose(res_v2v["motion"], 100.0, abs_tol=1e-12)


def test_non_compensatory_zero_pillar_collapses_score():
    rows = [
        ("completion", 0.0, 60.0),
        ("camera", 40.0, 40.0),
    ]
    res = score_motion(rows, gross_physics_deduction=0.0, dino_score=95.0)
    assert res["pos_gm"] == 0.0
    assert res["motion"] == 0.0


def test_proportional_physics_decay():
    rows = [("completion", 30.0, 60.0), ("camera", 20.0, 40.0)]
    res_clean = score_motion(rows, gross_physics_deduction=0.0, dino_score=None)
    res_pen = score_motion(rows, gross_physics_deduction=35.0, dino_score=None)
    res_floor = score_motion(rows, gross_physics_deduction=120.0, dino_score=None)
    assert math.isclose(res_clean["motion"], 50.0, abs_tol=1e-9)
    assert math.isclose(res_pen["motion"], 50.0 * 0.65, abs_tol=1e-9)
    assert math.isclose(res_pen["phys_f"], 0.65, abs_tol=1e-9)
    assert res_floor["motion"] == 0.0


def test_sqrt_multiplicative_dino_gate():
    rows = [("completion", 60.0, 60.0), ("camera", 40.0, 40.0)]
    res = score_motion(rows, gross_physics_deduction=0.0, dino_score=64.0)
    expected = 100.0 * math.sqrt(64.0 / 100.0)
    assert math.isclose(res["motion"], expected, abs_tol=1e-9)
    assert math.isclose(res["vis_f"], 0.8, abs_tol=1e-9)
    res_zero_dino = score_motion(rows, gross_physics_deduction=0.0, dino_score=0.0)
    assert res_zero_dino["motion"] == 0.0
