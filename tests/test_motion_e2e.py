"""End-to-end unit tests for 4D Motion per-criterion scoring and continuous physics."""
from __future__ import annotations

import math
from codegym.eval.motion_physics import evaluate_physics, intensity, peak_units
from codegym.eval.motion_scorer import score_motion_from_probe


def _sample_rubric() -> dict:
    return {
        "scene_id": 3,
        "slug": "scene_03_stealth_and_evasion",
        "modality": "S2V",
        "fps": 24,
        "frames": [1, 49],
        "shots": [{"id": "s1", "start_s": 0.0, "end_s": 2.0}],
        "roles": {"agent": {"collection": "ROLE_agent", "nominal_height_m": 1.65}},
        "motion": {
            "conditions": {
                "without_assets": {
                    "budgets": {"completion": 40.0, "tracking": 20.0, "camera": 20.0, "composition": 20.0},
                    "criteria": [
                        {
                            "id": "completion/s1/agent/displacement",
                            "category": "completion",
                            "pillar": "action_core",
                            "segment": "s1",
                            "role": "agent",
                            "window": [0.0, 2.0],
                            "metric": "role_displacement",
                            "target": {"disp_m": 2.0, "path_m": 2.0, "dz_m": 0.0, "scale_m": 1.65},
                            "max": 40.0,
                        },
                        {
                            "id": "tracking/s1/agent/trajectory",
                            "category": "tracking",
                            "pillar": "action_core",
                            "segment": "s1",
                            "role": "agent",
                            "window": [0.0, 2.0],
                            "metric": "trajectory_direction",
                            "target": {"dir_xy": [1.0, 0.0], "horiz_m": 2.0, "speed_mps": 1.0, "active_frac": 1.0, "scale_m": 1.65},
                            "max": 20.0,
                        },
                        {
                            "id": "camera/s1/orientation",
                            "category": "camera",
                            "pillar": "staging_cinematography",
                            "segment": "s1",
                            "role": None,
                            "window": [0.0, 2.0],
                            "metric": "camera_orientation",
                            "target": {"az_deg": 0.0, "pitch_deg": 0.0, "focal_mm": 35.0},
                            "max": 20.0,
                        },
                        {
                            "id": "composition/s1/agent/framing",
                            "category": "composition",
                            "pillar": "staging_cinematography",
                            "segment": "s1",
                            "role": "agent",
                            "window": [0.0, 2.0],
                            "metric": "screen_framing",
                            "target": {"cx": 0.5, "cy": 0.5, "proj_h": 0.45, "vis_ratio": 1.0},
                            "max": 20.0,
                        },
                    ],
                }
            },
            "physics": {
                "limits": {"sink": 0.01, "scene": 0.02, "self": 0.015, "pen": 0.02},
                "share": 0.25,
                "power": 0.5,
                "uncapped": True,
                "support_exemptions": [{"segment": "s1", "role": "agent", "context": "jump", "start_s": 0.8, "end_s": 1.2}],
            },
            "dino_gate": {"enabled": True, "mode": "sqrt_multiplicative", "policy": "storyboard_midpoints"},
        },
    }


def _make_probe(dx: float = 2.0, sink_depth: float = 0.0, float_at_t: float | None = None) -> dict:
    frames = []
    n = 25
    for i in range(n):
        t = 2.0 * i / (n - 1)
        x = dx * i / (n - 1)
        fl = 0.5 if (float_at_t is not None and abs(t - float_at_t) < 0.05) else 0.0
        frames.append({
            "f": 1 + 2 * i,
            "t": round(t, 4),
            "cam": {"name": "Cam", "loc": [0.0, -5.0, 1.5], "fwd": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "focal": 35.0},
            "subj": {
                "agent": {
                    "visible": True,
                    "screen_in": True,
                    "center": [x, 0.0, 0.825],
                    "height": 1.65,
                    "screen": [0.5, 0.5],
                    "proj_h": 0.45,
                    "facing_yaw_deg": 0.0,
                    "joints": {},
                }
            },
            "phys": {
                "agent": {"height": 1.65, "sink": sink_depth, "float": fl, "scene": 0.0, "skate": False, "joint_drift": 0.0}
            },
            "pen": {},
        })
    return {"schema": "codegym/motion-probe-v1", "fps": 24.0, "f0": 1, "f1": 49, "step": 2, "roles": ["agent"], "cam_cuts_s": [], "frames": frames}


def test_motion_scorer_perfect_match_is_100() -> None:
    rub = _sample_rubric()
    res = score_motion_from_probe(rub, "without_assets", _make_probe(dx=2.0), video_stats=None, dino_score=100.0)
    assert math.isclose(res["score_4d"], 100.0, abs_tol=1e-3), res
    assert res["physics"]["gross"] == 0.0


def test_motion_physics_support_exemption_and_deduction() -> None:
    rub = _sample_rubric()
    # Floating inside exempt jump window [0.8, 1.2] -> zero penalty
    p_exempt = evaluate_physics(_make_probe(float_at_t=1.0), rub)
    assert p_exempt["gross"] == 0.0
    # Floating outside exempt window -> non-zero penalty
    p_bad = evaluate_physics(_make_probe(float_at_t=0.2), rub)
    assert p_bad["gross"] > 0.0
    # Continuous sink deduction lowers final 4D score
    res_clean = score_motion_from_probe(rub, "without_assets", _make_probe(dx=2.0, sink_depth=0.0), dino_score=100.0)
    res_sink = score_motion_from_probe(rub, "without_assets", _make_probe(dx=2.0, sink_depth=0.12), dino_score=100.0)
    assert res_sink["physics"]["gross"] > 0.0
    assert res_sink["score_4d"] < res_clean["score_4d"]
    assert intensity("sink", 0.005, 1.65) == 0.0
    assert peak_units(4.0, 0.5) == 2.0


def test_motion_scorer_penalizes_static_submission() -> None:
    rub = _sample_rubric()
    res_move = score_motion_from_probe(rub, "without_assets", _make_probe(dx=2.0), dino_score=90.0)
    res_static = score_motion_from_probe(rub, "without_assets", _make_probe(dx=0.0), dino_score=90.0)
    assert res_static["summary"]["act_rate"] < 0.35
    assert res_static["score_4d"] < res_move["score_4d"] - 35.0



def test_t2v_condition_dependent_dino_gate() -> None:
    rub = _sample_rubric()
    rub["modality"] = "T2V"
    rub["motion"]["dino_gate"] = {
        "enabled": False,
        "policy": "none",
        "mode": "sqrt_multiplicative",
        "with_assets_enabled": True,
        "with_assets_policy": "supplied_assets_nn",
    }
    rub["motion"]["conditions"]["with_assets"] = rub["motion"]["conditions"]["without_assets"]
    probe = _make_probe(dx=2.0)
    wo = score_motion_from_probe(rub, "without_assets", probe, dino_score=64.0)
    wa = score_motion_from_probe(rub, "with_assets", probe, dino_score=64.0)
    assert math.isclose(wo["score_4d"], 100.0, abs_tol=1e-3), wo
    assert math.isclose(wa["score_4d"], 80.0, abs_tol=1e-3), wa
