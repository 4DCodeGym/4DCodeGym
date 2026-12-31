"""Unit tests for Prop Dynamics scoring engine and registry."""
from __future__ import annotations

from codegym.eval.rigid_physics.registry import SCENES, normalize_scene_id
from codegym.eval.rigid_physics.scoring import score_items_3tier


def test_registry_covers_s41_to_s50():
    assert len(SCENES) == 10
    for sid in range(41, 51):
        norm = normalize_scene_id(sid)
        assert norm == f"s{sid}"
        assert SCENES[norm]["scene_id"] == sid


def test_perfect_submission_achieves_100_and_penalties_deduct():
    perfect_items = [
        {"id": "s41_p01", "pass": 1, "measured": "roll_ratio=1.00"},
        {"id": "s41_p02", "pass": 1, "measured": "delta_z=2.0m"},
        {"id": "s41_r01", "pass": 1, "raw_score": 1.0, "measured": "score=1.000"},
        {"id": "s41_r02", "pass": 1, "raw_score": 1.0, "measured": "score=1.000"},
        {"id": "s41_r03", "pass": 1, "raw_score": 0.0, "measured": "dt=0.000"},
        {"id": "s41_r04", "pass": 1, "raw_score": 1.0, "measured": "coverage=1.000"},
        {"id": "s41_r05", "pass": 1, "raw_score": 1.0, "measured": "ZNCC=1.000"},
        {"id": "s41_r06", "pass": 1, "raw_score": 1.0, "measured": "score=1.000"},
        {"id": "s41_u06", "pass": 1, "measured": "hidden_force_fields=0, hidden_pushers=0"},
        {"id": "s41_u08", "pass": 1, "measured": "persist_clip_pairs=0, peak_clip_pairs=0"},
    ]
    res = score_items_3tier(perfect_items, condition="v2v-without_assets")
    assert res["score_100"] == 100.0
    assert res["physics_penalty"] == 0.0

    # Trigger hidden force-field cheat (_u06 -> -15.0)
    cheated = [dict(x) for x in perfect_items]
    cheated[8]["pass"] = 0
    cheated[8]["measured"] = "hidden_force_fields=1, hidden_pushers=0"
    res_cheat = score_items_3tier(cheated, condition="v2v-without_assets")
    assert res_cheat["physics_penalty"] == 15.0
    assert res_cheat["score_100"] == 85.0


def test_blend_probe_compiles_cleanly():
    import ast
    from codegym.paths import REPO_ROOT

    src = (REPO_ROOT / "codegym/eval/rigid_physics/blend_probe.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "evaluate_physics" in fns
    assert [a.arg for a in fns["evaluate_physics"].args.args] == ["scene_id", "sc", "track_data"]


def test_unknown_scene_id_error_message():
    import pytest
    from codegym.eval.rigid_physics.registry import normalize_scene_id

    with pytest.raises(ValueError, match="Unknown Prop Dynamics scene_id 's99'"):
        normalize_scene_id("s99")


def test_missing_video_raises(tmp_path):
    import pytest
    from codegym.eval.rigid_physics.runner import evaluate_rigid_submission

    dummy_blend = tmp_path / "submission.blend"
    dummy_blend.write_bytes(b"BLENDER")
    with pytest.raises(FileNotFoundError, match="Submission video not found"):
        evaluate_rigid_submission("45", dummy_blend, video_path=tmp_path / "missing.mp4")


def test_rigid_3d_entity_and_scene_scoring():
    from codegym.eval.rigid_physics.asset3d_eval import (
        score_entity_engineering_60,
        score_scene_engineering_60,
        evaluate_rigid_3d_assets,
    )
    from pathlib import Path

    raw_good = {
        "total_role_objs": 20,
        "spatial_support_ok": True,
        "role_stats": {
            "meshes": 20, "all_placeholder": False, "finite_ok": True,
            "individual_median_dim": 0.15, "dominant_cluster": {"count": 20, "mean_dim": 0.15},
            "placeholder_count": 0, "raw_polys": 4000, "degen_pct": 0.0, "dup_pct": 0.0,
            "max_single_polys": 200, "hard_surface_ratio": 1.0, "severe_overlap_pairs": 0,
            "uv_or_proc_ratio": 1.0, "missing_imgs": 0, "materials": 3, "shader_ratio": 1.0,
        },
        "scene_stats": {
            "meshes": 6, "all_placeholder": False, "finite_ok": True, "raw_polys": 4000,
            "degen_pct": 0.0, "dup_pct": 0.0, "uv_or_proc_ratio": 1.0, "missing_imgs": 0,
            "materials": 4, "shader_ratio": 1.0,
        },
        "lighting": {"has_any_lighting": True, "active_camera": "Camera"},
    }
    e_res = score_entity_engineering_60("s45", raw_good)
    s_res = score_scene_engineering_60(raw_good)
    assert e_res["eng_pct"] >= 95.0
    assert s_res["eng_pct"] >= 95.0

    # Placeholder cube gets 0.0
    raw_bad = {**raw_good, "role_stats": {**raw_good["role_stats"], "all_placeholder": True}}
    assert score_entity_engineering_60("s45", raw_bad)["eng_pct"] == 0.0

    # with_assets skips 3D asset evaluation cleanly
    wa = evaluate_rigid_3d_assets("45", Path("/nonexistent.blend"), condition="v2v-with_assets")
    assert wa["applicable"] is False
