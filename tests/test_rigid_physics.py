"""Unit tests for Prop Dynamics scoring engine, registry (#41-#52), and macOS native build."""
from __future__ import annotations

from pathlib import Path

from codegym.eval.rigid_physics.registry import SCENES, normalize_scene_id
from codegym.eval.rigid_physics.scoring import score_items_3tier


def test_registry_covers_s41_to_s52():
    assert len(SCENES) == 12
    for sid in range(41, 53):
        norm = normalize_scene_id(sid)
        assert norm == f"s{sid}"
        assert SCENES[norm]["scene_id"] == sid
    assert SCENES["s51"]["physics_family"] == "escapement_chime"
    assert SCENES["s52"]["physics_family"] == "drawbridge_relay"


def test_perfect_submission_achieves_100_and_penalties_deduct():
    perfect_items = [
        {"id": "s51_p01", "pass": 1, "measured": "pend_reversals=10, pallet_reversals=10, peak_omega=2.10rad/s"},
        {"id": "s51_p02", "pass": 1, "measured": "net_advance_deg=144.0deg, reverse_pct=4%, step_crest=2.10x"},
        {"id": "s51_p03", "pass": 1, "measured": "release_t=3.20s, delta_z=0.45m, roll_ratio=1.02"},
        {"id": "s51_p04", "pass": 1, "measured": "min_dist_m=0.085m, bell_omega_pre=0.00 -> post=1.80rad/s"},
        {"id": "s51_r01", "pass": 1, "raw_score": 1.0, "measured": "score=1.000"},
        {"id": "s51_r02", "pass": 1, "raw_score": 1.0, "measured": "score=1.000"},
        {"id": "s51_r03", "pass": 1, "raw_score": 0.0, "measured": "dt=0.000"},
        {"id": "s51_r04", "pass": 1, "raw_score": 1.0, "measured": "coverage=1.000"},
        {"id": "s51_r05", "pass": 1, "raw_score": 1.0, "measured": "ZNCC=1.000"},
        {"id": "s51_r06", "pass": 1, "raw_score": 1.0, "measured": "score=1.000"},
        {"id": "s51_u04", "pass": 1, "measured": "hero=Striker (path_m=1.40m, peak_omega=18.0rad/s)"},
        {"id": "s51_u06", "pass": 1, "measured": "hidden_force_fields=0, hidden_pushers=0"},
        {"id": "s51_u08", "pass": 1, "measured": "persist_clip_pairs=0, peak_clip_pairs=0"},
        {"id": "s51_u09", "pass": 1, "measured": "signed_roll cos=+0.98, reverse_pct=0%, zero_spin_pct=0%"},
        {"id": "s51_u11", "pass": 1, "measured": "all 3 impacts satisfy contact-before-motion"},
    ]
    res = score_items_3tier(perfect_items, condition="v2v-without_assets")
    assert res["score_100"] == 100.0
    assert res["physics_penalty"] == 0.0

    # Negative control 1: Static mesh (_u04 -> -15.0)
    nc_static = [dict(x) for x in perfect_items]
    nc_static[10] = {"id": "s51_u04", "pass": 0, "measured": "no_dynamic_body"}
    res_static = score_items_3tier(nc_static, condition="v2v-without_assets")
    assert res_static["penalty_breakdown"]["u04"] == 15.0
    assert res_static["score_100"] == 85.0

    # Negative control 2: Hidden force-field cheat (_u06 -> -15.0)
    nc_cheat = [dict(x) for x in perfect_items]
    nc_cheat[11] = {"id": "s51_u06", "pass": 0, "measured": "hidden_force_fields=1, hidden_pushers=0"}
    res_cheat = score_items_3tier(nc_cheat, condition="v2v-without_assets")
    assert res_cheat["penalty_breakdown"]["u06"] == 15.0
    assert res_cheat["score_100"] == 85.0

    # Negative control 3: Severe interpenetration (_u08 -> -12.0)
    nc_clip = [dict(x) for x in perfect_items]
    nc_clip[12] = {"id": "s51_u08", "pass": 0, "raw_score": 18.0, "measured": "persist_clip_pairs=14, peak_clip_pairs=8"}
    res_clip = score_items_3tier(nc_clip, condition="v2v-without_assets")
    assert res_clip["penalty_breakdown"]["u08"] == 12.0

    # Negative control 4: Reversed rolling spin (_u09 -> -10.0)
    nc_spin = [dict(x) for x in perfect_items]
    nc_spin[13] = {"id": "s51_u09", "pass": 0, "measured": "signed_roll cos=-0.85, reverse_pct=92%, zero_spin_pct=0%"}
    res_spin = score_items_3tier(nc_spin, condition="v2v-without_assets")
    assert res_spin["penalty_breakdown"]["u09"] == 10.0

    # Negative control 5: Premature motion before contact (_u11 -> -8.0)
    nc_prem = [dict(x) for x in perfect_items]
    nc_prem[14] = {"id": "s51_u11", "pass": 0, "raw_score": 4.0, "measured": "premature=3/3 (max_gap_ratio=5.20x)"}
    res_prem = score_items_3tier(nc_prem, condition="v2v-without_assets")
    assert res_prem["penalty_breakdown"]["u11"] == 8.0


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

    with pytest.raises(ValueError, match="Unknown Prop Dynamics scene_id 's99'"):
        normalize_scene_id("s99")


def test_missing_video_raises(tmp_path):
    import pytest
    from codegym.eval.rigid_physics.runner import evaluate_rigid_submission

    dummy_blend = tmp_path / "submission.blend"
    dummy_blend.write_bytes(b"BLENDER")
    with pytest.raises(FileNotFoundError, match="Submission video not found"):
        evaluate_rigid_submission("51", dummy_blend, video_path=tmp_path / "missing.mp4")


def test_rigid_3d_entity_and_scene_scoring_s51_s52():
    from codegym.eval.rigid_physics.asset3d_eval import (
        RIGID_ENTITY_SPECS,
        evaluate_rigid_3d_assets,
        score_entity_engineering_60,
        score_scene_engineering_60,
    )

    assert RIGID_ENTITY_SPECS["s51"]["min_parts"] == 6
    assert RIGID_ENTITY_SPECS["s52"]["min_parts"] == 7

    raw_good = {
        "total_role_objs": 8,
        "spatial_support_ok": True,
        "role_stats": {
            "meshes": 8, "all_placeholder": False, "finite_ok": True,
            "individual_median_dim": 0.16, "dominant_cluster": {"count": 3, "mean_dim": 0.16},
            "placeholder_count": 0, "raw_polys": 6400, "degen_pct": 0.0, "dup_pct": 0.0,
            "max_single_polys": 1200, "hard_surface_ratio": 1.0, "severe_overlap_pairs": 0,
            "uv_or_proc_ratio": 1.0, "missing_imgs": 0, "materials": 4, "shader_ratio": 1.0,
        },
        "scene_stats": {
            "meshes": 8, "all_placeholder": False, "finite_ok": True, "raw_polys": 5200,
            "degen_pct": 0.0, "dup_pct": 0.0, "uv_or_proc_ratio": 1.0, "missing_imgs": 0,
            "materials": 5, "shader_ratio": 1.0,
        },
        "lighting": {"has_any_lighting": True, "active_camera": "Camera"},
    }
    for sid in ("s45", "s51", "s52"):
        e_res = score_entity_engineering_60(sid, raw_good if sid != "s45" else {**raw_good, "total_role_objs": 20})
        assert e_res["eng_pct"] >= 95.0
    s_res = score_scene_engineering_60(raw_good)
    assert s_res["eng_pct"] >= 95.0

    # Placeholder cube gets 0.0
    raw_bad = {**raw_good, "role_stats": {**raw_good["role_stats"], "all_placeholder": True}}
    assert score_entity_engineering_60("s51", raw_bad)["eng_pct"] == 0.0

    # with_assets skips 3D asset evaluation cleanly
    wa = evaluate_rigid_3d_assets("52", Path("/nonexistent.blend"), condition="v2v-with_assets")
    assert wa["applicable"] is False


def test_native_build_env_resolves_cleanly(monkeypatch):
    from codegym.native_libs import build_native, resolve_native_build_env

    monkeypatch.delenv("SDKROOT", raising=False)
    env = resolve_native_build_env({})
    assert isinstance(env, dict)
    libs = build_native(force=True)
    assert set(libs.keys()) == {"mesh_probe.so", "normal_curvature.so", "scene_frustum_rast.so"}
