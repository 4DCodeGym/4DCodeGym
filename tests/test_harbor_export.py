"""Tests for Harbor (schema_version 1.4) task export."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from harness.harbor_export import export_harbor_tasks


def test_export_harbor_cinema_and_prop_dynamics():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "harbor"
        dirs = export_harbor_tasks(out_dir=out, scene_ids=[3, 45])
        assert len(dirs) == 2
        assert (out / "dataset.toml").is_file()

        cinema_dir = out / "s03-t2v-without_assets"
        assert (cinema_dir / "task.toml").is_file()
        assert (cinema_dir / "instruction.md").is_file()
        assert (cinema_dir / "environment" / "Dockerfile").is_file()
        assert (cinema_dir / "tests" / "test.sh").is_file()

        toml_txt = (cinema_dir / "task.toml").read_text(encoding="utf-8")
        assert 'schema_version = "1.4"' in toml_txt
        assert 'task_id = "s03-t2v-without_assets"' in toml_txt
        assert "allow_internet = false" in toml_txt
        assert "timeout_sec = 18000.0" in toml_txt
        assert "cpus = 16" in toml_txt
        assert "memory_mb = 65536" in toml_txt

        test_sh = (cinema_dir / "tests" / "test.sh").read_text(encoding="utf-8")
        assert "score-motion" in test_sh
        assert "/logs/verifier/reward.txt" in test_sh
        assert os.access(cinema_dir / "tests" / "test.sh", os.X_OK)

        rigid_dir = out / "s45-v2v-without_assets"
        rigid_sh = (rigid_dir / "tests" / "test.sh").read_text(encoding="utf-8")
        assert "score-physics" in rigid_sh
        assert "--ref-video" in rigid_sh
        assert "v2v-without_assets" in rigid_sh


def test_harbor_test_sh_offline_and_fail_safe():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "harbor"
        export_harbor_tasks(out_dir=out, scene_ids=[15])
        test_sh = (out / "s15-s2v-without_assets" / "tests" / "test.sh").read_text(encoding="utf-8")
        assert "check-submission failed" in test_sh
        assert "--skip-dino" in test_sh
        df = (out / "s15-s2v-without_assets" / "environment" / "Dockerfile").read_text(encoding="utf-8")
        assert "chown 0:0 /task" in df


def test_harbor_with_assets_stages_scene_blend_into_workspace():
    with tempfile.TemporaryDirectory() as tmp:
        ds = Path(tmp) / "ds"
        cond_dir = ds / "tasks" / "scene_03_stealth_and_evasion" / "with_assets"
        cond_dir.mkdir(parents=True)
        (cond_dir / "TASK.md").write_text("# Task\nUse /workspace/scene.blend", encoding="utf-8")
        (cond_dir / "task.json").write_text("{}", encoding="utf-8")
        (cond_dir / "scene.blend").write_bytes(b"BLENDER-dummy")
        out = Path(tmp) / "harbor"
        export_harbor_tasks(out_dir=out, scene_ids=[3], conditions=["with_assets"], dataset_dir=ds)
        tdir = out / "s03-t2v-with_assets"
        assert (tdir / "environment" / "workspace_inputs" / "scene.blend").is_file()
        assert not (tdir / "environment" / "task_inputs" / "scene.blend").exists()
        df = (tdir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        assert "COPY --chown=10001:10001 workspace_inputs/ /workspace/" in df
