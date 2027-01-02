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


def test_export_harbor_new_cc_by_mechanisms_51_52_both_conditions():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "harbor"
        dirs = export_harbor_tasks(
            out_dir=out,
            scene_ids=[51, 52],
            conditions=("without_assets", "with_assets"),
        )
        assert len(dirs) == 4
        expected = [
            "s51-v2v-without_assets",
            "s51-v2v-with_assets",
            "s52-v2v-without_assets",
            "s52-v2v-with_assets",
        ]
        ds_toml = (out / "dataset.toml").read_text(encoding="utf-8")
        for tid in expected:
            assert f'"{tid}"' in ds_toml
            tdir = out / tid
            assert (tdir / "task.toml").is_file()
            assert (tdir / "instruction.md").is_file()
            assert (tdir / "environment" / "Dockerfile").is_file()
            test_sh = (tdir / "tests" / "test.sh").read_text(encoding="utf-8")
            assert os.access(tdir / "tests" / "test.sh", os.X_OK)
            assert "score-physics" in test_sh
            cond = tid.split("-", 2)[2]
            assert f"--condition v2v-{cond}" in test_sh
