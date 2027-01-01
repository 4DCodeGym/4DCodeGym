"""Tests for benchmark taxonomy integrity and task-level composite scoring."""
from __future__ import annotations

import json
import math

from codegym.eval.composite import compute_task_composite
from codegym.paths import TASKS_DIR


def test_taxonomy_50_scenes():
    tax = json.loads((TASKS_DIR / "taxonomy.json").read_text(encoding="utf-8"))
    assert len(tax) == 50
    cinema = [x for x in tax if x["track"] == "cinematic_4d"]
    rigid = [x for x in tax if x["track"] == "prop_dynamics"]
    assert len(cinema) == 40
    assert len(rigid) == 10
    for item in tax:
        assert item["conditions"] == ["without_assets", "with_assets"]
        assert int(item["shots"]) >= 1


def test_composite_weighting():
    c = compute_task_composite(80.0, 60.0, 50.0, None, has_3d=True, is_prop_dynamics=False)
    assert math.isclose(c, 0.40 * 80.0 + 0.30 * 60.0 + 0.30 * 50.0, abs_tol=1e-9)
    assert compute_task_composite(72.5, None, None, None, has_3d=False, is_prop_dynamics=False) == 72.5
    assert compute_task_composite(None, None, None, 91.0, has_3d=False, is_prop_dynamics=True) == 91.0
