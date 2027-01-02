"""Tests for benchmark taxonomy integrity and task-level composite scoring."""
from __future__ import annotations

import json
import math

from codegym.eval.composite import compute_task_composite
from codegym.paths import TASKS_DIR


def test_taxonomy_52_scenes():
    tax = json.loads((TASKS_DIR / "taxonomy.json").read_text(encoding="utf-8"))
    assert len(tax) == 52
    cinema = [x for x in tax if x["track"] == "cinematic_4d"]
    rigid = [x for x in tax if x["track"] == "prop_dynamics"]
    assert len(cinema) == 40
    assert len(rigid) == 12
    assert [int(x["scene_id"]) for x in tax] == list(range(1, 53))
    for item in tax:
        assert item["conditions"] == ["without_assets", "with_assets"]
        assert int(item["shots"]) >= 1
    cc_by_mechanisms = [x for x in rigid if int(x["scene_id"]) in (51, 52)]
    assert len(cc_by_mechanisms) == 2
    for item in cc_by_mechanisms:
        assert item["asset_license"] == "CC-BY-4.0"
        assert item["modality"] == "V2V"
        assert item["action_class"] == "Contraptions"


def test_composite_weighting():
    c = compute_task_composite(80.0, 60.0, 50.0, None, has_3d=True, is_prop_dynamics=False)
    assert math.isclose(c, 0.40 * 80.0 + 0.30 * 60.0 + 0.30 * 50.0, abs_tol=1e-9)
    assert compute_task_composite(72.5, None, None, None, has_3d=False, is_prop_dynamics=False) == 72.5
    assert compute_task_composite(None, None, None, 91.0, has_3d=False, is_prop_dynamics=True) == 91.0
