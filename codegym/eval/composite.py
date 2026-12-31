"""Task-level composite score calculation."""
from __future__ import annotations

from typing import Optional


def compute_task_composite(
    motion: Optional[float],
    role_total: Optional[float],
    scene_total: Optional[float],
    prop_dynamics: Optional[float],
    has_3d: bool,
    is_prop_dynamics: bool,
) -> float:
    """Compute a single task condition composite score in [0, 100].

    - Prop Dynamics (#41-#50): prop_dynamics score (100%).
    - Cinema without assets (with 3D evaluation): 0.40 * motion + 0.30 * role + 0.30 * scene.
    - Cinema with assets or motion-only (#40): motion score (100%).
    """
    if is_prop_dynamics:
        assert prop_dynamics is not None
        return float(prop_dynamics)
    assert motion is not None
    if has_3d:
        assert role_total is not None and scene_total is not None
        return 0.40 * float(motion) + 0.30 * float(role_total) + 0.30 * float(scene_total)
    return float(motion)
