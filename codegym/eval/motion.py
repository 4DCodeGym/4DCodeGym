"""4D Motion scoring: non-compensatory two-pillar geometric mean with proportional physics decay and visual gate."""
from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

ACTION_CORE_CATEGORIES = frozenset(("completion", "tracking", "interaction", "timing"))


def _iter_rule_triples(
    rows: Sequence[Union[Mapping[str, object], Tuple[str, float, float], Sequence[object]]]
) -> Iterable[Tuple[str, float, float]]:
    for r in rows:
        if isinstance(r, Mapping):
            yield str(r["category"]), float(r["points"]), float(r["max"])
        else:
            yield str(r[0]), float(r[1]), float(r[2])


def score_motion(
    rows: Sequence[Union[Mapping[str, object], Sequence[object]]],
    gross_physics_deduction: float,
    dino_score: Optional[float] = None,
) -> Dict[str, float]:
    """Compute 4D Motion score and breakdown in [0, 100].

    Formula:
      - S_pos  = 100 * (R_act ** w_act) * (R_stg ** w_stg)
      - F_phys = max(0, 1 - gross_physics_deduction / 100)
      - F_vis  = sqrt(clip(dino_score, 0, 100) / 100) if dino_score is not None else 1.0
      - S_4D   = S_pos * F_phys * F_vis
    """
    act_p = 0.0
    act_m = 0.0
    stg_p = 0.0
    stg_m = 0.0

    for cat, pts, mx in _iter_rule_triples(rows):
        if cat == "physics":
            continue
        if cat in ACTION_CORE_CATEGORIES:
            act_p += pts
            act_m += mx
        else:
            stg_p += pts
            stg_m += mx

    tot_m = act_m + stg_m
    if tot_m <= 0.0:
        return dict(
            act_r=0.0, stg_r=0.0, w_act=0.0, w_stg=0.0,
            pos_gm=0.0, phys_f=0.0, vis_f=0.0, kin=0.0, motion=0.0,
        )

    w_act = act_m / tot_m
    w_stg = stg_m / tot_m
    act_r = min(1.0, max(0.0, act_p / act_m)) if act_m > 0.0 else 1.0
    stg_r = min(1.0, max(0.0, stg_p / stg_m)) if stg_m > 0.0 else 1.0

    if act_m > 0.0 and stg_m > 0.0:
        pos_gm = 100.0 * (act_r ** w_act) * (stg_r ** w_stg) if (act_r > 0.0 and stg_r > 0.0) else 0.0
    elif act_m > 0.0:
        pos_gm = 100.0 * act_r
    else:
        pos_gm = 100.0 * stg_r

    phys_f = max(0.0, 1.0 - max(0.0, float(gross_physics_deduction)) / 100.0)
    kin = pos_gm * phys_f

    if dino_score is None:
        vis_f = 1.0
    else:
        d = min(100.0, max(0.0, float(dino_score)))
        vis_f = math.sqrt(d / 100.0)

    mot = kin * vis_f

    return dict(
        act_r=act_r,
        stg_r=stg_r,
        w_act=w_act,
        w_stg=w_stg,
        pos_gm=pos_gm,
        phys_f=phys_f,
        vis_f=vis_f,
        kin=kin,
        motion=mot,
    )
