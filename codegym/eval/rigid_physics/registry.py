"""Scene registry for Prop Dynamics & Chained Rigid-Body evaluation (scenes #41-#52)."""
from __future__ import annotations

from typing import Dict, Any

SCENES: Dict[str, Dict[str, Any]] = {
    "s41": {
        "scene_id": 41,
        "code": "#41",
        "category": "Rigid-Body Dynamics",
        "title": "Downhill bounce",
        "expected_collections": {
            "hero_ball": ["ROLE_ball", "PROP_basketball"],
            "secondary": ["PROP_loose_stones"],
            "scene": ["SCENE_cabin_terrain", "SCENE_support"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": False,
        "physics_family": "bounce_roll_impact",
    },
    "s42": {
        "scene_id": 42,
        "code": "#42",
        "category": "Rigid-Body Dynamics",
        "title": "Steel ball collisions",
        "expected_collections": {
            "balls": ["ROLE_beads", "PROP_steel_balls"],
            "yoke": ["PROP_release_yoke"],
            "scene": ["SCENE_cross_tray"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": True,
        "physics_family": "multi_ball_groove",
    },
    "s43": {
        "scene_id": 43,
        "code": "#43",
        "category": "Rigid-Body Dynamics",
        "title": "Bowling strike",
        "expected_collections": {
            "hero_ball": ["ROLE_ball", "PROP_bowling_ball"],
            "pins": ["ROLE_pins", "PROP_bowling_pins"],
            "scene": ["SCENE_bowling_lane"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": False,
        "physics_family": "bowling_cascade",
    },
    "s44": {
        "scene_id": 44,
        "code": "#44",
        "category": "Rigid-Body Dynamics",
        "title": "Glass fracture",
        "expected_collections": {
            "projectile": ["ROLE_bottle", "PROP_bottle"],
            "shards": ["ROLE_glass", "PROP_glass_shards"],
            "scene": ["SCENE_glass_facade"],
        },
        "speed_ramp": True,
        "allow_initial_kinematic": True,
        "spec_duration_s": 12.96,
        "physics_family": "fracture_speedramp",
    },
    "s45": {
        "scene_id": 45,
        "code": "#45",
        "category": "Rigid-Body Dynamics",
        "title": "Tower collapse",
        "expected_collections": {
            "projectile": ["ROLE_ball", "PROP_impact_ball"],
            "tower": ["ROLE_tower", "PROP_plank_tower"],
            "scene": ["SCENE_floor_studio"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": True,
        "physics_family": "tower_collapse",
    },
    "s46": {
        "scene_id": 46,
        "code": "#46",
        "category": "Chained Physics Mechanisms",
        "title": "Domino effect",
        "expected_collections": {
            "domino_line": ["ROLE_line", "PROP_lipsticks_table"],
            "edge_item": ["ROLE_last", "PROP_lipstick_edge"],
            "scene": ["SCENE_table_edge"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": True,
        "physics_family": "domino_edge_drop",
    },
    "s47": {
        "scene_id": 47,
        "code": "#47",
        "category": "Chained Physics Mechanisms",
        "title": "Marble run",
        "expected_collections": {
            "marbles": ["ROLE_marbles", "PROP_marbles"],
            "paddle": ["ROLE_arm", "PROP_paddle_shaft"],
            "bowl": ["PROP_brass_bowl"],
            "scene": ["SCENE_marble_apparatus"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": True,
        "physics_family": "marble_track",
    },
    "s48": {
        "scene_id": 48,
        "code": "#48",
        "category": "Chained Physics Mechanisms",
        "title": "Newton\x27s cradle",
        "expected_collections": {
            "left_ball": ["ROLE_left", "PROP_ball_left"],
            "right_ball": ["ROLE_right", "PROP_ball_right"],
            "mid_balls": ["PROP_mid_balls"],
            "wires": ["PROP_wires"],
            "scene": ["SCENE_cradle_frame"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": False,
        "physics_family": "newtons_cradle",
    },
    "s49": {
        "scene_id": 49,
        "code": "#49",
        "category": "Chained Physics Mechanisms",
        "title": "Counterweight launch",
        "expected_collections": {
            "boulder": ["ROLE_stone", "PROP_boulder"],
            "launcher": ["ROLE_launcher", "PROP_trebuchet_arm"],
            "counterweight": ["PROP_counterweight"],
            "scene": ["SCENE_siege_camp"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": True,
        "physics_family": "trebuchet_ballistic",
    },
    "s50": {
        "scene_id": 50,
        "code": "#50",
        "category": "Chained Physics Mechanisms",
        "title": "Chain reaction",
        "expected_collections": {
            "dominoes": ["ROLE_row", "PROP_dominoes"],
            "transfer_ball": ["ROLE_second", "PROP_transfer_ball"],
            "seesaw": ["ROLE_lever", "PROP_seesaw"],
            "launch_ball": ["ROLE_first", "PROP_launch_ball"],
            "scene": ["SCENE_atelier_track"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": False,
        "physics_family": "rube_goldberg",
    },
    "s51": {
        "scene_id": 51,
        "code": "#51",
        "category": "Chained Physics Mechanisms",
        "title": "Anchor escapement & cam chime release",
        "expected_collections": {
            "pendulum": ["ROLE_pendulum", "PROP_pendulum"],
            "pallet": ["ROLE_pallet", "PROP_anchor_pallet"],
            "escape_wheel": ["ROLE_escape_wheel", "PROP_escape_wheel"],
            "latch": ["ROLE_latch", "PROP_release_latch"],
            "striker": ["ROLE_striker", "PROP_striker_ball"],
            "bell": ["ROLE_bell", "PROP_chime_bell"],
            "scene": ["SCENE_clockwork_atelier"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": False,
        "spec_duration_s": 10.0,
        "physics_family": "escapement_chime",
    },
    "s52": {
        "scene_id": 52,
        "code": "#52",
        "category": "Chained Physics Mechanisms",
        "title": "Counterweight drawbridge & dual-ball momentum relay",
        "expected_collections": {
            "driver_ball": ["ROLE_driver_ball", "PROP_driver_ball"],
            "bucket": ["ROLE_bucket", "PROP_counterweight_bucket"],
            "drawbridge": ["ROLE_drawbridge", "PROP_drawbridge_leaf"],
            "relay_ball": ["ROLE_relay_ball", "PROP_relay_ball"],
            "pins": ["ROLE_pins", "PROP_target_pins"],
            "scene": ["SCENE_trestle_workshop"],
        },
        "speed_ramp": False,
        "allow_initial_kinematic": False,
        "spec_duration_s": 12.0,
        "physics_family": "drawbridge_relay",
    },
}


def normalize_scene_id(raw: object) -> str:
    s = str(raw).strip().lower().lstrip("#")
    if s.startswith("scene_"):
        s = s[6:]
    if s.isdigit():
        s = f"s{int(s)}"
    if s not in SCENES:
        supported = ", ".join(SCENES.keys())
        raise ValueError(f"Unknown Prop Dynamics scene_id '{raw}'. Supported: {supported}")
    return s
