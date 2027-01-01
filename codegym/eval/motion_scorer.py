"""End-to-end 4D Motion evaluator from candidate .blend + .mp4 and scene rubric.json."""
from __future__ import annotations

import json
import math
from ..paths import resolve_blender_bin
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from codegym.eval.motion import score_motion
from codegym.eval.motion_physics import evaluate_physics
from codegym.eval.motion_video import analyze_video_shots, compute_dino_gate


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


def _vec_norm(v: list[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def _angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _ratio_score(obs: float, target: float, scale: float) -> float:
    if target <= 0.05 * max(scale, 0.2):
        # Stationary target: penalize spurious large drift
        return _clip01(math.exp(-max(0.0, obs - 0.15 * max(scale, 0.2)) / max(0.5 * scale, 0.3)))
    r = obs / max(target, 1e-6)
    if r <= 1.0:
        return _clip01(r)
    return _clip01(math.exp(-(r - 1.0) / 1.5))


def _az_pitch_deg(fwd: list[float]) -> tuple[float, float]:
    fx, fy, fz = float(fwd[0]), float(fwd[1]), float(fwd[2])
    horiz = math.hypot(fx, fy)
    return math.degrees(math.atan2(fx, fy)), math.degrees(math.atan2(fz, max(horiz, 1e-8)))


def _circ_mean_deg(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sum(math.sin(math.radians(v)) for v in vals)
    c = sum(math.cos(math.radians(v)) for v in vals)
    return math.degrees(math.atan2(s, c))


def _median(vals: list[float], default: float = 0.0) -> float:
    if not vals:
        return default
    sv = sorted(vals)
    n = len(sv)
    return sv[n // 2] if n % 2 == 1 else 0.5 * (sv[n // 2 - 1] + sv[n // 2])


def _frames_in_window(frames: list[dict[str, Any]], win: list[float]) -> list[dict[str, Any]]:
    t0, t1 = float(win[0]), float(win[1])
    sel = [fr for fr in frames if t0 - 1e-4 <= float(fr["t"]) <= t1 + 1e-4]
    return sel


def _joint_travel(fr_list: list[dict[str, Any]], role: str) -> float:
    prev: dict[str, tuple[float, float, float]] = {}
    travels: list[float] = []
    for fr in fr_list:
        sd = fr.get("subj", {}).get(role)
        if not sd or not sd.get("center"):
            continue
        c = sd["center"]
        jmap = sd.get("joints") or {}
        if not isinstance(jmap, dict):
            continue
        step_d = []
        for jn, jv in jmap.items():
            if isinstance(jv, (list, tuple)) and len(jv) >= 3:
                rel = (float(jv[0]) - c[0], float(jv[1]) - c[1], float(jv[2]) - c[2])
                if jn in prev:
                    step_d.append(_vec_norm([rel[k] - prev[jn][k] for k in range(3)]))
                prev[jn] = rel
        if step_d:
            travels.append(sum(step_d) / len(step_d))
    return float(sum(travels))


def _score_criterion(
    crit: dict[str, Any],
    probe: dict[str, Any],
    video_stats: dict[str, Any] | None,
) -> tuple[float, dict[str, Any]]:
    metric = crit["metric"]
    target = crit["target"]
    win = crit["window"]
    role = crit.get("role")
    seg = crit.get("segment")
    s_fr = _frames_in_window(probe.get("frames", []), win)
    dur = max(1e-3, float(win[1]) - float(win[0]))

    if metric == "role_displacement":
        r_fr = [fr for fr in s_fr if fr.get("subj", {}).get(role) and fr["subj"][role].get("center")]
        if len(r_fr) < 2:
            return 0.0, {"obs_disp_m": 0.0}
        cs = [fr["subj"][role]["center"] for fr in r_fr]
        dxyz = [cs[-1][k] - cs[0][k] for k in range(3)]
        disp = _vec_norm(dxyz)
        path = sum(_vec_norm([cs[i + 1][k] - cs[i][k] for k in range(3)]) for i in range(len(cs) - 1))
        dz = dxyz[2]
        sc = float(target["scale_m"])
        s_disp = _ratio_score(disp, float(target["disp_m"]), sc)
        s_path = _ratio_score(path, float(target["path_m"]), sc)
        s_dz = _clip01(math.exp(-abs(dz - float(target["dz_m"])) / max(0.5 * sc, 0.3)))
        r = 0.45 * s_disp + 0.35 * s_path + 0.20 * s_dz
        return round(_clip01(r), 5), {"obs_disp_m": round(disp, 4), "obs_path_m": round(path, 4), "obs_dz_m": round(dz, 4)}

    if metric == "role_articulation":
        r_fr = [fr for fr in s_fr if fr.get("subj", {}).get(role) and fr["subj"][role].get("center")]
        if len(r_fr) < 2:
            return 0.0, {"obs_joint_travel_m": 0.0}
        jt = _joint_travel(r_fr, role)
        r = _ratio_score(jt, float(target["joint_travel_m"]), float(target["scale_m"]))
        return round(_clip01(r), 5), {"obs_joint_travel_m": round(jt, 4)}

    if metric == "trajectory_direction":
        r_fr = [fr for fr in s_fr if fr.get("subj", {}).get(role) and fr["subj"][role].get("center")]
        if len(r_fr) < 2:
            return 0.0, {}
        cs = [fr["subj"][role]["center"] for fr in r_fr]
        dx, dy = cs[-1][0] - cs[0][0], cs[-1][1] - cs[0][1]
        horiz = math.hypot(dx, dy)
        step_ds = [_vec_norm([cs[i + 1][k] - cs[i][k] for k in range(3)]) for i in range(len(cs) - 1)]
        path = sum(step_ds)
        speed = path / dur
        sc = float(target["scale_m"])
        active = sum(1 for d in step_ds if d > 0.01 * max(sc, 0.3)) / max(1, len(step_ds))
        t_dir = target["dir_xy"]
        if _vec_norm(t_dir) > 0.5:
            if horiz > 1e-4:
                cos = (dx / horiz) * float(t_dir[0]) + (dy / horiz) * float(t_dir[1])
                s_dir = _clip01(0.5 * (cos + 1.0))
            else:
                s_dir = 0.0
        else:
            s_dir = _clip01(math.exp(-max(0.0, horiz - 0.25 * max(sc, 0.3)) / max(sc, 0.5)))
        s_spd = _ratio_score(speed, float(target["speed_mps"]), sc)
        s_act = _clip01(1.0 - abs(active - float(target["active_frac"])))
        r = 0.50 * s_dir + 0.30 * s_spd + 0.20 * s_act
        return round(_clip01(r), 5), {"obs_horiz_m": round(horiz, 4), "obs_speed_mps": round(speed, 4)}

    if metric == "pair_proximity":
        ra, rb = target["role_a"], target["role_b"]
        dists = []
        for fr in s_fr:
            sa, sb = fr.get("subj", {}).get(ra), fr.get("subj", {}).get(rb)
            if sa and sb and sa.get("center") and sb.get("center"):
                d = _vec_norm([sa["center"][k] - sb["center"][k] for k in range(3)])
                dists.append((d, float(fr["t"])))
        if not dists:
            return 0.0, {}
        min_d, min_t = min(dists, key=lambda x: x[0])
        mean_d = sum(x[0] for x in dists) / len(dists)
        sc = max(float(target["scale_m"]), 0.5)
        s_min = _clip01(math.exp(-abs(min_d - float(target["min_dist_m"])) / (1.0 * sc)))
        s_mean = _clip01(math.exp(-abs(mean_d - float(target["mean_dist_m"])) / (1.5 * sc)))
        s_t = _clip01(math.exp(-max(0.0, abs(min_t - float(target["min_t_s"])) - 0.5) / max(0.35 * dur, 1.0)))
        r = 0.50 * s_min + 0.25 * s_mean + 0.25 * s_t
        return round(_clip01(r), 5), {"obs_min_dist_m": round(min_d, 4), "obs_min_t_s": round(min_t, 3)}

    if metric == "presence_window":
        if not s_fr:
            return 0.0, {}
        vis_fr = [fr for fr in s_fr if fr.get("subj", {}).get(role) and fr["subj"][role].get("visible")]
        vis_ratio = len(vis_fr) / max(1, len(s_fr))
        t_vis = float(target["vis_ratio"])
        if t_vis < 0.05:
            r = _clip01(1.0 - vis_ratio)
        elif not vis_fr:
            r = 0.0
        else:
            o0, o1 = float(vis_fr[0]["t"]), float(vis_fr[-1]["t"])
            g0, g1 = float(target["present_start_s"]), float(target["present_end_s"])
            inter = max(0.0, min(o1, g1) - max(o0, g0))
            union = max(1e-4, max(o1, g1) - min(o0, g0))
            iou = inter / union
            s_vr = _clip01(1.0 - abs(vis_ratio - t_vis))
            r = 0.60 * iou + 0.40 * s_vr
        return round(_clip01(r), 5), {"obs_vis_ratio": round(vis_ratio, 4)}

    if metric == "role_blocking":
        r_fr = [fr for fr in s_fr if fr.get("subj", {}).get(role) and fr["subj"][role].get("center")]
        if not r_fr:
            return 0.0, {}
        dists, yaws = [], []
        for fr in r_fr:
            sd = fr["subj"][role]
            if fr.get("cam") and fr["cam"].get("loc"):
                dists.append(_vec_norm([sd["center"][k] - fr["cam"]["loc"][k] for k in range(3)]))
            if sd.get("facing_yaw_deg") is not None:
                yaws.append(float(sd["facing_yaw_deg"]))
        t_dist = float(target["cam_dist_m"])
        obs_d = _median(dists, t_dist)
        s_d = _clip01(math.exp(-abs(math.log(max(obs_d, 0.1) / max(t_dist, 0.1))) / 0.8))
        if target.get("facing_yaw_deg") is not None and yaws:
            obs_yaw = _circ_mean_deg(yaws)
            err = _angle_diff_deg(obs_yaw, float(target["facing_yaw_deg"]))
            s_y = _clip01(math.exp(-max(0.0, err - 15.0) / 60.0))
            r = 0.50 * s_d + 0.50 * s_y
        else:
            r = s_d
        return round(_clip01(r), 5), {"obs_cam_dist_m": round(obs_d, 3)}

    if metric == "camera_orientation":
        cam_fr = [fr["cam"] for fr in s_fr if fr.get("cam") and fr["cam"].get("fwd")]
        if not cam_fr:
            return 0.0, {}
        azs, pits = zip(*(_az_pitch_deg(c["fwd"]) for c in cam_fr))
        obs_az = _circ_mean_deg(list(azs))
        obs_pit = _median(list(pits))
        obs_foc = _median([float(c.get("focal", 35.0)) for c in cam_fr], 35.0)
        e_az = _angle_diff_deg(obs_az, float(target["az_deg"]))
        e_pit = abs(obs_pit - float(target["pitch_deg"]))
        s_az = _clip01(math.exp(-max(0.0, e_az - 10.0) / 55.0))
        s_pit = _clip01(math.exp(-max(0.0, e_pit - 5.0) / 25.0))
        s_foc = _clip01(math.exp(-abs(math.log(max(obs_foc, 5.0) / max(float(target["focal_mm"]), 5.0))) / 0.7))
        r = 0.50 * s_az + 0.30 * s_pit + 0.20 * s_foc
        return round(_clip01(r), 5), {"obs_az_deg": round(obs_az, 2), "obs_pitch_deg": round(obs_pit, 2)}

    if metric == "camera_motion":
        locs = [fr["cam"]["loc"] for fr in s_fr if fr.get("cam") and fr["cam"].get("loc")]
        if len(locs) < 2:
            return 0.0, {}
        dvec = [locs[-1][k] - locs[0][k] for k in range(3)]
        move = _vec_norm(dvec)
        path = sum(_vec_norm([locs[i + 1][k] - locs[i][k] for k in range(3)]) for i in range(len(locs) - 1))
        t_move = float(target["move_m"])
        t_path = float(target["path_m"])
        s_m = _ratio_score(move, t_move, 1.0)
        s_p = _ratio_score(path, t_path, 1.0)
        t_dir = target["move_dir"]
        if _vec_norm(t_dir) > 0.5:
            cos = sum((dvec[k] / max(move, 1e-6)) * float(t_dir[k]) for k in range(3)) if move > 1e-4 else -1.0
            s_d = _clip01(0.5 * (cos + 1.0))
            r = 0.40 * s_m + 0.25 * s_p + 0.35 * s_d
        else:
            r = 0.60 * s_m + 0.40 * s_p
        return round(_clip01(r), 5), {"obs_cam_move_m": round(move, 4)}

    if metric == "cut_alignment":
        truth = [float(x) for x in target["cuts_s"]]
        tol = float(target.get("tolerance_s", 0.25))
        cand_cuts = list(probe.get("cam_cuts_s", []))
        if not cand_cuts and video_stats:
            cand_cuts = list(video_stats.get("visual_cuts_s", []))
        if not truth:
            return 1.0, {"obs_cuts_s": cand_cuts}
        if not cand_cuts:
            return 0.0, {"obs_cuts_s": []}
        used = set()
        hits = 0
        for c in truth:
            avail = [(abs(x - c), i) for i, x in enumerate(cand_cuts) if i not in used]
            if avail and min(avail)[0] <= tol:
                used.add(min(avail)[1])
                hits += 1
        f1 = (2.0 * hits) / (len(truth) + len(cand_cuts))
        return round(_clip01(f1), 5), {"obs_cuts_s": cand_cuts, "hits": hits}

    if metric == "screen_framing":
        if not s_fr:
            return 0.0, {}
        vis_fr = [fr["subj"][role] for fr in s_fr if fr.get("subj", {}).get(role) and fr["subj"][role].get("visible")]
        vis_ratio = len(vis_fr) / max(1, len(s_fr))
        t_vr = float(target["vis_ratio"])
        if t_vr < 0.05:
            return round(_clip01(1.0 - vis_ratio), 5), {"obs_vis_ratio": round(vis_ratio, 4)}
        if not vis_fr:
            return 0.0, {"obs_vis_ratio": 0.0}
        screens = [sd["screen"] for sd in vis_fr if sd.get("screen")]
        phs = [float(sd["proj_h"]) for sd in vis_fr if sd.get("proj_h") is not None]
        cx = _median([p[0] for p in screens], 0.5)
        cy = _median([p[1] for p in screens], 0.5)
        ph = _median(phs, 0.3)
        pos_err = math.hypot(cx - float(target["cx"]), cy - float(target["cy"]))
        s_pos = _clip01(math.exp(-max(0.0, pos_err - 0.06) / 0.28))
        s_ph = _clip01(math.exp(-abs(math.log(max(ph, 0.02) / max(float(target["proj_h"]), 0.02))) / 0.65))
        s_vr = _clip01(1.0 - abs(vis_ratio - t_vr))
        r = 0.40 * s_pos + 0.35 * s_ph + 0.25 * s_vr
        return round(_clip01(r), 5), {"obs_cx": round(cx, 3), "obs_cy": round(cy, 3), "obs_proj_h": round(ph, 3)}

    if metric == "shot_illumination":
        if not video_stats or seg not in video_stats.get("shots", {}):
            return 0.0, {}
        st = video_stats["shots"][seg]
        s_luma = _clip01(1.0 - 1.5 * abs(st["luma_med"] - float(target["luma_med"])))
        s_std = _clip01(1.0 - 2.0 * abs(st["luma_std"] - float(target["luma_std"])))
        s_clip = _clip01(1.0 - max(0.0, st["clipped"] - 0.15))
        r = (0.50 * s_luma + 0.30 * s_std + 0.20 * s_clip) * (1.0 - st["flat"])
        return round(_clip01(r), 5), {"obs_luma_med": st["luma_med"], "obs_luma_std": st["luma_std"]}

    if metric == "render_stability":
        if not video_stats or seg not in video_stats.get("shots", {}):
            return 0.0, {}
        st = video_stats["shots"][seg]
        steady = (1.0 - st["flat"]) * math.exp(-max(0.0, st["flicker"] - 0.012) * 15.0 - 3.0 * st["spike"])
        act = min(1.0, st["active_ratio"] / max(float(target.get("min_active_ratio", 0.05)), 0.01))
        r = _clip01(steady * (0.5 + 0.5 * act))
        return round(r, 5), {"obs_flicker": st["flicker"], "obs_active_ratio": st["active_ratio"]}

    return 0.0, {}


def score_motion_from_probe(
    rubric: dict[str, Any],
    condition: str,
    probe: dict[str, Any],
    video_stats: dict[str, Any] | None = None,
    dino_score: float | None = None,
) -> dict[str, Any]:
    conds = rubric["motion"]["conditions"]
    cond_spec = conds.get(condition) or conds["without_assets"]
    criteria = cond_spec["criteria"]
    rows = []
    for c in criteria:
        rate, obs = _score_criterion(c, probe, video_stats)
        max_pts = float(c["max"])
        pts = round(max_pts * rate, 6)
        rows.append({
            "id": c["id"],
            "category": c["category"],
            "pillar": c["pillar"],
            "segment": c.get("segment"),
            "role": c.get("role"),
            "metric": c["metric"],
            "rate": rate,
            "points": pts,
            "max": max_pts,
            "observed": obs,
        })

    phys_res = evaluate_physics(probe, rubric)
    gate_cfg = rubric["motion"]["dino_gate"]
    gate_enabled = bool(gate_cfg.get("enabled")) or (
        condition == "with_assets" and bool(gate_cfg.get("with_assets_enabled"))
    )
    used_dino = dino_score if gate_enabled else None
    agg = score_motion(rows=rows, gross_physics_deduction=phys_res["gross"], dino_score=used_dino)

    return {
        "scene_id": rubric["scene_id"],
        "slug": rubric["slug"],
        "modality": rubric["modality"],
        "condition": condition,
        "score_4d": round(agg["motion"], 4),
        "summary": {
            "act_rate": round(agg["act_r"], 5),
            "stg_rate": round(agg["stg_r"], 5),
            "w_act": round(agg["w_act"], 5),
            "w_stg": round(agg["w_stg"], 5),
            "pos_gm": round(agg["pos_gm"], 4),
            "physics_gross": phys_res["gross"],
            "phys_factor": round(agg["phys_f"], 5),
            "vis_factor": round(agg["vis_f"], 5),
            "kin": round(agg["kin"], 4),
            "dino": round(used_dino, 4) if used_dino is not None else None,
        },
        "physics": phys_res,
        "criteria_count": len(rows),
        "rows": rows,
    }


def evaluate_motion_submission(
    rubric_path: Path,
    condition: str,
    blend_path: Path,
    video_path: Path | None = None,
    media_dir: Path | None = None,
    blender_bin: str | None = None,
    step: int = 2,
    dino_score: float | None = None,
    skip_dino: bool = False,
    dino_model: str = "vit_small_patch14_dinov2.lvd142m",
) -> dict[str, Any]:
    if not Path(blend_path).is_file():
        raise FileNotFoundError(f"Submission .blend not found: {blend_path}")
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
    blender = resolve_blender_bin(blender_bin)
    if not blender:
        raise RuntimeError("Blender executable not found on PATH or BLENDER_BIN; pass --blender")
    probe_script = Path(__file__).resolve().parents[1] / "probes/motion_probe.py"
    task_json_cand = rubric_path.resolve().parents[2] / "tasks" / rubric_path.resolve().parent.name / condition / "task.json"
    with tempfile.TemporaryDirectory(prefix="codegym_motion_") as tmp:
        probe_out = Path(tmp) / "probe.json"
        cmd = [
            blender, "-b", "--factory-startup", "--disable-autoexec", "--offline-mode",
            str(blend_path), "--python-exit-code", "9", "-P", str(probe_script), "--",
            "--rubric", str(rubric_path), "--condition", condition,
            "--step", str(step), "--out", str(probe_out),
        ]
        if task_json_cand.is_file():
            cmd.extend(["--task-json", str(task_json_cand)])
        proc = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        if proc.returncode != 0 or not probe_out.is_file():
            tail = (proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"Blender motion probe failed (rc={proc.returncode}): {tail}")
        probe = json.loads(probe_out.read_text(encoding="utf-8"))

    video_stats = None
    if video_path is not None and video_path.is_file():
        video_stats = analyze_video_shots(video_path, rubric.get("shots", []), float(rubric.get("fps", 24)))

    gate_cfg = rubric["motion"]["dino_gate"]
    gate_enabled = bool(gate_cfg.get("enabled")) or (
        condition == "with_assets" and bool(gate_cfg.get("with_assets_enabled"))
    )
    final_dino = dino_score
    if gate_enabled and final_dino is None and not skip_dino:
        if video_path is None or not video_path.is_file():
            raise ValueError("This condition requires --video for the DINOv2 visual gate (or pass --dino-score)")
        final_dino = compute_dino_gate(video_path, rubric, media_dir, condition=condition, model_name=dino_model)

    return score_motion_from_probe(rubric, condition, probe, video_stats=video_stats, dino_score=final_dino)
