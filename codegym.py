#!/usr/bin/env python3
"""4DCodeGym Command-Line Interface."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codegym import __version__
from codegym.checker.submission import check_submission
from codegym.eval.rigid_physics.runner import evaluate_rigid_submission
from codegym.native_libs import LIB_NAMES, build_native
from codegym.paths import NATIVE_DIR, TASKS_DIR, resolve_blender_bin


def _load_taxonomy() -> list[dict]:
    return json.loads((TASKS_DIR / "taxonomy.json").read_text(encoding="utf-8"))


def cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"4DCodeGym v{__version__} -- Environment & Integrity Doctor")
    print("=" * 60)
    ok = True

    print(f"  Python      : {sys.version.split()[0]}")
    for tool in ("g++", "make", "ffmpeg", "ffprobe"):
        loc = shutil.which(tool)
        print(f"  {tool:<12}: {loc or 'MISSING'}")
        if tool in ("g++", "make") and not loc:
            ok = False

    bbin = resolve_blender_bin()
    print(f"  blender     : {bbin or 'NOT FOUND (required only for live .blend probes)'}")

    for lib in LIB_NAMES:
        p = NATIVE_DIR / lib
        status = "READY" if p.exists() else "NOT BUILT (run: python codegym.py build-native)"
        print(f"  native/{lib:<22}: {status}")

    tax_p = TASKS_DIR / "taxonomy.json"
    if tax_p.exists():
        tax = _load_taxonomy()
        print(f"  tasks       : {len(tax)} scenes indexed in tasks/taxonomy.json")
    else:
        print("  tasks       : MISSING")
        ok = False

    return 0 if ok else 1


def cmd_build_native(args: argparse.Namespace) -> int:
    libs = build_native(force=args.force)
    for name, path in libs.items():
        print(f"  Built {name}: {path} ({path.stat().st_size:,} bytes)")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    tax = _load_taxonomy()
    rows = []
    for item in tax:
        if args.mode and item["modality"].lower() != args.mode.lower():
            continue
        if args.track and item["track"] != args.track:
            continue
        if args.domain and item["domain"].lower() != args.domain.lower():
            continue
        rows.append(item)

    print(f"{'ID':>3}  {'Mode':<4}  {'Track':<13}  {'Domain':<13}  {'ECS':<7}  {'Frames':>6}  {'Title'}")
    print("-" * 82)
    for r in rows:
        c = r["complexity"]
        ecs = f"E{c['event']}C{c['camera']}S{c['shots']}"
        print(f"{r['scene_id']:>3}  {r['modality']:<4}  {r['track']:<13}  {r['domain']:<13}  {ecs:<7}  {r['frames']:>6}  {r['title']}")
    print(f"\nTotal: {len(rows)} scenes")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    sid = int(str(args.scene_id).lstrip("#sS"))
    meta = next((x for x in _load_taxonomy() if int(x["scene_id"]) == sid), None)
    if meta is None:
        print(f"Scene #{sid} not found.", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    c = meta["complexity"]
    print(f"=== Scene #{meta['scene_id']:02d}: {meta['title']} ({meta['slug']}) ===")
    print(f"Modality   : {meta['modality']} | Track: {meta['track']} | Domain: {meta['domain']} ({meta['action_class']})")
    print(f"Complexity : E{c['event']} C{c['camera']} S{c['shots']} | Shots: {meta['shots']} | {meta['frames']} frames @ {meta['fps']} fps ({meta['duration_s']}s)")
    print(f"Conditions : {', '.join(meta['conditions'])}")
    print(f"Brief      : {meta['brief']}")

    prompt_p = Path(args.dataset_dir) / "tasks" / meta["slug"] / args.condition / "TASK.md"
    if prompt_p.exists():
        print(f"\n--- Full Prompt ({prompt_p}) ---")
        print(prompt_p.read_text(encoding="utf-8"))
    else:
        print(f"\nFull prompt, rubric, and media inputs are hosted on Hugging Face.")
        print(f"Download via: python scripts/fetch_dataset.py --scene {sid}")
    return 0


def cmd_check_submission(args: argparse.Namespace) -> int:
    exp_frames, exp_fps = args.frames, args.fps
    exp_w, exp_h = None, None
    if args.scene is not None:
        sid = int(str(args.scene).lstrip("#sS"))
        meta = next((x for x in _load_taxonomy() if int(x["scene_id"]) == sid), None)
        if meta is not None:
            exp_frames = exp_frames or meta["frames"]
            exp_fps = exp_fps or meta["fps"]
            if isinstance(meta.get("resolution"), list) and len(meta["resolution"]) == 2:
                exp_w, exp_h = int(meta["resolution"][0]), int(meta["resolution"][1])

    res = check_submission(
        blend_path=Path(args.blend),
        video_path=Path(args.video) if args.video else None,
        expected_frames=exp_frames,
        expected_fps=exp_fps,
        expected_width=exp_w,
        expected_height=exp_h,
        blender_bin=args.blender,
        with_3d=not getattr(args, "no_3d", False),
    )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def cmd_score_physics(args: argparse.Namespace) -> int:
    res = evaluate_rigid_submission(
        scene_id=args.scene,
        blend_path=Path(args.blend),
        video_path=Path(args.video) if args.video else None,
        ref_video_path=Path(args.ref_video) if args.ref_video else None,
        condition=args.condition,
        blender_bin=args.blender,
        with_3d=not getattr(args, "no_3d", False),
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Saved physics evaluation report to {args.out}")
    print(f"Scene {res['scene']} ({res['title']}) [{res['condition']}]: score_100 = {res['score_100']:.2f}")
    print(f"  Pillars : {res['scoring']['pillars']}")
    print(f"  Penalty : -{res['scoring']['physics_penalty']:.2f} {res['scoring']['penalty_breakdown']}")
    return 0


def cmd_score_motion(args: argparse.Namespace) -> int:
    from codegym.eval.motion_scorer import evaluate_motion_submission

    sid = int(str(args.scene).lstrip("#sS"))
    meta = next((x for x in _load_taxonomy() if int(x["scene_id"]) == sid), None)
    if meta is None:
        print(f"Scene #{sid} not found.", file=sys.stderr)
        return 1
    if meta["track"] != "cinematic_4d":
        print(f"Scene #{sid} is in track {meta['track']}; use score-physics for Prop Dynamics scenes.", file=sys.stderr)
        return 1
    ds = Path(args.dataset_dir)
    rubric_p = ds / "rubrics" / meta["slug"] / "rubric.json"
    if not rubric_p.is_file():
        print(f"Rubric not found: {rubric_p}. Run scripts/fetch_dataset.py first.", file=sys.stderr)
        return 1
    media_dir = ds / "tasks" / meta["slug"] / "media"
    res = evaluate_motion_submission(
        rubric_path=rubric_p,
        condition=args.condition,
        blend_path=Path(args.blend),
        video_path=Path(args.video) if args.video else None,
        media_dir=media_dir if media_dir.is_dir() else None,
        blender_bin=args.blender,
        step=args.step,
        dino_score=args.dino_score,
        skip_dino=args.skip_dino,
        dino_model=args.dino_model,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    return 0


def cmd_score_3d(args: argparse.Namespace) -> int:
    from codegym.eval.asset3d import evaluate_3d_from_probes
    from codegym.eval.vlm_rubric import (
        CHARACTER_VISUAL_RUBRIC,
        SCENE_VISUAL_RUBRIC,
        call_two_stage_vlm_judge,
    )

    bbin = resolve_blender_bin(args.blender)
    if not bbin:
        print("Error: Blender binary not found. Set BLENDER_BIN or install Blender 5.2.2.", file=sys.stderr)
        return 1
    build_native(force=False)
    blend_p = Path(args.blend).resolve()
    if not blend_p.is_file():
        print(f"Error: Submission .blend not found: {blend_p}", file=sys.stderr)
        return 1
    out_p = Path(args.out).resolve() if args.out else None

    rubric = None
    ref_stats = None
    role_aliases: dict[str, str] = {}
    scene_frames_str = args.scene_frames
    modality = "t2v"

    if args.scene is not None:
        sid = int(str(args.scene).lstrip("#sS"))
        meta = next((x for x in _load_taxonomy() if int(x["scene_id"]) == sid), None)
        if meta is None:
            print(f"Scene #{sid} not found.", file=sys.stderr)
            return 1
        modality = str(meta["modality"]).lower()
        ds = Path(args.dataset_dir)
        rdir = ds / "rubrics" / meta["slug"]
        rub_p = rdir / "rubric.json"
        if rub_p.is_file():
            rubric = json.loads(rub_p.read_text(encoding="utf-8"))
            a3d = rubric.get("asset3d", {})
            if a3d.get("has_3d") is False:
                res = {"scene_id": sid, "slug": meta["slug"], "has_3d": False, "note": a3d.get("note", "Motion-only scene.")}
                print(json.dumps(res, indent=2))
                return 0
            if a3d.get("scene_frames"):
                scene_frames_str = ",".join(str(int(f)) for f in a3d["scene_frames"])
            ref_p = rdir / a3d.get("ref_stats_file", "ref_3d_stats.json")
            if ref_p.is_file():
                ref_stats = json.loads(ref_p.read_text(encoding="utf-8"))
        task_p = ds / "tasks" / meta["slug"] / "without_assets" / "task.json"
        if task_p.is_file():
            tj = json.loads(task_p.read_text(encoding="utf-8"))
            for r_id, r_info in (tj.get("roles") or {}).items():
                if isinstance(r_info, dict) and r_info.get("collection"):
                    role_aliases[str(r_id)] = str(r_info["collection"])

    with tempfile.TemporaryDirectory() as tmpd:
        role_json = Path(tmpd) / "role_probe.json"
        scene_json = Path(tmpd) / "scene_probe.json"
        for probe_rel, probe_args, out_file in (
            ("codegym/probes/role_mesh_probe.py", [str(role_json), str(args.role_frame)], role_json),
            ("codegym/probes/scene_frustum_probe.py", [str(scene_json), scene_frames_str, "[]"], scene_json),
        ):
            proc = subprocess.run(
                [
                    bbin, "--background", "--factory-startup", str(blend_p),
                    "--python", str(REPO_ROOT / probe_rel), "--",
                    *probe_args,
                ],
                capture_output=True, text=True, timeout=600, check=False,
            )
            if proc.returncode != 0 or not out_file.is_file():
                tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
                print(f"Error: Blender 3D probe ({probe_rel}) failed (rc={proc.returncode}): {tail}", file=sys.stderr)
                return 1
        role_probe = json.loads(role_json.read_text(encoding="utf-8"))
        scene_probe = json.loads(scene_json.read_text(encoding="utf-8"))

        payload = {
            "blend": blend_p.name,
            "scene_frames": [int(x) for x in scene_frames_str.split(",") if x.strip()],
            "role_probe": role_probe,
            "scene_probe": scene_probe,
        }
        if ref_stats is not None:
            payload["engineering"] = evaluate_3d_from_probes(
                role_probe, scene_probe, ref_stats, role_aliases=role_aliases
            )

        if args.render_views or args.run_vlm:
            vdir = Path(args.render_views).resolve() if args.render_views else (Path(tmpd) / "views")
            vdir.mkdir(parents=True, exist_ok=True)
            for mode_name, spec in (("role", str(args.role_frame)), ("scene", scene_frames_str)):
                proc = subprocess.run(
                    [
                        bbin, "--background", "--factory-startup", str(blend_p),
                        "--python", str(REPO_ROOT / "codegym/probes/render_3d_views.py"), "--",
                        mode_name, str(vdir), spec,
                    ],
                    capture_output=True, text=True, timeout=600, check=False,
                )
                if proc.returncode != 0:
                    tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
                    print(f"Error: Blender 3D view render ({mode_name}) failed (rc={proc.returncode}): {tail}", file=sys.stderr)
                    return 1
            role_views = json.loads((vdir / "role_views_manifest.json").read_text(encoding="utf-8"))
            scene_views = json.loads((vdir / "scene_views_manifest.json").read_text(encoding="utf-8"))
            payload["rendered_views"] = {"role": role_views, "scene": scene_views}

            if args.run_vlm:
                vlm_out = {}
                # Extract V2V reference keyframes when modality == v2v (strictly empty for T2V/S2V)
                ref_imgs: list[Path] = []
                if modality == "v2v" and args.scene is not None:
                    ref_mp4 = Path(args.dataset_dir) / "tasks" / meta["slug"] / "media" / "reference.mp4"
                    if ref_mp4.is_file():
                        import cv2
                        rcap = cv2.VideoCapture(str(ref_mp4))
                        n_rf = int(rcap.get(cv2.CAP_PROP_FRAME_COUNT))
                        ref_dir = Path(tmpd) / "ref_frames"
                        ref_dir.mkdir(parents=True, exist_ok=True)
                        for fno in payload["scene_frames"][:6]:
                            fidx = max(0, min(max(0, n_rf - 1), int(fno) - 1))
                            rcap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                            ok, bgr = rcap.read()
                            if ok:
                                rp = ref_dir / f"ref_f{int(fno):04d}.png"
                                cv2.imwrite(str(rp), bgr)
                                ref_imgs.append(rp)
                        rcap.release()

                # Grade each character role independently (avoids truncating 3rd+ characters) and average
                r_crit = (rubric or {}).get("asset3d", {}).get("character_visual", {}).get("scene_criteria", [])
                per_role_vlm = {}
                for rname, imgs in sorted(role_views.items()):
                    rpaths = [Path(p) for p in imgs][:8]
                    if not rpaths:
                        continue
                    per_role_vlm[rname] = call_two_stage_vlm_judge(
                        CHARACTER_VISUAL_RUBRIC, r_crit, rpaths, modality=modality, reference_image_paths=ref_imgs
                    )
                if per_role_vlm:
                    mean_rv = round(sum(x["total"] for x in per_role_vlm.values()) / len(per_role_vlm), 4)
                    vlm_out["character_visual_40"] = {"total": mean_rv, "max": 40.0, "per_role": per_role_vlm}

                scene_imgs = [Path(p) for p in scene_views][:8]
                if scene_imgs:
                    s_crit = (rubric or {}).get("asset3d", {}).get("scene_criteria") or (rubric or {}).get("asset3d", {}).get("scene_visual", {}).get("scene_criteria", [])
                    vlm_out["scene_visual_40"] = call_two_stage_vlm_judge(
                        SCENE_VISUAL_RUBRIC, s_crit, scene_imgs, modality=modality, reference_image_paths=ref_imgs
                    )
                payload["visual_vlm"] = vlm_out
                if "engineering" in payload:
                    ce = payload["engineering"].get("character_engineering_60") or 0.0
                    se = payload["engineering"].get("scene_engineering_60") or 0.0
                    cv = vlm_out.get("character_visual_40", {}).get("total", 0.0)
                    sv = vlm_out.get("scene_visual_40", {}).get("total", 0.0)
                    payload["totals_100"] = {
                        "character_100": round(ce + cv, 4),
                        "scene_100": round(se + sv, 4),
                    }

    if out_p:
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved 3D evaluation output to {out_p}")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def cmd_export_harbor(args: argparse.Namespace) -> int:
    from harness.harbor_export import export_harbor_tasks

    scene_ids = None
    if args.scenes:
        scene_ids = [int(x.strip().lstrip("#sS")) for x in args.scenes.split(",") if x.strip()]
    conds = (args.condition,)
    ds = Path(args.dataset_dir) if args.dataset_dir else None
    exported = export_harbor_tasks(
        out_dir=Path(args.out),
        dataset_dir=ds,
        scene_ids=scene_ids,
        conditions=conds,
        agent_timeout_sec=args.timeout,
        cpus=args.cpus,
        memory_mb=args.memory_mb,
    )
    print(f"Exported {len(exported)} Harbor 1.4 task(s) to {Path(args.out).resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="codegym", description="4DCodeGym Benchmark CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check environment, native libs, tasks").set_defaults(func=cmd_doctor)

    bp = sub.add_parser("build-native", help="Compile native C++17 libraries")
    bp.add_argument("--force", action="store_true", help="Clean and rebuild")
    bp.set_defaults(func=cmd_build_native)

    lp = sub.add_parser("list", help="List benchmark scenes")
    lp.add_argument("--mode", choices=["t2v", "s2v", "v2v"], help="Filter by input modality")
    lp.add_argument("--track", choices=["cinematic_4d", "prop_dynamics"], help="Filter by track")
    lp.add_argument("--domain", help="Filter by domain")
    lp.set_defaults(func=cmd_list)

    ip = sub.add_parser("inspect", help="Inspect scene metadata (and full prompt if HF dataset is downloaded)")
    ip.add_argument("scene_id", help="Scene ID (e.g., 1, 15, 45)")
    ip.add_argument("--condition", choices=["without_assets"], default="without_assets")
    ip.add_argument("--dataset-dir", default="dataset", help="Local HF dataset directory")
    ip.add_argument("--json", action="store_true", help="Emit raw JSON")
    ip.set_defaults(func=cmd_inspect)

    cp = sub.add_parser("check-submission", help="Validate a submission .blend + .mp4")
    cp.add_argument("--blend", required=True, help="Path to submission.blend")
    cp.add_argument("--video", help="Path to answer.mp4")
    cp.add_argument("--scene", help="Optional scene ID to verify frame count and FPS")
    cp.add_argument("--frames", type=int, help="Expected frame count override")
    cp.add_argument("--fps", type=int, help="Expected FPS override")
    cp.add_argument("--blender", help="Explicit path to Blender binary")
    cp.set_defaults(func=cmd_check_submission)

    pp = sub.add_parser("score-physics", help="Score a Prop Dynamics (#41-#50) submission")
    pp.add_argument("--scene", required=True, help="Scene ID (41..50 or s41..s50)")
    pp.add_argument("--blend", required=True, help="Path to submission.blend")
    pp.add_argument("--video", help="Path to answer.mp4")
    pp.add_argument("--ref-video", help="Optional V2V reference .mp4 for video alignment checks")
    pp.add_argument("--condition", default="v2v-without_assets", choices=["v2v-without_assets", "v2v-with_assets"])
    pp.add_argument("--no-3d", action="store_true", help="Score pure 4D physics only (skip 3D entity/scene blend on without_assets)")
    pp.add_argument("--blender", help="Explicit path to Blender binary")
    pp.add_argument("--out", help="Optional JSON output path")
    pp.set_defaults(func=cmd_score_physics)

    sm = sub.add_parser("score-motion", help="Run end-to-end 4D Motion evaluation on a .blend + .mp4 submission")
    sm.add_argument("--scene", required=True, help="Cinema scene ID (see `codegym.py list --track cinematic_4d`)")
    sm.add_argument("--condition", default="without_assets", choices=["without_assets"])
    sm.add_argument("--dataset-dir", default="dataset", help="Path to local Hugging Face dataset directory")
    sm.add_argument("--blend", required=True, help="Candidate submission.blend")
    sm.add_argument("--video", default=None, help="Candidate rendered answer.mp4")
    sm.add_argument("--blender", default=None, help="Path to Blender 5.2.2 executable")
    sm.add_argument("--step", type=int, default=2, help="Frame sampling stride (default: 2)")
    sm.add_argument("--dino-score", type=float, default=None, help="Optional precomputed DINOv2 score [0, 100]")
    sm.add_argument("--skip-dino", action="store_true", help="Skip live DINOv2 inference (scores kinematic S_kin)")
    sm.add_argument("--dino-model", default="vit_small_patch14_dinov2.lvd142m", help="Hugging Face DINOv2 model ID")
    sm.add_argument("--out", default=None, help="Optional JSON output path")
    sm.set_defaults(func=cmd_score_motion)

    s3 = sub.add_parser("score-3d", help="Run 3D Character & Scene engineering + optional VLM visual evaluation")
    s3.add_argument("--blend", required=True, help="Path to submission.blend")
    s3.add_argument("--scene", default=None, help="Optional scene ID (1..40) to score against HF ref_3d_stats.json")
    s3.add_argument("--dataset-dir", default="dataset", help="Path to local Hugging Face dataset directory")
    s3.add_argument("--role-frame", type=int, default=1, help="Frame to evaluate character meshes")
    s3.add_argument("--scene-frames", default="1,50,100", help="Fallback comma-separated keyframes when --scene is omitted")
    s3.add_argument("--render-views", default=None, help="Optional output directory to render deterministic 6-view turntables & clean-plates")
    s3.add_argument("--run-vlm", action="store_true", help="Also run 40-pt VLM visual review on rendered views (requires OPENAI_API_KEY)")
    s3.add_argument("--blender", help="Explicit path to Blender binary")
    s3.add_argument("--out", help="Optional JSON output path")
    s3.set_defaults(func=cmd_score_3d)

    eh = sub.add_parser("export-harbor", help="Export scenes as Harbor (schema_version 1.4) task directories")
    eh.add_argument("--out", required=True, help="Output directory for Harbor task folders")
    eh.add_argument("--dataset-dir", default=None, help="Optional local Hugging Face dataset dir for full TASK.md prompts")
    eh.add_argument("--scenes", default=None, help="Comma-separated scene IDs (default: all 50 scenes)")
    eh.add_argument("--condition", default="without_assets", choices=["without_assets"])
    eh.add_argument("--timeout", type=int, default=18000, help="Agent timeout in seconds (default: 18000)")
    eh.add_argument("--cpus", type=int, default=16, help="Sandbox vCPU count in task.toml (default: 16; official eval up to 64)")
    eh.add_argument("--memory-mb", type=int, default=65536, help="Sandbox RAM in MB in task.toml (default: 65536; official eval up to 131072)")
    eh.set_defaults(func=cmd_export_harbor)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
