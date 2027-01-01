#!/usr/bin/env python3
"""Docker sandbox launcher for running a coding agent on a 4DCodeGym task."""
from __future__ import annotations

import argparse
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare workspace and launch 4DCodeGym Docker sandbox.")
    parser.add_argument("--scene", type=int, required=True, help="Scene ID (e.g., 1, 15, 45)")
    parser.add_argument("--condition", choices=["without_assets", "with_assets"], default="without_assets")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "dataset", help="Local HF dataset directory")
    parser.add_argument("--workdir", type=Path, required=True, help="Host run directory (creates workspace/ and task/)")
    parser.add_argument("--image", default="4dcodegym-sandbox:latest", help="Docker image tag")
    parser.add_argument("--cpus", type=int, default=min(os.cpu_count() or 16, 64), help="Container vCPUs (default: min(host_cpus, 64))")
    parser.add_argument("--memory", default="64g", help="Container memory limit (default: 64g; official benchmark up to 128g)")
    parser.add_argument("--dry-run", action="store_true", help="Print docker command without executing")
    args = parser.parse_args()

    tax = json.loads((REPO_ROOT / "tasks/taxonomy.json").read_text(encoding="utf-8"))
    meta = next((x for x in tax if int(x["scene_id"]) == args.scene), None)
    if meta is None:
        print(f"Scene #{args.scene} not found in tasks/taxonomy.json", file=sys.stderr)
        return 1

    ws_dir = args.workdir / "workspace"
    task_dir = args.workdir / "task"
    ws_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)

    scene_root = args.dataset_dir / "tasks" / meta["slug"]
    src_cond = scene_root / args.condition
    src_media = scene_root / "media"
    if src_cond.exists():
        for item in src_cond.iterdir():
            dst = (ws_dir / item.name) if item.name == "scene.blend" else (task_dir / item.name)
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst)
        if src_media.is_dir():
            for mf in src_media.iterdir():
                if mf.is_file():
                    shutil.copy2(mf, task_dir / mf.name)
    else:
        print(
            f"Note: {src_cond} not found. Run `python scripts/fetch_dataset.py --scene {args.scene}` to download task inputs.",
            file=sys.stderr,
        )

    (task_dir / "task_meta.json").write_text(json.dumps({**meta, "condition": args.condition}, indent=2) + "\n", encoding="utf-8")

    cmd = [
        "docker", "run", "--rm", "-it",
        "--network", "none",
        "--cpus", str(args.cpus),
        "--memory", args.memory,
        "-v", f"{ws_dir.resolve()}:/workspace",
        "-v", f"{task_dir.resolve()}:/task:ro",
        args.image,
        "bash",
    ]
    print("Prepared run dir:", args.workdir.resolve())
    print("Command:", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
