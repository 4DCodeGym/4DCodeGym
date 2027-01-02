#!/usr/bin/env python3
"""Download the companion 4DCodeGym Hugging Face dataset (full English tasks, rubrics,
reference videos, storyboards, and open CC-BY static assets).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_HF_REPO = "4DCodeGym/4DCodeGym-Dataset"
BLENDER_STUDIO_SCENE_IDS = [
    2, 3, 6, 7, 8, 9, 11, 12, 15, 16, 17, 18, 19, 20,
    21, 22, 24, 25, 26, 27, 29, 31, 32, 33, 35, 36, 37,
]
OPEN_CC_BY_SCENE_IDS = [*BLENDER_STUDIO_SCENE_IDS, 51, 52]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch 4DCodeGym task dataset from Hugging Face.")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="Hugging Face dataset repository ID")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset"), help="Local output directory")
    parser.add_argument("--scene", type=int, action="append", help="Optional scene ID(s) to fetch")
    parser.add_argument(
        "--subset",
        choices=["all", "blender_studio", "open_cc_by"],
        default="all",
        help="Dataset subset to fetch ('blender_studio': 27 Blender Studio CC-BY scenes; 'open_cc_by': all 29 CC-BY Open-Asset scenes including #51-#52)",
    )
    parser.add_argument(
        "--without-assets-only",
        action="store_true",
        help="Skip downloading large with_assets/scene.blend files (lightweight prompts + rubrics + media only)",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first: pip install huggingface_hub", file=sys.stderr)
        return 1

    allow = None
    ignore = ["*.blend"] if args.without_assets_only else None

    if args.scene:
        allow = ["taxonomy.json", "agent_instructions.md", "subsets/**"]
        for sid in args.scene:
            allow.extend([f"tasks/scene_{sid:02d}_*/**", f"rubrics/scene_{sid:02d}_*/**"])
    elif args.subset == "blender_studio":
        allow = ["taxonomy.json", "agent_instructions.md", "subsets/**"]
        for sid in BLENDER_STUDIO_SCENE_IDS:
            allow.extend([f"tasks/scene_{sid:02d}_*/**", f"rubrics/scene_{sid:02d}_*/**"])
    elif args.subset == "open_cc_by":
        allow = ["taxonomy.json", "agent_instructions.md", "subsets/**"]
        for sid in OPEN_CC_BY_SCENE_IDS:
            allow.extend([f"tasks/scene_{sid:02d}_*/**", f"rubrics/scene_{sid:02d}_*/**"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(args.out_dir),
        allow_patterns=allow,
        ignore_patterns=ignore,
    )
    print(f"Downloaded dataset to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
