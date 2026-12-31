#!/usr/bin/env python3
"""Download the companion 4DCodeGym Hugging Face dataset (full English tasks, rubrics,
reference videos, and storyboards).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_HF_REPO = "4DCodeGym/4DCodeGym-Dataset"


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch 4DCodeGym task dataset from Hugging Face.")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="Hugging Face dataset repository ID")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset"), help="Local output directory")
    parser.add_argument("--scene", type=int, action="append", help="Optional scene ID(s) to fetch")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first: pip install huggingface_hub", file=sys.stderr)
        return 1

    allow = None
    if args.scene:
        allow = ["taxonomy.json", "agent_instructions.md"]
        for sid in args.scene:
            allow.extend([f"tasks/scene_{sid:02d}_*/**", f"rubrics/scene_{sid:02d}_*/**"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(args.out_dir),
        allow_patterns=allow,
    )
    print(f"Downloaded dataset to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
