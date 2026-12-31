"""Repository-relative path helpers."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"
TASKS_DIR = REPO_ROOT / "tasks"
HARNESS_DIR = REPO_ROOT / "harness"
DOCS_DIR = REPO_ROOT / "docs"


def resolve_blender_bin(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and (Path(env_bin).exists() or shutil.which(env_bin)):
        return env_bin
    return shutil.which("blender")
