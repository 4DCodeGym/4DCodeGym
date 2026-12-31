"""Build and ctypes loader for native C++17 geometry and rasterization engines."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

from .paths import NATIVE_DIR

LIB_NAMES = ("mesh_probe.so", "normal_curvature.so", "scene_frustum_rast.so")


def build_native(force: bool = False) -> dict[str, Path]:
    """Compile all native C++17 shared libraries via Make."""
    if force:
        subprocess.run(["make", "-C", str(NATIVE_DIR), "clean"], check=True)
    subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], check=True)
    return {name: NATIVE_DIR / name for name in LIB_NAMES}


def ensure_library(name: str) -> Path:
    """Ensure a specific native shared library is compiled and return its path."""
    path = NATIVE_DIR / name
    if not path.exists():
        build_native(force=False)
    if not path.exists():
        raise FileNotFoundError(f"Failed to build native library: {path}")
    return path


def load_mesh_probe() -> ctypes.CDLL:
    """Load connected-component segmentation & geometry probe library."""
    lib = ctypes.CDLL(str(ensure_library("mesh_probe.so")))
    lib.detect.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.detect.restype = ctypes.c_int
    return lib


def load_normal_curvature() -> ctypes.CDLL:
    """Load 12-view orthographic geometric face-normal curvature library."""
    lib = ctypes.CDLL(str(ensure_library("normal_curvature.so")))
    lib.normals.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.normals.restype = ctypes.c_int
    return lib


def load_scene_frustum_rast() -> ctypes.CDLL:
    """Load 320x180 camera-frustum Z-buffer rasterizer library."""
    lib = ctypes.CDLL(str(ensure_library("scene_frustum_rast.so")))
    lib.rasterize_mesh.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.rasterize_mesh.restype = ctypes.c_int
    return lib
