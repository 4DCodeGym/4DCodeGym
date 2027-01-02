"""Build and ctypes loader for native C++17 geometry and rasterization engines."""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .paths import NATIVE_DIR

LIB_NAMES = ("mesh_probe.so", "normal_curvature.so", "scene_frustum_rast.so")
_CACHED_MACOS_SDKROOT: str | None = None


def _probe_cpp_shared_link(env: dict[str, str]) -> bool:
    """Verify whether the active C++ toolchain + SDKROOT can compile and link a shared library."""
    cxx = env.get("CXX") or "g++"
    with tempfile.TemporaryDirectory() as tmpd:
        out_so = Path(tmpd) / "probe.so"
        proc = subprocess.run(
            [cxx, "-x", "c++", "-std=c++17", "-shared", "-fPIC", "-", "-o", str(out_so)],
            input='extern "C" int _codegym_sdk_probe() { return 1; }\n',
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        return proc.returncode == 0 and out_so.is_file()


def _macos_sdk_candidates() -> list[Path]:
    """Collect candidate macOS SDK directories ordered from newest concrete SDK downward."""
    seen: set[Path] = set()
    ordered: list[Path] = []

    if shutil.which("xcrun"):
        proc = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            p = Path(proc.stdout.strip())
            if p.is_dir():
                seen.add(p.resolve())
                ordered.append(p)

    sdk_roots = (
        Path("/Library/Developer/CommandLineTools/SDKs"),
        Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs"),
    )
    discovered: list[tuple[tuple[int, ...], int, Path]] = []
    for root in sdk_roots:
        if not root.is_dir():
            continue
        for sdk in root.glob("MacOSX*.sdk"):
            if not sdk.is_dir():
                continue
            m = re.match(r"^MacOSX(\d+)(?:\.(\d+))?\.sdk$", sdk.name)
            if m:
                ver = (int(m.group(1)), int(m.group(2) or 0))
                has_minor = 1 if m.group(2) is not None else 0
            else:
                ver = (0, 0)
                has_minor = 0
            discovered.append((ver, has_minor, sdk))

    discovered.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, _, sdk in discovered:
        rp = sdk.resolve()
        if rp not in seen:
            seen.add(rp)
            ordered.append(sdk)
    return ordered


def resolve_native_build_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a build environment with automatic macOS SDKROOT fallback when default SDK linking fails."""
    global _CACHED_MACOS_SDKROOT
    env = dict(os.environ if base_env is None else base_env)
    if sys.platform != "darwin":
        return env

    if _probe_cpp_shared_link(env):
        return env

    if _CACHED_MACOS_SDKROOT and Path(_CACHED_MACOS_SDKROOT).is_dir():
        cached_env = {**env, "SDKROOT": _CACHED_MACOS_SDKROOT}
        if _probe_cpp_shared_link(cached_env):
            return cached_env

    for sdk in _macos_sdk_candidates():
        cand_env = {**env, "SDKROOT": str(sdk)}
        if _probe_cpp_shared_link(cand_env):
            _CACHED_MACOS_SDKROOT = str(sdk)
            return cand_env

    return env


def build_native(force: bool = False) -> dict[str, Path]:
    """Compile all native C++17 shared libraries via Make."""
    env = resolve_native_build_env()
    if force:
        subprocess.run(["make", "-C", str(NATIVE_DIR), "clean"], env=env, check=True)
    subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], env=env, check=True)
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
