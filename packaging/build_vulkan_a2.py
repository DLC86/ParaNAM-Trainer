"""Compatibility entry point for CI jobs that still call the old filename.

Only ParaNAM's cpugrad/gpugrad engine is built. The retired Vulkan A2 DSO
is no longer compiled or installed in this branch.
"""
from pathlib import Path
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_cpugrad import build as build_cpugrad_engine  # noqa: E402


def sdk_available():
    return bool(os.environ.get("VULKAN_SDK")) or (
        sys.platform not in ("win32", "darwin") and shutil.which("glslc") is not None)


def build(required=False):
    return build_cpugrad_engine(required=required)


if __name__ == "__main__":
    build(required=True)
