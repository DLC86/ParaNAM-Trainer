"""Build the optional Vulkan A2 engine (experimental) next to the Python package.

Needs CMake, a C++17 compiler and the Vulkan SDK (headers, loader import library and glslc;
VULKAN_SDK must point to it). The shaders are compiled to SPIR-V and embedded in the library.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    env = None
    options = ["-DCMAKE_BUILD_TYPE=Release"]
    if sys.platform == "win32":
        sys.path.insert(0, str(ROOT / "packaging"))
        from build_fast_cpu import msvc_environment
        env = msvc_environment()
        options = ["-G", "Ninja", *options]

    def run(*cmd):
        cmd = [str(x) for x in cmd]
        if env is not None:
            cmd[0] = shutil.which(cmd[0], path=env.get("PATH")) or cmd[0]
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)

    output = ROOT / "build" / "vulkan-a2"
    run("cmake", "-S", ROOT / "native/vulkan_a2", "-B", output, *options)
    run("cmake", "--build", output, "--config", "Release", "--parallel", "2")
    run("cmake", "--install", output, "--config", "Release", "--prefix", ROOT / "paranam")


if __name__ == "__main__":
    build()
