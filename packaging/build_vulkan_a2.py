"""Build the optional Vulkan A2 engine (experimental) next to the Python package.

Needs CMake, a C++17 compiler and the Vulkan SDK (headers, loader import library and glslc;
VULKAN_SDK must point to it). The shaders are compiled to SPIR-V and embedded in the library.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sdk_available():
    """The Vulkan SDK (or a distribution's Vulkan headers and glslc) is there to build the engine."""
    # On macOS we need the SDK's loader and ICD manifests for the frozen app,
    # not only a standalone GLSL compiler on PATH.
    return bool(os.environ.get("VULKAN_SDK")) or (sys.platform not in ("win32", "darwin") and shutil.which("glslc") is not None)


def build(required=False):
    """Build the engine; without the Vulkan SDK, skip it (False) unless required (release builds)."""
    if not sdk_available():
        if required:
            raise RuntimeError("The Vulkan SDK is required to build the Vulkan engine (set VULKAN_SDK)")
        print("Vulkan SDK not found: building without the optional Vulkan engine", flush=True)
        return False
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

    loader = Path(os.environ.get("VULKAN_SDK", "")) / "lib/VulkanLoader/lib/libvulkan.so"
    if sys.platform == "linux" and os.environ.get("VULKAN_SDK") and loader.is_file():
        # LunarG Linux SDKs since 1.4.3xx keep the loader where CMake's FindVulkan does not look.
        options.append(f"-DVulkan_LIBRARY={loader}")
    if sys.platform == "darwin":
        loader = Path(os.environ["VULKAN_SDK"]) / "lib" / "libvulkan.1.dylib"
        if not loader.is_file():
            raise RuntimeError(f"Missing macOS Vulkan loader: {loader}")
        options.append(f"-DVulkan_LIBRARY={loader}")
    output = ROOT / "build" / "vulkan-a2"
    run("cmake", "-S", ROOT / "native/vulkan_a2", "-B", output, *options)
    run("cmake", "--build", output, "--config", "Release", "--parallel", "2")
    run("cmake", "--install", output, "--config", "Release", "--prefix", ROOT / "paranam")
    # Chain the cpugrad engine (its replacement) so every workflow that
    # builds the Vulkan engine -- tests, cloud, installers -- also compiles
    # it, with no workflow edits. The SDK is known present here, so AUTO
    # resolves to the GPU build; required propagates PARANAM_REQUIRE_VULKAN.
    # build.py hooks build_cpugrad in directly as well (for SDK-less CPU
    # builds); its in-process guard makes the second call a no-op.
    sys.path.insert(0, str(ROOT / "packaging"))
    from build_cpugrad import build as build_cpugrad_engine
    build_cpugrad_engine(required=required)
    return True


if __name__ == "__main__":
    build(required=True)
