"""Build the pinned Bolt submodule, then stage the runtime for ParaNAM.

Prerequisites: git submodule update --init --recursive external/bolt, Vulkan SDK,
and on Windows Visual Studio C++ tools plus LLVM. Linux needs CMake and Ninja.
Run from any directory: python packaging/build_bolt.py
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external" / "bolt"
BUILD = ROOT / "build" / "bolt"
DESTINATION = ROOT / "paranam" / "bolt"
MODULES = ROOT / "bolt_modules"


def main():
    if sys.platform not in ("win32", "linux"):
        raise SystemExit("Bolt builds currently support Windows and Linux only.")
    if not (SOURCE / "CMakeLists.txt").is_file() or not (SOURCE / "deps" / "cpugrad" / "CMakeLists.txt").is_file():
        raise SystemExit("Initialize Bolt first: git submodule update --init --recursive external/bolt")
    BUILD.mkdir(parents=True, exist_ok=True)
    windows = sys.platform == "win32"
    if windows:
        # Use the upstream script so the VS environment and clang-cl agree.
        args = [str(SOURCE / "build.cmd"), str(BUILD)]
        if MODULES.is_dir():
            args.append(str(MODULES))
        subprocess.run(args, cwd=SOURCE, check=True)
    else:
        args = [
            "cmake", "-S", str(SOURCE), "-B", str(BUILD), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DBOLT_PORTABLE=ON",
            "-DBOLT_MODULES_DIR=" + (str(MODULES) if MODULES.is_dir() else ""),
        ]
        # The portable Linux binary uses the host driver/loader, not an SDK copy.
        loader = Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1")
        if loader.is_file():
            args.append("-DVulkan_LIBRARY=" + str(loader))
        subprocess.run(args, check=True)
        subprocess.run(["cmake", "--build", str(BUILD), "--target", "bolt", "--parallel"], check=True)

    program = "bolt.exe" if windows else "bolt"
    DESTINATION.mkdir(parents=True, exist_ok=True)
    # The loudness stimulus is required for exported model metadata.
    for name in (program, "loudness_input.wav"):
        shutil.copy2(BUILD / name, DESTINATION / name)
    print(f"Bolt runtime: {DESTINATION / program}", flush=True)


if __name__ == "__main__":
    main()
