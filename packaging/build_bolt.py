"""Build the pinned Bolt submodule, then stage the runtime for ParaNAM.

Prerequisites: git submodule update --init --recursive external/bolt, Vulkan SDK,
and on Windows Visual Studio C++ tools plus LLVM. Linux needs CMake and Ninja.
Run from any directory: python packaging/build_bolt.py
"""
from contextlib import contextmanager
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external" / "bolt"
BUILD = ROOT / "build" / "bolt"
DESTINATION = ROOT / "paranam" / "bolt"
MODULES = ROOT / "bolt_modules"
LICENSE_DESTINATION = BUILD / "licenses-stage"


# Transitional compatibility fix for Bolt 7b913d3. In conditioned jobs its
# branches are deliberately empty, but AddFilterWeights still indexes params[0].
# Remove this once the upstream pin contains the fix. Never leave the submodule
# modified, including on build failure.
@contextmanager
def _conditioner_filter_fix():
    pin = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if pin != "7b913d39587057887201ab5bb47b8b21fd2c0e3e" or not (MODULES / "film" / "film.h").is_file():
        yield
        return
    path = SOURCE / "core" / "filter.h"
    original = path.read_bytes()
    marker = b"        job.branches[side].params[0].insert("
    if b"if (!weights[side].empty())" in original:
        yield
        return
    if original.count(marker) != 1:
        raise RuntimeError("Bolt filter layout changed; review the temporary P11 compatibility fix")
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    fixed = original.replace(marker, b"        if (!weights[side].empty())" + newline + b"    " + marker)
    path.write_bytes(fixed)
    try:
        yield
    finally:
        if path.read_bytes() != fixed:
            raise RuntimeError("Bolt filter.h changed during the build; original not restored automatically")
        path.write_bytes(original)


def stage_licenses():
    # Use the pinned upstream packaging manifest, including nested notices.
    # Do not package the optional sound effects, GIFs or standalone app docs.
    manifest = runpy.run_path(str(SOURCE / "package.py"))["LICENSES"]
    LICENSE_DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, source in (("LICENSE.txt", "LICENSE"), ("THIRD_PARTY.md", "THIRD_PARTY.md")):
        shutil.copy2(SOURCE / source, LICENSE_DESTINATION / name)
    for name, relative in manifest.items():
        path = SOURCE / relative
        if path.is_dir():
            if not any(p.is_file() for p in path.rglob("*")):
                raise RuntimeError(f"Missing Bolt dependency notices: {path}")
            shutil.copytree(path, LICENSE_DESTINATION / name, dirs_exist_ok=True)
        else:
            shutil.copy2(path, LICENSE_DESTINATION / (name + ".txt"))


def main():
    if sys.platform not in ("win32", "linux"):
        raise SystemExit("Bolt builds currently support Windows and Linux only.")
    if not (SOURCE / "CMakeLists.txt").is_file() or not (SOURCE / "deps" / "cpugrad" / "CMakeLists.txt").is_file():
        raise SystemExit("Initialize Bolt first: git submodule update --init --recursive external/bolt")
    BUILD.mkdir(parents=True, exist_ok=True)
    windows = sys.platform == "win32"
    with _conditioner_filter_fix():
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
    stage_licenses()
    print(f"Bolt runtime: {DESTINATION / program}", flush=True)


if __name__ == "__main__":
    main()
