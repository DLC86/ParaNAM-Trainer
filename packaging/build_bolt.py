"""Build Bolt, the optional C++/Vulkan trainer, from the pinned submodule external/bolt-trainer into paranam/bolt.

Needs CMake, the Vulkan SDK (see build_vulkan_a2.py) and clang-cl on Windows or GCC 13 or newer on Linux. Bolt stays a separate program that the app
starts: nothing links to it. Windows and Linux only.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external" / "bolt-trainer"
OUTPUT = ROOT / "paranam" / "bolt"
PROGRAM = "bolt.exe" if sys.platform == "win32" else "bolt"


def find_gcc():
    """GCC 13 is the first one with the C++20 library that Bolt needs; Ubuntu 22.04 has 11 by default. Not Clang: with
    it Bolt is compiled for the processor of the build machine only (-march=native)."""
    for suffix in ("", "-13", "-14", "-15"):
        if shutil.which("g++" + suffix) and shutil.which("gcc" + suffix):
            version = subprocess.run(["g++" + suffix, "-dumpversion"], capture_output=True, text=True, check=True).stdout
            if int(version.split(".")[0]) >= 13:
                return "gcc" + suffix, "g++" + suffix
    return None


def copy_licenses(target):
    """The notices of everything compiled into the program, as listed by Bolt's own package.py."""
    import runpy
    names = runpy.run_path(str(SOURCE / "package.py"))["LICENSES"]
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE / "LICENSE", target / "LICENSE-bolt.txt")
    shutil.copyfile(SOURCE / "THIRD_PARTY.md", target / "THIRD_PARTY.md")
    for name, path in names.items():
        path = SOURCE / path
        for notice in sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]:
            shutil.copyfile(notice, target / (f"LICENSE-{name}-{notice.name}" if path.is_dir() else f"LICENSE-{name}.txt"))


def build(required=False):
    """Build Bolt; where it cannot be built, skip it (False) unless required (release builds)."""
    sys.path.insert(0, str(ROOT / "packaging"))
    from build_fast_cpu import fetch_with_retry, find_clang_cl, msvc_environment
    from build_vulkan_a2 import sdk_available

    if sys.platform not in ("win32", "linux"):
        print("Bolt is built on Windows and Linux only: building without it", flush=True)
        return False
    compiler = find_clang_cl() if sys.platform == "win32" else find_gcc()
    missing = ("the Vulkan SDK (set VULKAN_SDK)" if not sdk_available()
               else None if compiler else "clang-cl (LLVM)" if sys.platform == "win32" else "GCC 13 or newer")
    if missing:
        if required:
            raise RuntimeError(f"Building Bolt needs {missing}")
        print(f"Bolt needs {missing}: building without it", flush=True)
        return False

    env = None
    options = ["-DCMAKE_BUILD_TYPE=Release"]
    if sys.platform == "win32":
        env = msvc_environment()
        path = Path(compiler[0]).as_posix()
        options += ["-G", "Ninja", f"-DCMAKE_C_COMPILER={path}", f"-DCMAKE_CXX_COMPILER={path}"]
    else:
        # The C++ library goes into the program: the one of older systems is not enough.
        options += [f"-DCMAKE_C_COMPILER={compiler[0]}", f"-DCMAKE_CXX_COMPILER={compiler[1]}",
                    "-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc"]
        loader = Path(os.environ.get("VULKAN_SDK", "")) / "lib/VulkanLoader/lib/libvulkan.so"
        if os.environ.get("VULKAN_SDK") and loader.is_file():
            options.append(f"-DVulkan_LIBRARY={loader}")

    def run(*cmd):
        cmd = [str(x) for x in cmd]
        if env is not None:
            cmd[0] = shutil.which(cmd[0], path=env.get("PATH")) or cmd[0]
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)

    fetch_with_retry(run, ROOT, "submodule", "update", "--init", "--recursive", "--jobs", "2", "--",
                     "external/bolt-trainer")
    output = ROOT / "build" / "bolt"
    run("cmake", "-S", SOURCE, "-B", output, *options)
    run("cmake", "--build", output, "--config", "Release", "--target", "bolt", "--parallel", "2")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # The input for the loudness metadata must stay next to the program.
    for name in (PROGRAM, "loudness_input.wav"):
        shutil.copy2(output / name, OUTPUT / name)
    copy_licenses(output / "licenses")
    subprocess.run([str(OUTPUT / PROGRAM), "--version"], check=True, timeout=60)
    return True


if __name__ == "__main__":
    build(required=True)
