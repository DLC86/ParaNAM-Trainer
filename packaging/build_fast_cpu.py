"""Shared native toolchain helpers (legacy build removed)."""
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

# On Windows the A2 backward pass is several times faster when built with a
# recent clang-cl over the MSVC STL than with MSVC or older clang-cl (the
# same toolchain nam-cpu-trainer's own Windows release uses). Older or
# missing clang-cl falls back to MSVC, which builds correct but slower code.
MIN_CLANG_CL = 19  # 18 builds the slow backward, 19 to 23 the fast one
CLANG_CL_ENV = "PARANAM_FAST_CPU_COMPILER"  # "clang-cl", "msvc" or unset (auto)


def clang_cl_version(text):
    match = re.search(r"clang version (\d+)\.", text)
    return int(match.group(1)) if match else None


def find_clang_cl():
    """Return (path, major version) of the newest usable clang-cl, or None."""
    # PATH, an explicit LLVM_PATH, then the default LLVM installer location
    # (also preinstalled on GitHub's Windows runners).
    candidates = [shutil.which("clang-cl")]
    if os.environ.get("LLVM_PATH"):
        candidates.append(str(Path(os.environ["LLVM_PATH"]) / "bin/clang-cl.exe"))
    candidates.append(str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "LLVM/bin/clang-cl.exe"))
    best = None
    for path in filter(None, candidates):
        if not Path(path).is_file():
            continue
        try:
            text = subprocess.run([path, "--version"], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        version = clang_cl_version(text)
        if version and (best is None or version > best[1]):
            best = (path, version)
    return best


def msvc_environment():
    """The environment of an x64 Visual Studio developer prompt."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio/Installer/vswhere.exe"
    install = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()
    if not install:
        raise RuntimeError("Visual Studio C++ build tools not found")
    vcvars = Path(install[0]) / "VC/Auxiliary/Build/vcvars64.bat"
    output = subprocess.run(f'"{vcvars}" >nul && set', shell=True, capture_output=True,
                            text=True, check=True).stdout
    # cmd prints "Path"; upper-case every name so PATH below extends it rather
    # than adding a second, CMake-only PATH that hides the SDK's rc.exe.
    env = {name.upper(): value for name, value in
           (line.split("=", 1) for line in output.splitlines() if "=" in line)}
    # Visual Studio ships CMake and Ninja; prefer them when none is on PATH.
    ide = Path(install[0]) / "Common7/IDE/CommonExtensions/Microsoft/CMake"
    env["PATH"] = os.pathsep.join([env.get("PATH", ""), str(ide / "CMake/bin"), str(ide / "Ninja")])
    return env


def windows_toolchain():
    """CMake arguments, environment and build folder name for Windows."""
    choice = os.environ.get(CLANG_CL_ENV, "").lower()
    if choice not in ("", "clang-cl", "msvc"):
        raise ValueError(f"{CLANG_CL_ENV} must be clang-cl or msvc")
    found = None if choice == "msvc" else find_clang_cl()
    if found and found[1] >= MIN_CLANG_CL:
        path, version = PureWindowsPath(found[0]).as_posix(), found[1]  # CMake rejects backslashes here
        print(f"Fast CPU: building with clang-cl {version} ({path})", flush=True)
        return (["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                 f"-DCMAKE_C_COMPILER={path}", f"-DCMAKE_CXX_COMPILER={path}"],
                msvc_environment(), "fast-cpu-clang")
    if choice == "clang-cl":
        raise RuntimeError(f"clang-cl {MIN_CLANG_CL} or newer was requested but not found"
                           + (f" (found {found[1]})" if found else ""))
    print(f"WARNING: Fast CPU is built with MSVC. Install LLVM {MIN_CLANG_CL}+ (clang-cl) "
          "for a several times faster native backward pass.", flush=True)
    env = msvc_environment() if shutil.which("cmake") is None else None
    return ["-DCMAKE_BUILD_TYPE=Release"], env, "fast-cpu"


def fetch_with_retry(run, source, *args, shallow_fallback=False):
    """Retry network-dependent Git steps without changing pinned revisions."""
    for attempt in range(1, 4):
        command = list(args)
        if shallow_fallback and attempt == 3:
            command = [arg for i, arg in enumerate(command)
                       if arg != "--depth" and not (i and command[i-1] == "--depth")]
        try:
            run("git", "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=60",
                "-C", source, *command)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            print(f"Native dependency fetch failed (attempt {attempt}/3); retrying", flush=True)
            time.sleep(5 * attempt)



if __name__ == "__main__":
    raise SystemExit("The separate Fast CPU backend was removed. Use packaging/build_cpugrad.py.")
