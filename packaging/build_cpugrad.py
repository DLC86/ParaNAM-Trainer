"""Build the cpugrad engine from the pinned ParaNAM ``pnam`` source.

The engine replaces the separate Fast CPU and Vulkan A2 libraries: one DSO
(``paranam_cpugrad``) built from the pinned PNAM-Engine submodule at
``native/cpugrad`` against the cpugrad /
gpugrad header-only INTERFACE libraries of the pinned tree. The source
lives in the ``external/cpugrad`` submodule; when it is checked out at
exactly ``PIN`` it is used as-is. CI checkouts do not fetch submodules,
so there the pinned tree is fetched at build time into ``build/`` from
the same fork -- never a branch tip -- with its submodules (NeuralAudio,
and Eigen/AudioDSP below it) checked out recursively.

GPU support is the gpugrad Vulkan backend. ``PARANAM_CPUGRAD_GPU`` (or the
``gpu`` argument / ``--gpu`` flag) selects it, mirroring upstream's
``CPUGRAD_GPU`` cache variable:

- ``AUTO`` (default): build gpugrad when the Vulkan SDK (headers, loader
  and glslc) is available, otherwise build the CPU-only engine.
- ``ON``: gpugrad is required. Without the SDK the build is skipped
  (``False``) unless ``required`` is set, matching the optional Vulkan
  engine's contract in ``build_vulkan_a2.py``.
- ``OFF``: CPU-only engine, no Vulkan SDK needed.

``required=True`` (release builds, ``PARANAM_REQUIRE_VULKAN=1``) forces
``ON`` and raises instead of skipping when the SDK is missing.

Importing this module has no side effects; run it as a script or call
``build()``.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = "ae502e6121d5dae6b184d8b00280482553b6537d"
ENGINE_PIN = "80486bbc4f65b5725b446f99d10b9b23aa1e9285"
ENGINE_SUBMODULE = ROOT / "native" / "cpugrad"
URL = "https://github.com/DLC86/cpugrad-PNAM.git"
BRANCH = "pnam"  # the branch PIN was taken from; the pin, not the tip, is fetched
SOURCE = ROOT / "build" / "cpugrad-pnam"
SUBMODULE = ROOT / "external" / "cpugrad"
GPU_ENV = "PARANAM_CPUGRAD_GPU"  # AUTO, ON or OFF (see module docstring)
GPU_MODES = ("AUTO", "ON", "OFF")

# Reuse the Fast CPU toolchain/fetch helpers: the same clang-cl preference
# and MSVC environment on Windows, and the same retrying pinned fetch.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_fast_cpu import fetch_with_retry, windows_toolchain  # noqa: E402

_BUILT = False  # build.py and the build_vulkan_a2 chain share one process


def sdk_available():
    """The Vulkan SDK (or a distribution's Vulkan headers and glslc) is there.

    Same test as build_vulkan_a2.sdk_available: on Windows/macOS the SDK
    itself (VULKAN_SDK) is needed for the loader the bundle ships, on Linux
    a distribution glslc plus headers is enough.
    """
    return bool(os.environ.get("VULKAN_SDK")) or (
        sys.platform not in ("win32", "darwin") and shutil.which("glslc") is not None)


def resolve_gpu_mode(gpu=None, required=False, environ=None):
    """The requested GPU mode: explicit argument, then environment, then AUTO.

    ``required`` forces ON; combining it with an explicit OFF is a
    configuration error rather than something to silently override.
    """
    environ = os.environ if environ is None else environ
    mode = (gpu or environ.get(GPU_ENV) or "AUTO").upper()
    if mode not in GPU_MODES:
        raise ValueError(f"{GPU_ENV} must be one of {', '.join(GPU_MODES)}, not {mode!r}")
    if required:
        if mode == "OFF":
            raise ValueError(f"{GPU_ENV}=OFF contradicts a required Vulkan build")
        mode = "ON"
    return mode


def gpu_enabled(mode, sdk, required=False):
    """Whether to compile gpugrad: True/False, or None to skip the build.

    Skipping happens only for an explicit ON without the SDK in an
    optional build; a required build raises instead.
    """
    if mode == "OFF":
        return False
    if sdk:
        return True
    if mode == "AUTO":
        return False
    if required:
        raise RuntimeError("The Vulkan SDK is required to build the cpugrad GPU "
                           "backend (set VULKAN_SDK)")
    return None


def _run(*cmd, env=None):
    cmd = [str(x) for x in cmd]
    if env is not None:
        # Windows resolves the program on this process's PATH, not env's.
        cmd[0] = shutil.which(cmd[0], path=env.get("PATH")) or cmd[0]
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def _head(source):
    return subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()


def engine_source(submodule=ENGINE_SUBMODULE, head=_head, run=None):
    """Populate only the tracked PNAM-Engine gitlink and enforce its pin."""
    submodule = Path(submodule)
    if not (submodule / "engine.cpp").is_file():
        fetch_with_retry(run or _run, ROOT, "submodule", "update", "--init",
                         "--depth", "1", "native/cpugrad", shallow_fallback=True)
    actual = head(submodule)
    if actual != ENGINE_PIN:
        raise RuntimeError(
            f"native/cpugrad PNAM-Engine submodule must be {ENGINE_PIN}, found "
            f"{actual}; run git submodule update --init native/cpugrad")
    return submodule


def harvest_engine_licenses(source, output):
    """Keep the GPL engine notices distinct from the MIT dependency notices."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("LICENSE", "NOTICE.md"):
        target = output / f"LICENSE-PNAM-Engine-{name}.txt"
        shutil.copyfile(Path(source) / name, target)
        paths.append(target)
    return paths


def submodule_source(submodule=SUBMODULE, head=_head):
    """The checked-out external/cpugrad submodule, or None.

    Used only when present at exactly PIN; a submodule at any other
    revision is an error, never silently built, so a stale checkout
    cannot leak into a release. An absent/empty submodule (CI checkout
    without submodules) returns None and the caller fetches the pin.
    """
    submodule = Path(submodule)
    if not (submodule / "cpugrad" / "OuterProduct.h").exists():
        return None
    actual = head(submodule)
    if actual != PIN:
        raise RuntimeError(
            f"external/cpugrad submodule must be {PIN} ({BRANCH}), found "
            f"{actual}; run git submodule update --init external/cpugrad")
    return submodule


def fetch_pinned(source=SOURCE, run=_run, head=_head):
    """Fetch the ParaNAM cpugrad fork at PIN into ``source``, submodules included.

    An existing checkout at the pin is reused (only its submodules are
    refreshed); one at any other revision is an error, never silently
    moved, so a stale tree cannot leak into a release.
    """
    source = Path(source)
    if not source.exists():
        run("git", "init", source)
        run("git", "-C", source, "remote", "add", "origin", URL)
    if not (source / "cpugrad" / "OuterProduct.h").exists():
        fetch_with_retry(run, source, "fetch", "--depth", "1", "origin", PIN)
        run("git", "-C", source, "checkout", "--detach", PIN)
    actual = head(source)
    if actual != PIN:
        raise RuntimeError(
            f"cpugrad source must be {PIN} ({BRANCH}), found {actual}; "
            f"delete {source} and rebuild")
    fetch_with_retry(run, source, "submodule", "update", "--init", "--recursive",
                     "--depth", "1", "--jobs", "2", shallow_fallback=True)
    return source


_LICENSE_PREFIXES = ("license", "copying", "copyright", "notice")


def harvest_licenses(source, output, max_depth=5):
    """Copy the pinned tree's license/notice files into the build folder.

    Walks the fetched tree (cpugrad itself, LICENSES/, and the recursive
    NeuralAudio/Eigen/AudioDSP submodules) for files whose names start
    with license/copying/copyright/notice, preserving each relative path
    in the copied name so same-named files from different dependencies do
    not overwrite each other. The packaging spec bundles the result under
    licenses/cpugrad. Returns the copied paths.
    """
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if ".git" in relative.parts or len(relative.parts) > max_depth:
            continue
        # e.g. LICENSE, deps/.../COPYING.MPL2, and LICENSES/MIT.txt (the
        # license directory names the file, as in the pinned cpugrad tree).
        named = path.name.lower().startswith(_LICENSE_PREFIXES) or any(
            part.lower().startswith(("license", "licence"))
            for part in relative.parts[:-1])
        if not path.is_file() or not named:
            continue
        name = "LICENSE-" + "-".join(relative.parts)
        if not name.lower().endswith(".txt"):
            name += ".txt"
        shutil.copyfile(path, output / name)
        copied.append(output / name)
    if not copied:
        raise RuntimeError(f"No license files found in the pinned cpugrad tree: {source}")
    return copied


def vulkan_loader_options(environ=None, platform=None):
    """CMake options pointing FindVulkan at the SDK loader, as build_vulkan_a2 does."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    sdk = environ.get("VULKAN_SDK")
    if not sdk:
        return []
    if platform == "linux":
        # LunarG Linux SDKs since 1.4.3xx keep the loader where CMake's
        # FindVulkan does not look.
        loader = Path(sdk) / "lib/VulkanLoader/lib/libvulkan.so"
        return [f"-DVulkan_LIBRARY={loader}"] if loader.is_file() else []
    if platform == "darwin":
        loader = Path(sdk) / "lib" / "libvulkan.1.dylib"
        if not loader.is_file():
            raise RuntimeError(f"Missing macOS Vulkan loader: {loader}")
        return [f"-DVulkan_LIBRARY={loader}"]
    return []


CLOUD_LIBRARY = "libparanam_cpugrad.so"  # Linux DSO name; see paranam/cloud_vulkan.py


def stage_cloud_library(licenses, root=ROOT):
    """Stage the Linux GPU DSO and its licenses for the Kaggle/Colab bundle.

    The build-cloud-vulkan workflow copies only the Fast CPU/Vulkan
    libraries into build/cloud-vulkan by name; staging ours here, from the
    build script it already chains through build_vulkan_a2, puts
    libparanam_cpugrad.so (and the harvested LICENSE-*.txt files, which
    remote_training.source_bundle picks up from the same folder) into the
    cloud artifact with no workflow edit. Only called for GPU builds: a
    CPU-only DSO must never satisfy the cloud bundle's library check.
    """
    dso = Path(root) / "paranam" / CLOUD_LIBRARY
    if not dso.is_file():
        raise RuntimeError(f"Installed cpugrad library is missing: {dso}")
    staging = Path(root) / "build" / "cloud-vulkan"
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dso, staging / CLOUD_LIBRARY)
    for license in licenses:
        shutil.copyfile(license, staging / Path(license).name)
    return staging / CLOUD_LIBRARY


def cmake_options(source, gpu, environ=None, platform=None):
    """Configure options for native/cpugrad against the fetched tree."""
    options = [f"-DCPUGRAD_DIR={source}",
               f"-DCPUGRAD_GPU={'ON' if gpu else 'OFF'}",
               f"-DPARANAM_CPUGRAD_PIN={PIN}"]
    if gpu:
        options += vulkan_loader_options(environ, platform)
    return options


def linux_compiler(which=shutil.which, probe=None):
    """Newest Linux C++ compiler that can actually compile <format>.

    cpugrad includes <format> (C++20); the clang++ on the CI image is
    Clang 14, whose standard library has no <format> header, so forcing
    clang++ breaks the build. Probe candidates by compiling a snippet
    instead of trusting names/versions, preferring newer clang, then
    newer gcc, then the unversioned names.
    """
    candidates = []
    for name in ("clang++-19", "clang++-18", "clang++-17",
                 "g++-14", "g++-13", "clang++", "g++", "c++"):
        path = which(name)
        if path and path not in candidates:
            candidates.append(path)
    for path in candidates:
        if (probe or _compiles_format)(path):
            return path
    return None


def _compiles_format(compiler):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.cpp"
        src.write_text('#include <format>\nint main(){return (int)std::format("{}",1).size()-1;}\n')
        try:
            return subprocess.run(
                [compiler, "-std=c++20", str(src), "-o", str(Path(tmp) / "probe")],
                capture_output=True, timeout=120).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False


def build(required=False, gpu=None, force=False):
    """Fetch the pinned source and install paranam_cpugrad into paranam/.

    Returns True when the DSO was built, False when an explicitly
    GPU-enabled optional build was skipped for lack of the Vulkan SDK.
    A second call in the same process is a no-op (build.py hooks this in
    directly and build_vulkan_a2.build chains it for the CI workflows
    that only run that script); pass ``force`` to rebuild anyway.
    """
    global _BUILT
    if _BUILT and not force:
        return True
    mode = resolve_gpu_mode(gpu, required)
    enabled = gpu_enabled(mode, sdk_available(), required)
    if enabled is None:
        print("Vulkan SDK not found: skipping the cpugrad engine "
              f"({GPU_ENV}=ON in an optional build)", flush=True)
        return False
    engine = engine_source()
    source = submodule_source()
    if source is None:
        source = fetch_pinned()
    elif not (source / "deps" / "NeuralAudio" / "deps" / "eigen" / "Eigen" / "Core").is_file():
        fetch_with_retry(_run, source, "submodule", "update", "--init", "--recursive",
                         "--depth", "1", "--jobs", "2", shallow_fallback=True)
    env, folder = None, "cpugrad"
    if sys.platform == "win32":
        # Same clang-cl/MSVC selection as Fast CPU; its folder names are
        # fast-cpu[-clang], ours cpugrad[-clang] so the two build trees
        # (and their harvested licenses) never mix.
        options, env, fast_folder = windows_toolchain()
        folder = fast_folder.replace("fast-cpu", "cpugrad", 1)
    else:
        options = ["-DCMAKE_BUILD_TYPE=Release"]
        if sys.platform == "linux":
            compiler = linux_compiler()
            if compiler:
                options.append(f"-DCMAKE_CXX_COMPILER={compiler}")
    output = ROOT / "build" / folder
    _run("cmake", "-S", engine, "-B", output,
         *cmake_options(source, enabled), *options, env=env)
    _run("cmake", "--build", output, "--config", "Release", "--parallel", "2", env=env)
    _run("cmake", "--install", output, "--config", "Release",
         "--prefix", ROOT / "paranam", env=env)
    licenses = harvest_licenses(source, output) + harvest_engine_licenses(engine, output)
    if enabled and sys.platform == "linux":
        stage_cloud_library(licenses)
    _BUILT = True
    print(f"cpugrad engine built ({'GPU+CPU' if enabled else 'CPU-only'}, "
          f"DLC86/PNAM-Engine@{ENGINE_PIN[:7]}, DLC86/cpugrad-PNAM@{PIN[:7]})", flush=True)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", choices=GPU_MODES, default=None,
                        help=f"gpugrad Vulkan backend (default: ${GPU_ENV} or AUTO)")
    parser.add_argument("--required", action="store_true",
                        help="fail instead of skipping when the Vulkan SDK is missing")
    args = parser.parse_args(argv)
    return 0 if build(required=args.required, gpu=args.gpu) else 1


if __name__ == "__main__":
    raise SystemExit(main())

