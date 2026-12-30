"""Linux cpugrad runtime for the Kaggle/Colab training devices in GPU notebooks.

(Module and build/cloud-vulkan staging names predate the cpugrad engine and
are kept for the CI artifact contract; the shipped library is cpugrad's.)
"""
import ctypes.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile


# The Linux native library shipped to Kaggle/Colab workers in the source
# bundle: the cpugrad engine (IllusionFpv/cpugrad pnam, GPU build), staged
# into build/cloud-vulkan by packaging/build_cpugrad.py so the cloud-vulkan
# workflow artifact carries it without listing it explicitly. The old Fast
# CPU and Vulkan A2 libraries are no longer shipped to cloud workers.
LIBRARIES = ("libparanam_cpugrad.so",)
CPUGRAD_LIBRARY = LIBRARIES[0]
BOLT_FILES = ("bolt", "loudness_input.wav")


def bolt_directory(root):
    """Staged Linux Bolt artifact, never a Windows executable."""
    root = Path(root)
    folders = [root / "build" / "cloud-vulkan" / "bolt"]
    if sys.platform == "linux":
        folders.append(root / "paranam" / "bolt")
    for folder in folders:
        if all((folder / name).is_file() and (folder / name).stat().st_size for name in BOLT_FILES):
            return folder
    return None


def bundle_has_bolt(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return all(archive.getinfo(f"paranam/bolt/{name}").file_size > 0 for name in BOLT_FILES)
    except (OSError, KeyError, zipfile.BadZipFile):
        return False
NVIDIA_LIBRARIES = (Path("/usr/local/nvidia/lib64"), Path("/usr/lib64-nvidia"))


def library_files(root):
    root = Path(root)
    folders = [root / "build" / "cloud-vulkan"]
    if sys.platform == "linux":
        folders.append(root / "paranam")
    for folder in folders:
        paths = tuple(folder / name for name in LIBRARIES)
        if all(path.is_file() for path in paths):
            return paths
    return ()


def bundle_has_libraries(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return all(archive.getinfo(f"paranam/{name}").file_size > 0 for name in LIBRARIES)
    except (OSError, KeyError, zipfile.BadZipFile):
        return False


def bundle_has_cpugrad(path):
    """The bundle carries the cpugrad GPU library (the only cloud library)."""
    return bundle_has_libraries(path)


def available():
    bundled = Path(__file__).with_name("paranam-source.zip")
    root = Path(__file__).resolve().parents[1]
    return (bundle_has_bolt(bundled) or bundle_has_libraries(bundled)) if bundled.is_file() else bool(
        bolt_directory(root) or library_files(root))


def runtime_environment(job):
    driver = next((path / "libEGL_nvidia.so.0" for path in NVIDIA_LIBRARIES
                   if (path / "libEGL_nvidia.so.0").is_file()), None)
    if driver is None:
        raise RuntimeError("The notebook does not expose an NVIDIA Vulkan driver. Select an NVIDIA GPU runtime.")
    if not shutil.which("vulkaninfo") or not ctypes.util.find_library("vulkan"):
        apt = ["apt-get"]
        if os.geteuid() != 0:
            sudo = shutil.which("sudo")
            if not sudo:
                raise RuntimeError("The Vulkan loader is missing and this runtime cannot install system packages.")
            apt = [sudo, "-n", *apt]
        subprocess.run([*apt, "update"], check=True, timeout=180)
        subprocess.run([*apt, "install", "-y", "--no-install-recommends",
                        "libvulkan1", "libvulkan-dev", "vulkan-tools"], check=True, timeout=180)
    runtime = job / "vulkan-runtime"
    runtime.mkdir(mode=0o700, exist_ok=True)
    icd = runtime / "nvidia_icd.json"
    icd.write_text(json.dumps({"file_format_version": "1.0.1",
                               "ICD": {"library_path": str(driver), "api_version": "1.3.0"}}),
                   encoding="utf-8")
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
        str(driver.parent), environment.get("LD_LIBRARY_PATH"))))
    environment.update(VK_DRIVER_FILES=str(icd), VK_ICD_FILENAMES=str(icd),
                       XDG_RUNTIME_DIR=str(runtime))
    # Kaggle/Colab always run the cpugrad GPU backend; a stale engine
    # override from the notebook environment must not reroute the job.
    environment.pop("PARANAM_FAST_CPU_ENGINE", None)
    cpugrad = Path(__file__).with_name(CPUGRAD_LIBRARY)
    if cpugrad.is_file():
        environment["PARANAM_CPUGRAD_LIBRARY"] = str(cpugrad)
    probe = subprocess.run(["vulkaninfo", "--summary"], env=environment, timeout=45,
                           text=True, capture_output=True)
    names = re.findall(r"^\s*deviceName\s*=\s*(.+)$", probe.stdout, re.MULTILINE)
    if probe.returncode or not names:
        raise RuntimeError(f"No physical Vulkan GPU detected: {(probe.stderr or probe.stdout)[-1500:]}")
    print("Cloud Vulkan GPU: " + ", ".join(names), flush=True)
    spec = json.loads((job / "spec.json").read_text(encoding="utf-8"))
    preferences = spec["preferences"]
    if spec.get("remote_engine") == "bolt":
        program = Path(__file__).with_name("bolt") / "bolt"
        if not program.is_file() or not (program.parent / "loudness_input.wav").is_file():
            raise RuntimeError("The training package is missing the Linux Bolt runtime.")
        # ZIP extraction (especially Kaggle datasets) does not preserve the executable bit.
        program.chmod(program.stat().st_mode | 0o111)
        environment["PARANAM_BOLT"] = str(program.resolve())
        explicit = environment.get("PARANAM_VULKAN_DEVICES") or environment.get("PARANAM_VULKAN_DEVICE")
        count = min(2, len(names), int(preferences.get("batch_size", 1))) if len(set(names)) == 1 else 1
        if explicit:
            if explicit.strip() not in ("0", "0,1"):
                raise RuntimeError("Bolt cloud training supports device 0 or the homogeneous pair 0,1.")
            requested = 2 if explicit.strip() == "0,1" else 1
            if requested > count:
                raise RuntimeError("The requested Bolt cloud GPU pair is not available.")
            count = requested
        environment["PARANAM_BOLT_CLOUD_GPUS"] = str(max(1, count))
        print(f"Bolt cloud GPU count: {max(1, count)}", flush=True)
        return environment
    # Auto-select homogeneous notebook GPUs (Kaggle or Colab); an explicit
    # device or device list always wins. Do not mix GPU models automatically.
    if (len(names) > 1 and len(set(names)) == 1
            and not environment.get("PARANAM_VULKAN_DEVICE")
            and not environment.get("PARANAM_VULKAN_DEVICES")):
        count = min(len(names), int(preferences.get("batch_size", 1)))
        if count > 1:
            environment["PARANAM_VULKAN_DEVICES"] = ",".join(map(str, range(count)))
    return environment


def probe_compute():
    """Verify the bundled cpugrad DSO is a GPU build and computes.

    Checks pnam_cpugrad_has_gpu()/pnam_cpugrad_version() (a CPU-only DSO
    must never satisfy a Kaggle/Colab GPU job), then runs a real
    forward/backward through gpugrad_model.GpugradPair on each selected
    device. There is no legacy Vulkan fallback: a failed probe fails
    the job instead of silently training on another engine.
    """
    import numpy as np
    from . import gpugrad_model

    if not gpugrad_model.available():
        raise RuntimeError(
            f"The cpugrad cloud library is missing: {gpugrad_model.library_path()}")
    if not gpugrad_model.has_gpu():
        raise RuntimeError(
            f"The bundled cpugrad library is CPU-only: {gpugrad_model.version()}")
    indices = os.environ.get("PARANAM_VULKAN_DEVICES", "").strip()
    devices = [int(index) for index in indices.split(",")] if indices else [None]
    frames = 128
    for device in devices:
        pair = gpugrad_model.GpugradPair(frames, 1, (1., 1.), (0,), [device])
        try:
            weights = [np.zeros(gpugrad_model.weight_count(3), np.float32), None]
            samples = [np.zeros(frames + gpugrad_model.RECEPTIVE_FIELD, np.float32)]
            output = pair.forward(weights, samples)[0]
            gradient = pair.backward([np.ones_like(output), None], summed=True)[0]
            if not (np.isfinite(output).all() and np.isfinite(gradient).all()):
                raise RuntimeError(
                    f"cpugrad GPU compute probe failed on {pair.device}")
            print(f"cpugrad GPU forward/backward probe passed on {pair.device} "
                  f"({gpugrad_model.version()})", flush=True)
        finally:
            pair.close()

if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    env = runtime_environment(job)
    os.execve(sys.executable, [sys.executable, "-m", "paranam.remote_worker", str(job)], env)
