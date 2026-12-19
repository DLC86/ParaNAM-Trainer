"""Linux Vulkan runtime for the native training worker in GPU notebooks."""
import ctypes.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile


LIBRARIES = ("libparanam_fast_cpu.so", "libparanam_vulkan_a2.so")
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


def available():
    bundled = Path(__file__).with_name("paranam-source.zip")
    return bundle_has_libraries(bundled) if bundled.is_file() else bool(
        library_files(Path(__file__).resolve().parents[1]))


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
                       XDG_RUNTIME_DIR=str(runtime), PARANAM_FAST_CPU_ENGINE="vulkan")
    probe = subprocess.run(["vulkaninfo", "--summary"], env=environment, timeout=45,
                           text=True, capture_output=True)
    names = re.findall(r"^\s*deviceName\s*=\s*(.+)$", probe.stdout, re.MULTILINE)
    if probe.returncode or not names:
        raise RuntimeError(f"No physical Vulkan GPU detected: {(probe.stderr or probe.stdout)[-1500:]}")
    print("Cloud Vulkan GPU: " + ", ".join(names), flush=True)
    preferences = json.loads((job / "spec.json").read_text(encoding="utf-8"))["preferences"]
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
    import numpy as np
    from .vulkan_model import RECEPTIVE_FIELD, VulkanA2

    indices = os.environ.get("PARANAM_VULKAN_DEVICES", "").strip()
    for device in ([int(index) for index in indices.split(",")] if indices else [None]):
        frames = 128
        model = VulkanA2(3, frames, 1, 1., device=device)
        output = model.forward(np.zeros((1, model.count), dtype=np.float32),
                               np.zeros((1, frames + RECEPTIVE_FIELD), dtype=np.float32))
        gradient = model.backward(np.ones_like(output))
        if not (np.isfinite(output).all() and np.isfinite(gradient).all()):
            raise RuntimeError(f"Vulkan A2 compute probe failed on {model.device}")
        print(f"Vulkan A2 forward/backward probe passed on {model.device}", flush=True)


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    env = runtime_environment(job)
    os.execve(sys.executable, [sys.executable, "-m", "paranam.remote_worker", str(job)], env)
