"""Torch-free training configuration shared by the GUI and native worker.

Final device model: exactly four training devices.

* ``gpu`` -- cpugrad GPU engine (Vulkan/gpugrad) on this computer
* ``cpu`` -- cpugrad CPU engine on this computer
* ``kaggle`` -- Kaggle notebook, cpugrad GPU engine
* ``colab_auto`` -- Colab notebook (automatic controller), cpugrad GPU
  engine; the menu label is simply "Colab"

Every legacy device value maps onto one of these, explicitly (the mapping
is reported to the user/log, never applied silently to a frozen job):

* ``vulkan``, ``kosmickrisp``, ``moltenvk``, PyTorch ``gpu``/``cuda``/``mps``
  and the legacy ``fast_cpu_vulkan`` flag -> ``gpu``
* ``fast_cpu``, PyTorch ``cpu`` -> ``cpu``
* ``kaggle`` -> ``kaggle``
* ``colab`` (manual notebook), ``colab_auto`` -> ``colab_auto``

``auto``/Automatic is not a device any more: it resolves to ``gpu`` when a
cpugrad library built with the GPU backend is present and to ``cpu``
otherwise -- a CPU-only DSO is present on every install, so its mere
presence must not resolve Automatic to a GPU it cannot run (see
``resolve_automatic_device``).
"""

# Legacy macOS driver choices, retained only to label/migrate old jobs.
MAC_VULKAN_DEVICES = {"kosmickrisp": "KosmicKrisp GPU", "moltenvk": "MoltenVK GPU"}

GPU_TRAINING_DEVICES = ("gpu",)
CPU_TRAINING_DEVICES = ("cpu",)
# Historical name: "does this run on the Vulkan GPU?" now means the
# cpugrad GPU device.  Legacy values are migrated before use.
VULKAN_TRAINING_DEVICES = GPU_TRAINING_DEVICES
VULKAN_TRAINING_DEVICES_LEGACY = ("vulkan", *MAC_VULKAN_DEVICES)
NATIVE_TRAINING_DEVICES = ("gpu", "cpu")
CLOUD_TRAINING_DEVICES = ("kaggle", "colab_auto")
TRAINING_DEVICES = ("gpu", "cpu", "kaggle", "colab_auto")
DEVICE_LABELS = {"gpu": "GPU", "cpu": "CPU", "kaggle": "Kaggle", "colab_auto": "Colab"}

LEGACY_DEVICE_MAP = {
    "vulkan": "gpu", "kosmickrisp": "gpu", "moltenvk": "gpu",
    "cuda": "gpu", "mps": "gpu", "gpu": "gpu",
    "fast_cpu": "cpu", "cpu": "cpu",
    "kaggle": "kaggle", "colab": "colab_auto", "colab_auto": "colab_auto",
}


def canonical_device(device, preferences=None):
    """Map a saved/legacy device value to the four-device model.

    Returns ``(device, note)``; ``note`` is None when the value was already
    canonical with the same meaning, else a migration note the caller must
    surface (log/UI), never swallow.  ``auto`` is returned unresolved.
    """
    if device == "auto":
        return "auto", None
    mapped = LEGACY_DEVICE_MAP.get(device)
    if mapped is None:
        raise ValueError(f"Unknown training device: {device!r}")
    if device in MAC_VULKAN_DEVICES:
        return mapped, (f"{MAC_VULKAN_DEVICES[device]} is no longer a separate "
                        "device; using GPU (cpugrad) with the system Vulkan driver")
    if device == "vulkan":
        return mapped, "Vulkan GPU now runs on the cpugrad GPU backend"
    if device == "fast_cpu":
        return mapped, "Fast CPU now runs on the cpugrad CPU backend"
    if device == "colab":
        return mapped, ("Manual Colab notebooks are removed; using the automatic "
                        "Colab controller (cpugrad GPU)")
    if device in ("cuda", "mps"):
        return mapped, f"PyTorch {device.upper()} training is removed; using GPU (cpugrad)"
    return mapped, None


def resolve_automatic_device(preferences=None):
    """Automatic resolves into the four devices; it is not a fifth choice."""
    from . import gpugrad_model
    from .vulkan_model import training_device_available
    # GPU availability, not DSO presence: the CPU-only cpugrad build
    # (CI, CPU-only installs) exports no GPU backend, so resolving
    # Automatic to "gpu" there sent the worker at an accelerator that
    # does not exist.  gpu_available() probes the built-in backend.
    return "gpu" if gpugrad_model.gpu_available() or training_device_available() else "cpu"


def migrate_preferences(preferences, *, resolve_auto=True):
    """Canonicalize a preferences dict in place; return migration notes.

    ``resolve_auto=False`` keeps a legacy Automatic value untouched: the
    queue controller resolves it at start (GPU first, CPU fallback on
    failure), so merely loading a workspace/snapshot must not silently
    pin it to whichever backend happens to be present on this machine.
    The GUI attach and the worker resolve it explicitly, with a note.
    """
    notes = []
    device = preferences.get("device", "gpu")
    if device == "auto" and not resolve_auto:
        pass
    elif device == "auto":
        resolved = resolve_automatic_device(preferences)
        preferences["device"] = resolved
        notes.append(f"Automatic device resolved to {DEVICE_LABELS[resolved]} "
                     f"({resolved}, cpugrad backend)")
        device = resolved
    else:
        mapped, note = canonical_device(device, preferences)
        preferences["device"] = mapped
        if note:
            notes.append(note)
        device = mapped
    advanced = preferences.get("advanced_training") or {}
    if device == "cpu" and advanced.get("fast_cpu_vulkan") is True:
        preferences["device"] = "gpu"
        notes.append("Legacy Fast CPU + Vulkan option now selects GPU (cpugrad)")
    if preferences.get("cloud_training_engine") not in (None, "vulkan"):
        preferences["cloud_training_engine"] = "vulkan"
        notes.append("Cloud PyTorch (CUDA) training is removed; Kaggle/Colab "
                     "now run the cpugrad GPU backend")
    return notes


# fast_cpu_vulkan: legacy flag, migrated to the GPU device (see above).
# fast_cpu_vulkan_16bit: with the GPU engine, 16-bit GPU memory when supported.
# fast_cpu_vulkan_on_device is retained solely for old project/job fingerprints.
FAST_CPU_DEFAULTS = dict(fast_cpu_mrstft="auto", fast_cpu_mrstft_residual=False,
                         fast_cpu_threads=0, fast_cpu_profile=False, fast_cpu_autotune=True,
                         fast_cpu_vulkan=False, fast_cpu_vulkan_16bit=True,
                         fast_cpu_vulkan_mrstft_residual=False, fast_cpu_vulkan_on_device=False,
                         fast_cpu_vulkan_async_validation=False, fast_cpu_vulkan_double_buffer=True)
FAST_CPU_MRSTFT_CHOICES = ("auto", "native-audiofft", "native-pffft", "numpy")


def uses_cloud_vulkan(preferences):
    """Cloud jobs always run the cpugrad GPU backend now.

    A saved ``cloud_training_engine="pytorch"`` migrates to the cpugrad GPU
    backend (reported by migrate_preferences); it no longer selects a
    PyTorch cloud worker.
    """
    device = preferences.get("device", "gpu")
    if device == "auto":
        return False
    mapped, _ = canonical_device(device, preferences)
    return mapped in CLOUD_TRAINING_DEVICES


def uses_native_training(preferences):
    device = preferences.get("device", "gpu")
    if device == "auto":
        return True  # resolves to GPU or CPU, both native cpugrad
    mapped, _ = canonical_device(device, preferences)
    return mapped in TRAINING_DEVICES
