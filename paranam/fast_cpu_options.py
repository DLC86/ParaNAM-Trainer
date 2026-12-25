"""Torch-free Fast CPU configuration shared by the GUI and native worker."""

# fast_cpu_vulkan: run the A2 passes and the MRSTFT gradient on a Vulkan GPU (experimental, falls back to the CPU).
# fast_cpu_vulkan_16bit: with Vulkan, 16-bit GPU memory and packed fp16 math when supported.
# fast_cpu_vulkan_on_device is retained solely for old project/job fingerprints. The Vulkan worker
# automatically attempts device residency, regardless of the stored value.
MAC_VULKAN_DEVICES = {"kosmickrisp": "KosmicKrisp GPU", "moltenvk": "MoltenVK GPU"}
VULKAN_TRAINING_DEVICES = ("vulkan", *MAC_VULKAN_DEVICES)
# An external program that trains from the same frozen job as the native engines (see bolt_training.py).
BOLT_DEVICE = "bolt"
NATIVE_TRAINING_DEVICES = ("fast_cpu", *VULKAN_TRAINING_DEVICES, BOLT_DEVICE)

FAST_CPU_DEFAULTS = dict(fast_cpu_mrstft="auto", fast_cpu_mrstft_residual=False,
                         fast_cpu_threads=0, fast_cpu_profile=False, fast_cpu_autotune=True,
                         fast_cpu_vulkan=False, fast_cpu_vulkan_16bit=True,
                         fast_cpu_vulkan_mrstft_residual=False, fast_cpu_vulkan_on_device=False,
                         fast_cpu_vulkan_async_validation=False, fast_cpu_vulkan_double_buffer=True)
FAST_CPU_MRSTFT_CHOICES = ("auto", "native-audiofft", "native-pffft", "numpy")

CLOUD_TRAINING_DEVICES = ("kaggle", "colab", "colab_auto")


def uses_cloud_vulkan(preferences):
    return (preferences.get("device") in CLOUD_TRAINING_DEVICES
            and preferences.get("cloud_training_engine") == "vulkan")


def uses_native_training(preferences):
    return preferences.get("device") in NATIVE_TRAINING_DEVICES or uses_cloud_vulkan(preferences)
