"""Torch-free Fast CPU configuration shared by the GUI and native worker."""

# fast_cpu_vulkan: run the A2 passes and the MRSTFT gradient on a Vulkan GPU (experimental, falls back to the CPU).
# fast_cpu_vulkan_16bit: with Vulkan, 16-bit GPU memory and packed fp16 math (faster, experimental).
# fast_cpu_vulkan_on_device: with Vulkan on one GPU, HyperA2's conditioner and Adam run on the GPU too, and the
# training audio stays there (faster, experimental).
MAC_VULKAN_DEVICES = {"kosmickrisp": "KosmicKrisp GPU", "moltenvk": "MoltenVK GPU"}
VULKAN_TRAINING_DEVICES = ("vulkan", *MAC_VULKAN_DEVICES)
NATIVE_TRAINING_DEVICES = ("fast_cpu", *VULKAN_TRAINING_DEVICES)

FAST_CPU_DEFAULTS = dict(fast_cpu_mrstft="native-audiofft", fast_cpu_threads=0, fast_cpu_profile=False,
                         fast_cpu_vulkan=False, fast_cpu_vulkan_16bit=False,
                         fast_cpu_vulkan_on_device=False)
FAST_CPU_MRSTFT_CHOICES = ("native-audiofft", "native-pffft", "numpy")

CLOUD_TRAINING_DEVICES = ("kaggle", "colab", "colab_auto")


def uses_cloud_vulkan(preferences):
    return (preferences.get("device") in CLOUD_TRAINING_DEVICES
            and preferences.get("cloud_training_engine") == "vulkan")


def uses_native_training(preferences):
    return preferences.get("device") in NATIVE_TRAINING_DEVICES or uses_cloud_vulkan(preferences)
