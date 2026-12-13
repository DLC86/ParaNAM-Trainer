# Vulkan A2 engine (experimental)

An optional engine for the Fast CPU worker that runs the A2 forward and backward passes of a whole training batch on a Vulkan GPU. The worker keeps everything else on the CPU: the conditioner, the waveform and MRSTFT losses, Adam, checkpoints and export. The math, the serialized weight order and the receptive field are those of the Fast CPU library (Mike Oliphant's nam-cpu-trainer A2 with ParaNAM's conditioning fix). Each window has its own weights, so validation can mix captures in one batch. The engine is provided under GPL-3.0-only.

Build it with `python packaging/build_vulkan_a2.py`, which needs CMake, a C++17 compiler and the Vulkan SDK (`VULKAN_SDK` set, with glslc). The GLSL compute shaders in `shaders/` are compiled to SPIR-V and embedded in `paranam_vulkan_a2`, which is installed next to the Python package. At run time only the Vulkan loader and a driver with Vulkan 1.2 and 32- or 64-lane subgroup arithmetic are needed.

Select it with `PARANAM_FAST_CPU_ENGINE=vulkan` (default `cpu`). `PARANAM_VULKAN_DEVICE` picks a device by index (otherwise the first discrete GPU), `PARANAM_VULKAN_PROFILE=1` prints GPU time per kernel, and `PARANAM_VULKAN_VALIDATION=1` enables the Khronos validation layer.

Weight gradients are summed per block of 1024 samples and then across blocks in a fixed order, without atomics: results repeat bit for bit on the same device and driver. Against a float64 reference they are about two to three times closer than the Fast CPU library's, which accumulates each window in float32. Run `python -m pytest tests/paranam/test_vulkan_a2.py` to compare the engine with the Fast CPU library and to train a small job on both.
