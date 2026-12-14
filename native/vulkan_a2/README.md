# Vulkan A2 engine (experimental)

An optional engine for the Fast CPU worker that runs the A2 forward and backward passes of a whole training batch on a Vulkan GPU, and the gradient of the batch MRSTFT loss. The worker keeps everything else on the CPU: the conditioner, the waveform losses, Adam, checkpoints and export. The math, the serialized weight order and the receptive field are those of the Fast CPU library (Mike Oliphant's nam-cpu-trainer A2 with ParaNAM's conditioning fix). Each window has its own weights, so validation can mix captures in one batch. The engine is provided under GPL-3.0-only.

Build it with `python packaging/build_vulkan_a2.py`, which needs CMake, a C++17 compiler and the Vulkan SDK (`VULKAN_SDK` set, with glslc; `python packaging/install_vulkan_sdk.py DIR` installs the pinned SDK version, as CI does). The GLSL compute shaders in `shaders/` are compiled to SPIR-V and embedded in `paranam_vulkan_a2`, which is installed next to the Python package. `packaging/build.py` builds it too when the SDK is there; the Windows and Linux installer workflows require it (`PARANAM_REQUIRE_VULKAN=1`) and check that the frozen bundle contains it. There is no macOS build: the option is hidden there. At run time only the Vulkan loader and a driver with Vulkan 1.2, subgroup arithmetic (4 to 64 lanes) and 32 KB of compute shared memory are needed.

It is off by default. Select **Vulkan GPU** as the Training device on Windows or Linux; `PARANAM_FAST_CPU_ENGINE=vulkan` or `cpu` overrides that choice for development. If the library or a suitable GPU is missing, the worker says why in the log and trains on the CPU. The MRSTFT gradient then runs on the GPU too, unless `PARANAM_VULKAN_MRSTFT=cpu`; it is the same computation as `spectral_gradient` in `paranam/fast_cpu_loss.py`, with a radix-2 float32 FFT in shared memory, and agrees with the NumPy and native CPU versions as closely as they agree with each other. `PARANAM_VULKAN_DEVICE` picks a device by index (otherwise the first discrete GPU, else the first integrated one; software devices such as Mesa's lavapipe are slower than the Fast CPU library and are only used when asked for by index), `PARANAM_VULKAN_DEVICES=0,1` splits each training batch across several GPUs with the same results as one, `PARANAM_VULKAN_PROFILE=1` prints GPU time per kernel (`=layers` times every dispatch alone, per kernel and layer, with a barrier after each), and `PARANAM_VULKAN_VALIDATION=1` enables the Khronos validation layer. `PARANAM_VULKAN_WGRAD_SPLIT=0` runs each layer's weight gradient as one workgroup per chunk instead of one per tap (same results, for timing only).

Weight gradients are summed per block of 1024 samples and then across blocks in a fixed order, without atomics (within a block, with subgroup additions, or through shared memory on subgroups narrower than 64 lanes at the Full width, which was faster on an NVIDIA T4, and always on subgroups narrower than 32 lanes): results repeat bit for bit on the same device and driver. Against a float64 reference they are about two to three times closer than the Fast CPU library's, which accumulates each window in float32. Run `python -m pytest tests/paranam/test_vulkan_a2.py` to compare the engine with the Fast CPU library and to train a small job on both.

CI runs `tests/paranam/test_vulkan_a2.py` on lavapipe (`vulkan-engine` job in `.github/workflows/paranam-tests.yml`), so the engine's results are checked on every change without a GPU. Measured on HyperA2 training (batch 16, hypernetwork 32x32, rank 4), in training iterations per second:

| Engine | Hardware | it/s |
| --- | --- | --- |
| Fast CPU library | desktop CPU | 7.9 |
| PyTorch (ROCm) | AMD RX 7600 | 9.7 |
| PyTorch (CUDA) | NVIDIA T4 | 9.0 |
| Vulkan engine | NVIDIA T4 | 24-27 |
| Vulkan engine | 2 x NVIDIA T4, one batch split | 44.7 |
| Vulkan engine | AMD RX 7600 | 58-61 |
| Vulkan engine | NVIDIA L4 | 64 |
