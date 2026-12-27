# paranam_cpugrad

This engine backs all four training devices -- **GPU** (gpugrad Vulkan
backend), **CPU** (cpugrad kernels), **Kaggle** and **Colab** (the bundled
Linux GPU library). Legacy Vulkan/PyTorch-GPU selections map to GPU and
Fast CPU/PyTorch-CPU selections map to CPU. Automatic uses a compatible
benchmark result when available, otherwise prefers GPU.

Native training engine built on the [ParaNAM cpugrad fork](https://github.com/DLC86/cpugrad-PNAM)
(branch `pnam`, based on IllusionFpv's upstream branch and pinned in
`packaging/build_cpugrad.py`): the header-only
`cpugrad` CPU kernels and, when the Vulkan SDK is available, the `gpugrad`
Vulkan backend (GLSL kernels compiled with glslc and embedded as SPIR-V).

Build it with `python packaging/build_cpugrad.py` from the repository root.
The script fetches the exact pinned source (with recursive submodules) into
`build/cpugrad-pnam`, configures this directory with `-DCPUGRAD_DIR` pointing
there, and installs the DSO next to the Python package
(`paranam/libparanam_cpugrad.so`, `paranam/paranam_cpugrad.dll`,
`paranam/libparanam_cpugrad.dylib`). `packaging/build.py` builds it for
installers, and `packaging/build_vulkan_a2.py` chains it so the test, cloud
and installer workflows compile it without workflow changes. On Linux GPU
builds it also stages `libparanam_cpugrad.so` plus the harvested licenses
into `build/cloud-vulkan/`, which is how the Kaggle/Colab source bundle
(`paranam/cloud_vulkan.py`, `paranam/remote_training.py`) receives it.

GPU selection mirrors upstream's `CPUGRAD_GPU`: `PARANAM_CPUGRAD_GPU=AUTO`
(default; gpugrad when the SDK is found, CPU-only otherwise), `ON`, or
`OFF`; `--gpu`/`--required` flags do the same for one run. Release builds
set `PARANAM_REQUIRE_VULKAN=1`, which requires the GPU build. Windows
delay-loads `vulkan-1.dll`, so the library still loads (CPU engine) on
machines without a Vulkan loader; Linux/macOS dlopen it at run time.

`engine.cpp`/`engine.h` are the real engine: the C ABI in `engine.h`
(CPU `a2_*`/`mrstft_*`/`adam_update` surface plus the GPU
`pnam_gpu_create[_ex]`/`add_side`/`forward`/`backward`/`step` engine),
consumed by `paranam/gpugrad_model.py`. CMake defines
`PARANAM_CPUGRAD_GPU` (1 when gpugrad is linked, 0 for CPU-only builds),
`PNAM_CPUGRAD_NO_GPU` for CPU-only builds (the engine's own guard: GPU
entry points then report that clearly instead of pretending to run) and
`PARANAM_CPUGRAD_PIN` (the pinned source revision, as a string literal).
`pnam_cpugrad_version()` returns `const char*`; `pnam_cpugrad_has_gpu()`
is 1 only in GPU builds (the Kaggle/Colab probe refuses CPU-only DSOs).

For GPU runs, the C ABI can keep a packed training-audio array in each
gpugrad data buffer with `pnam_gpu_set_training_data`; subsequent
`pnam_gpu_step_resident` calls supply only input/target offset pairs. The
data budget query is deliberately conservative, and allocation failure keeps
the streamed host path available. Resident batches use the same waveform and
direct MR-STFT loss paths as streamed batches, including shared global norms
when a batch is split across devices.

Optional paths are selected alongside cpugrad's regular training step:

- `PARANAM_CPUGRAD_DATA=1` keeps training audio resident when supported.
- `PARANAM_CPUGRAD_PREFETCH=1` enables asynchronous host batch preparation.
- `PARANAM_CPUGRAD_DOUBLE_BUFFER=1` compares ordinary uploads with two transfer
  slots on a separate Vulkan queue. If supported and faster, the slots
  overlap the upload of the next streamed batch with the current GPU step.
- `PARANAM_CPUGRAD_CONDITIONER=auto` compares CPU and GPU forward/backward for
  HyperA2 and FiLM on the first real control vector.
- `PARANAM_CPUGRAD_REUSE_ACTIVATIONS=auto` preserves the old activation-reuse
  policy. It tests joining consecutive windows, including mixed batches.
- `PARANAM_CPUGRAD_GPU_ADAM=auto` compares three trial updates using the first
  real gradient of eligible single-GPU HyperA2 and FiLM jobs.
- `PARANAM_CPUGRAD_ASYNC_ADAM=0` keeps benchmark-selected GPU Adam synchronous.
- `PARANAM_CPUGRAD_GPU_LEVEL=1` enables GPU calculation of the level loss
  for acoustic models without a trainable IR. Use `0` for CPU calculation.
  Without an override, a matching hardware profile selects the path.
- `PARANAM_CPUGRAD_REUSE_COMMANDS=0` disables reuse of acoustic GPU recordings.
- `PARANAM_CPUGRAD_BALANCE=0` keeps the original multi-GPU batch partition.
- `PARANAM_CPUGRAD_SPECTRA_CACHE=auto` compares cached and freshly computed
  target FFTs for resident audio. The cache uses a bounded amount of VRAM.

Use `0` to disable any option. Both GPU conditioner and GPU Adam must agree
with the CPU reference and be at least 3% faster even when explicitly
enabled. The corresponding `PARANAM_VULKAN_*` aliases are still accepted
when the cpugrad setting is absent, including `PARANAM_VULKAN_HYPER` and
`PARANAM_VULKAN_FILM` for conditioner and Adam.

The fused GPU MR-STFT supports direct and residual FFT. Unsupported batches
use the selected native CPU spectral loss while the acoustic network still runs on GPU.

The hardware benchmark reports individual CPU/GPU or baseline/candidate
timings for level loss, command reuse, resident audio, cached target FFTs,
upload buffering, host preparation, activation reuse, conditioner and Adam.
Level loss and command reuse can be selected from a compatible profile.
The worker still measures the options whose benefit depends on the real
capture set, model or multi-GPU partition.
