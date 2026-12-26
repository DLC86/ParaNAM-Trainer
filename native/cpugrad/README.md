# paranam_cpugrad

This engine backs all four training devices -- **GPU** (gpugrad Vulkan
backend), **CPU** (cpugrad kernels), **Kaggle** and **Colab** (the bundled
Linux GPU library). Legacy Vulkan/PyTorch-GPU selections map to GPU and
Fast CPU/PyTorch-CPU selections map to CPU; there is no Automatic device.

Native training engine built on [IllusionFpv's cpugrad fork](https://github.com/IllusionFpv/cpugrad)
(branch `pnam`, pinned in `packaging/build_cpugrad.py`): the header-only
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

MR-STFT residual: gpugrad's GPU spectral term is always the residual-FFT
formulation. The user's residual checkbox is authoritative, so the
Python layer never puts a spectral weight (`coeffs[3]`) into a GPU step
while the checkbox is off; the spectral gradient is computed by the
direct (or, when requested, residual) `mrstft_*` states of this same
DSO. See `PnamGpuOptions.mrstft_residual` in `engine.h`.
