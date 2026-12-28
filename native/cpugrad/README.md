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

- PARANAM_CPUGRAD_GPU_ARITHMETIC selects conventional, packed16, or
  packed_acc32, or cooperative_matrix. Packed convolution requires FP16
  storage and shader arithmetic. Cooperative matrix also requires Vulkan
  subgroup FP16 inputs with FP32 accumulators at 16 × 16 × 16. The benchmark checks predictions and the full gradient
  against conventional convolution at the same storage precision.
- PARANAM_CPUGRAD_PARAMETRIC_RESIDENT controls the single-GPU parametric
  session. HyperA2 and FiLM parameters, conditioner and acoustic gradients,
  Adam/AdamW moments, and weight updates stay in GPU memory. Full batches
  can use streamed or resident audio. The CPU receives gradient norms for
  global clipping and nonfinite checks, and synchronizes model state for
  validation, checkpoints, and fallback. Deterministic jobs, multi-GPU
  jobs, partial batches, and heterogeneous loss coefficients use ordinary
  training. The explicit benchmark checks full optimizer updates and
  confirms the speed comparison before saving the decision.
- PARANAM_CPUGRAD_DATA controls resident audio. The trainer checks the
  device budget, retries smaller capture subsets after allocation failures,
  and streams windows from RAM for captures outside the cache.
- PARANAM_CPUGRAD_PREFETCH and PARANAM_CPUGRAD_DOUBLE_BUFFER control
  asynchronous preparation and transfer slots for streamed batches.
- PARANAM_CPUGRAD_CONDITIONER, PARANAM_CPUGRAD_GPU_ADAM and
  PARANAM_CPUGRAD_ASYNC_ADAM control the optional parametric GPU passes.
- PARANAM_CPUGRAD_REUSE_ACTIVATIONS and PARANAM_CPUGRAD_REUSE_COMMANDS control
  adjacent-window and recorded-command reuse.
- PARANAM_CPUGRAD_GPU_IR enables the fused GPU path for trainable FIR.
  Full shared-weight batches can keep FIR and its gradients in the acoustic
  submission. The benchmark matches the configured tap count. Smaller or
  unsupported batches can use host FIR.
- PARANAM_CPUGRAD_GPU_LEVEL controls fused GPU level loss, including with
  the fused GPU FIR path.
- PARANAM_CPUGRAD_BALANCE controls the benchmark-selected multi-GPU partition.
- PARANAM_CPUGRAD_SPECTRA_CACHE controls the bounded FFT cache for resident
  target audio. Failed cache setup falls back to fresh spectra.

Use 0 or 1 for an explicit override. Otherwise the worker loads suitable
hardware benchmark results and uses defaults for unmeasured settings.
Hardware, loss, optimizer, and capture eligibility still apply. The
corresponding PARANAM_VULKAN_* aliases remain accepted.

The explicit benchmark reports Static, Parametric (HyperA2), and
Parametric (FiLM) profiles separately. The parametric cases follow the
legacy Vulkan acoustic shape order with native cpugrad implementations.
They compare each candidate with a reference, use alternating timing
blocks, and confirm a winning comparison before saving the choice.
Training reads the profile without timing alternatives.

The fused GPU MR-STFT supports direct and residual FFT. Unsupported batches
use the selected native CPU spectral loss while the acoustic network still runs on GPU.

The hardware benchmark reports individual CPU/GPU or baseline/candidate
timings for level loss, command reuse, resident audio, cached target FFTs,
upload buffering, host preparation, activation reuse, conditioner and Adam.
Level loss and command reuse can be selected from a compatible profile.
The worker loads these decisions without timing alternatives. It checks
capture, model and memory eligibility and falls back when a selected
optimization cannot handle the current job.

CPU SIMD libraries are built independently for AVX-512 on x86-64 and SVE/SVE2
on Linux ARM64 when the compiler supports them. AVX2/FMA and ARM NEON remain
the baseline. SVE uses a fixed 128-bit Eigen ABI and requires a matching
active OS vector length. PARANAM_CPUGRAD_CPU_ISA overrides the saved benchmark choice.
The loader checks CPU and OS feature support before opening a SIMD library.

On Linux x86-64 the optional AMX-BF16 outer product is compiled with isolated
target attributes. PARANAM_CPUGRAD_CPU_AMX controls it. Each worker requests
OS tile permission and falls back to SIMD for unsupported processors,
shapes, or operand ranges. The explicit benchmark checks its numerical
result and confirms a speed improvement before selecting it.
