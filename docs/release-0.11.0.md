# ParaNAM Trainer 0.11.0

Changes since the public [v0.10.2](https://github.com/DLC86/ParaNAM-Trainer/releases/tag/v0.10.2). This release replaces the training backend, adds configurable HyperNetwork activations, improves training performance and reproducibility, and consolidates the shared native code. It includes the intervening 0.10.3 development work.

## Native training engine and device support

- Training now uses **PNAM-Engine** with the MIT-licensed **cpugrad-PNAM** (cpugrad CPU graphs and gpugrad Vulkan) as pinned dependencies, rather than the separate Fast CPU, Vulkan A2 and PyTorch training engines.
- CPU, GPU, Kaggle and Colab all use the same native training backend. Auto uses the matching benchmark recommendation when available, otherwise prefers a usable GPU and falls back to CPU. Legacy device selections are migrated explicitly.
- GPU training uses the system Vulkan driver rather than a separate CUDA, ROCm or PyTorch Metal training runtime. macOS supports MoltenVK and, on eligible Apple Silicon systems, KosmicKrisp; the actual driver is reported.
- Kaggle and Colab use the bundled native Linux Vulkan library. Fixed cloud worker dependency imports, compatibility of transferred checkpoints, remote progress and epoch logs, and the automatic Colab controller.
- Static A2, HyperA2, FiLMA2 Linear and FiLMA2 Neural support native training, including Full + Lite, Full only and Lite only, the applicable loss options, trainable FIR, and existing optimizer/scheduler settings.
- Moved training windows, exact epoch schedules, native CPU worker pool, parameter storage, native host/GPU steps and block dispatch into the engine; eliminated the redundant Python-driven training loops and retired the separate Fast CPU backend. Native paths handle streamed, resident, partial-batch, profiled, multi-GPU and dynamic-loss configurations.
- Removed the managed NVIDIA download/installer task and obsolete CUDA/ROCm runtime components; old managed GPU installations are cleaned up safely. PyTorch is still included for model preparation, legacy checkpoint handling, evaluation and export; the app is not yet a Python-free native desktop.

## HyperNetwork activations and model compatibility

- New **HyperNetwork activations** selector in Advanced training settings. Fixed activations: LeakyReLU, ReLU, SiLU, Softplus, GELU, Tanh, Fasttanh, Mish, ELU and Sine.
- Added six trainable activation families: LearnablePReLU, ParametricSwish, ParametricSoftplus, AdaptiveTanh, Rational and Spline. Their coefficients are learned, checkpointed and serialized together with the hidden-layer weights; output layers remain linear.
- The architecture's concrete activation is selected automatically when switching architectures instead of showing an “architecture default” entry. LeakyReLU is the default for new HyperA2 and FiLMA2 Neural recipes; historical jobs and explicit selections retain their saved activation.
- Native CPU and Vulkan conditioner forward/backward paths support the alternative activations, including learnable coefficients. Shared activation primitives live with the MIT-licensed compute backend. Native Compare/playback and exported models support the activation metadata across the three width configurations; compatible player/runtime updates are maintained in the respective repositories.
- Validated activation aliases, slope bounds, gradients, export layout, preset defaults and training fingerprints; corrected legacy default and parameter-serialization regressions.

## Training speed, memory and losses

- Shared Full+Lite Vulkan context and joint acoustic step; independent conditioners can use the same packed context. Removed redundant acoustic weight-buffer copies, target staging and unnecessary kernel overhead.
- Reused packed command recordings across captures, improved residency budgeting and recording-cache sizing, retained validation audio in VRAM when appropriate, and isolated prediction recordings. Added optional FP16 resident audio storage.
- Restored upstream nam-cpu-trainer and Bolt reference paths/defaults for acoustic kernels; uniform weights enabled by default. Added native SIMD/CPU tuning, native benchmark rounds, and gradient scratch reuse for different tensor shapes.
- GPU MRSTFT supports direct spectral loss, CPU fallback, residual FFT, optional resident target FFT caching and cached/mixed batches. GPU FIR and MRSTFT can be fused; optional fused level loss and GPU trainable FIR paths are available.
- New **MRSTFT spectral convergence** toggle, enabled by default, independent of residual FFT (opt-in). Disabling convergence uses log-magnitude MRSTFT alone. Native waveform, level and spectral loss handling supports short final batches.
- Resident parametric GPU training, GPU HyperA2/FiLM conditioners, GPU Adam/AdamW including coupled Adam weight decay, asynchronous Adam, host prefetch, double buffering, activation reuse and CPU validation overlap are selectable/profiled where supported. Multi-GPU training supports partition balancing and preserves the proper loss/optimizer state when batch shapes change.
- Improved CPU spectral fallback and native gradient aggregation; reduced unused GPU work and timing overhead. Fixed per-capture HyperA2 validation weights, exact Adam state at resident-to-short-batch transitions, and CPU/GPU and split-device numerical parity.
- Synthetic mute captures offer a configurable loss weight and a choice between the 0.10.2-compatible MSE (default for new jobs) and reference-normalized ESR. Existing frozen jobs retain their selected objective.

- Retrain restores effective frozen loss, optimizer, clipping, architecture, mute and seed settings instead of trusting duplicate historical preference fields; unchanged LR clocks survive reopening and queueing. New specs are checked for consistency, and the worker logs discrepancies and the effective recipe. Regression coverage includes reopening and editing a multi-capture job with the A2 update-based learning-rate schedule.

## Optional training strategies inspired by Popstar

- Advanced training settings now include **Capture combinations per batch** (1, 2, 4, 8 or Max), **Learning rate scheduler** (original exponential, duration-based exponential, cosine or constant), and **Weight averaging** (Off, EMA or SWA).
- Mixed capture batches shuffle across the epoch, retain the original windows and update count, and keep synthetic mute windows separate. The native optimizer accumulates capture-normalized gradients before one Adam update.
- Duration-based schedules support configurable final LR and **LR warm-up** (3% default); new runs schedule each update against the planned duration, reading the current epoch target at each epoch. EMA tracks optimizer updates with adaptive decay; SWA averages second-half epoch snapshots. Validation and export use the averaged weights, while checkpoints preserve the live optimizer and averaging state.
- Optional **Adaptive gradient clipping** tracks the gradient norm of each independent width (one shared group for FiLM), preserving the fixed clip as an upper limit. The original training choices remain the defaults.
- Thanks to Popstar for sharing the comparative training experiment and the ideas behind mixed-capture batches, run-length-aware LR scheduling, EMA and adaptive gradient clipping. These are independently implemented for ParaNAM’s native backend. Mixed batches use capture-local loss (including MRSTFT) and weighted native gradient accumulation for one optimizer update, preserving the original mixed-batch objective. The experimental per-window/global-loss fast path is disabled after a reported convergence regression. Non-finite evaluation metrics or optimizer state now abort before replacing the last valid checkpoint. Native engine and compute dependency revisions are synchronized for all build targets.

## Benchmarking and hardware optimization

- Hardware optimization uses upstream reference defaults until a compatible profile is saved; tuning is explicit rather than performed implicitly during every training run. Profiles retain hardware/driver, workload, precision and geometry compatibility checks and can survive application updates when compatible.
- Added manual profile editing, including before running a benchmark, and Reset optimization to restore reference defaults. The optimizer measures supported alternatives against numerical parity instead of silently enabling incompatible combinations.
- Separated hardware tuning from read-only performance benchmarking. The performance benchmark measures the reference HyperA2/Bolt GPU workload for Full+Lite, Full and Lite in FP32 and FP16, warms up real CPU/GPU work before timing, reports throughput/spread and NVIDIA clocks where available, and does not overwrite optimization settings.
- Added selectable CPU SIMD/AMX, worker counts, GPU arithmetic/weight reads, shared context, GPU conditioner/Adam, audio residency/precision, FFT/cache, recording reuse, prefetch, double buffering, validation and multi-GPU choices, with applicability and compatibility checks. The benchmark includes native timing and reports measured gains against the reference baseline.

## Seeds, checkpoints, training logs and reliability

- New independent training jobs receive a random frozen seed by default; enabling Deterministic training exposes an editable fixed seed (historical defaults: static 0, parametric 938). Seeds, including member/batch-order offsets, are logged and saved in training metadata.
- For newly created native jobs, fixed-seed and random-seed training use the same optimized execution settings, without forcing strict serial arithmetic, disabling GPU optimization profiles, or changing the requested precision and worker count. Reproducibility requires the same hardware, software, driver and effective optimization settings; identical results across different environments are not guaranteed. Existing checkpoints retain the native execution policy with which they started.
- Fixed pause before the first epoch (initial checkpoint is saved), recovery and resume, legacy checkpoint migration and device transfer, and optimizer state continuity. Incompatible architecture changes still require a new training instance.
- Unified local and remote epoch summaries, including train/validation ESR, iteration rate, elapsed progress and ETA across resume; improved native progress metadata, step timing, MRSTFT-path reporting and effective GPU/activation/driver diagnostics.
- Expanded native training, spectral loss, single-width export, checkpoint migration, CPU/GPU parity, cached and partial-batch, determinism and GUI regression coverage.

## Captures and interface

- Portable capture dataset imports can use `"delay": "auto"` to detect audio alignment from timing impulses or consistent program correlation, save the resolved offset, and request a manual value for ambiguous recordings without modifying the original WAVs.
- Added a hidden Ctrl+Shift capture-subset queue shortcut for completed parametric captures; scoped the shortcut to its intended widgets and stabilized capture filters, selection rendering and Qt layout.
- Improved the hardware profile editor, training settings and native device labels, and preserved job-specific settings when changing presets or devices.

## Packaging, shared libraries and licensing

- Removed obsolete duplicate native training libraries from installers and unnecessary Qt Quick/QML, WebEngine, PDF and virtual keyboard payloads while retaining required Qt Widgets and Torch runtime modules. Removed the provenance-only duplicate capture WAV from the frozen app; playable capture audio remains included.
- Updated native engine build pins, Linux C++20 format support, stable Windows VS 2022 toolchain, macOS Vulkan-driver packaging/validation and cloud runtime packaging; combined native playback/training code is built against the same pinned dependencies. The release build pins and tracked submodules agree: PNAM-Engine `8d37f5b8` and cpugrad-PNAM `ae502e612`.
- Fixed the native worker pool for Apple libc++ on Intel and Apple Silicon, preserving parallel execution and barrier synchronization without requiring `std::jthread`.
- Removed the native engine's legacy `std::format` shim; loss specification numbers use portable, locale-independent round-trip formatting on macOS Monterey and other toolchains.
- Added frozen-bundle and compressed installer size diagnostics, platform-native playback/capture/training smoke tests, dependency inventories and exact-source installer provenance checks.
- Updated the combined application license to GPL-3.0-only, with Carmelo Di Lio (DLC86) credited for original ParaNAM Trainer contributions. The obsolete root MIT license file was removed; its full original upstream notice and other third-party attributions are preserved in THIRD_PARTY_NOTICES.md. Shared, independently licensed training primitives were consolidated into cpugrad-PNAM under MIT, with PNAM-Engine consuming those primitives.
- Continued the native migration groundwork: documented the C++/JUCE roadmap and trimmed the existing distribution. The planned native GUI/CLI and removal of the remaining Python/Torch dependencies are not completed in this release.

Thanks to Mike Oliphant (nam-cpu-trainer/cpugrad), Nicola / IllusionFpv (Bolt and cpugrad-PNAM) and the other contributors and upstream projects.

[Full comparison with v0.10.2](https://github.com/DLC86/ParaNAM-Trainer/compare/v0.10.2...main)
