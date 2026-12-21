# ParaNAM Trainer 0.10.1

A major native training performance and workflow update since 0.10.0, with improvements to Vulkan GPU and Fast CPU training, new hardware benchmarks, advanced model options and capture/job management.

## Training and model options

- **16-bit GPU training is now enabled by default** for new training configurations. Supported Vulkan devices can use FP16 activations and BF16 layer gradients while retaining FP32 arithmetic on the conventional path. Existing explicitly saved precision choices are respected, and unsupported devices fall back safely. Packed FP16 arithmetic is not the default on NVIDIA GPUs.
- **A2 activation:** choose standard LeakyReLU or experimental NAM-compatible FastTanh across the supported training engines.
- **MRSTFT log-magnitude soft floor:** optional dBFS threshold to reduce the log-magnitude penalty in very quiet bins without changing the spectral convergence term. Fixed the spinbox's slow repeated stepping when clicking its arrows.
- **Trainable impulse response:** optional causal FIR after the A2, initialized as an identity filter with its first tap fixed. Shown only for static training, including Lite, Full and packed A2. Models export as Sequential NAM children (WaveNet + Linear), requiring a compatible player. Native training includes direct/FFT FIR acceleration and compatible fallbacks.
- **MRSTFT residual FFT (experimental - significantly slows down training):** separate opt-in options for Fast CPU and Vulkan, visible for the applicable engine. Uses double-precision target-spectrum preparation and residual FFT to improve magnitude-difference accuracy near convergence. Supports spectral convergence and the soft floor; remains off by default because it can significantly reduce throughput.
- Added a tooltip explaining Relative energy floor.
- Updated the factory and architecture presets to include the new defaults and kept existing job/project configurations compatible.

## Hardware optimization

- New on-demand **Vulkan GPU and Fast CPU hardware benchmarks** in Settings. They compare compatible native kernel/precision choices, execution strategies, CPU ISA, worker count and MRSTFT backends against the default paths, as applicable. Results include the measured performance gain over the default configuration, details of the selected settings and a reset option.
- Benchmarks use warm-up, repeated comparisons and numerical validation of candidates. Performance measurements run only on request, not when starting, resuming or running a training job.
- The selected hardware profile is saved locally for reuse across the app. Incompatible, missing or outdated profiles fall back to hardware defaults; Kaggle and Colab always use hardware defaults rather than the local PC's benchmark results. Deterministic training retains its reproducibility safeguards.
- Removed the per-job autotuning and MRSTFT backend selectors from Advanced Training Settings. Numerical safety checks and resource fallbacks remain active.
- Training logs show the actual precision, selected Vulkan kernel configuration and per-epoch throughput, even when no hardware benchmark has been run. Extended native and GPU kernel profiling helps diagnose bottlenecks.

## Vulkan GPU training

- Updated fused forward, backward and loss paths to reduce submissions, synchronization and CPU/GPU round trips. Deferred Vulkan barriers are now automatic, including for existing jobs and projects.
- Improved GPU-side waveform/ESR and MRSTFT processing, including whole-batch gradients, global normalization on split GPU batches, incomplete batches and reduced shared-weight gradient readback.
- Training audio can stay in VRAM automatically, with deduplicated inputs, shared Lite/Full allocations, GPU-side window extraction and adaptive partial capture caching. The allocator respects available GPU memory and preserves FP32 audio when 16-bit training is disabled.
- Improved GPU-resident conditioner and Adam paths for HyperA2 and FiLMA2, including single-width training and compatible multi-GPU configurations. Shared FiLMA2 parameters are updated once from combined gradients.
- Asynchronous host batch preparation and automatic VRAM double buffering for streamed data. VRAM prefetch is skipped when unnecessary (for example, when all audio is resident) or unsupported by the device/resource budget; no additional user setting is required.
- More efficient multi-GPU batch partitioning, gradient reduction and transfers, including resident training and MRSTFT. These improvements also apply to supported cloud Vulkan devices. Direct peer-to-peer GPU communication is not required.
- Extended backward kernel variants: split weight gradients, channel/tap tiling, weight layout and vectorization, adaptive samples per thread, hierarchical/subgroup reductions and independent forward/backward workgroups. Added optimized 16-channel native kernels.
- More efficient target-spectrum preparation/cache, MRSTFT FFT and overlap-add kernels, fused spectral operations and workgroup variants.
- Added compatible consecutive-window activation reuse paths, including resident training, with safeguards for loss boundaries, normalization and gradient equivalence. The conventional path remains available.
- Added packed FP16 and Cooperative Matrix kernel variants where supported, with numerical checks and conventional fallbacks. Benefits depend on the GPU, driver, model and selected hardware profile; not all devices support these arithmetic paths.
- Optional asynchronous CPU validation and Train ESR during Vulkan training, using epoch snapshots and adaptive fallback when CPU evaluation cannot keep up. Fixed Train ESR cadence with deferred barriers.

## Fast CPU training

- Updated the optimized upstream cpugrad convolution and gradient kernels while preserving A2 weight layout and compatibility. Added native 16-channel kernel support, tiled convolution and SIMD improvements.
- Additional native ISA variants (including AVX-512, SVE/SVE2 and experimental AMX paths where supported), with compatible selection and fallback.
- Reduced Python/native overhead with fused forward, MSE and backward paths, shared native buffers and improved gradient processing.
- Added persistent, bounded MRSTFT target-spectrum caching across compatible windows, batches, epochs and Lite/Full passes, with content-based invalidation and double-precision target preparation.
- Improved host batch preparation, physical-core-aware worker defaults and Lite/Full workload scheduling. Compatible consecutive-window activation reuse and long-IR FFT reuse reduce redundant computation.
- Asynchronous evaluation where CPU resources permit, with synchronous fallback to avoid competing with training.

## Checkpoints, ESR and training queue

- **Train ESR every N epochs** is available for parametric jobs (1–10); new jobs and the factory presets now default to every epoch, including when checkpoint selection is Lowest Validation ESR. Existing explicit intervals are preserved; changing the reporting cadence does not invalidate resumable checkpoints.
- Static jobs no longer calculate Train ESR, eliminating unnecessary evaluation.
- **Export best PNAM** evaluates missing Train ESR for the selected checkpoint before export. Improved late ESR handling and single-width native model exports.
- New best-checkpoint ESR scatter plot in the parametric job context menu. Select the controls for the X and Y axes and switch between Full and Lite. Validation and Train ESR use the same colors as the ESR history chart, with point size and hover details conveying the individual errors. The chart refreshes as newer best checkpoints become locally available during training.
- Static training batches now support Pause, Stop, Resume and Retrain for individual jobs as well as the entire batch. Pausing an individual job does not pause its siblings, and batch-wide actions update individual job statuses.
- Improved runtime-setting handling when resuming older checkpoints.

## Capture page

- Filter the capture list by a selected control value (less than, greater than or equal to), capture status and presence of warnings. Filtering changes the displayed list, not the underlying capture plan.
- Compact, aligned filter, Order and Passes controls with consistent selector heights and clearer capture-progress feedback.

## Reliability, compatibility and packaging

- Fixed resident Vulkan audio memory budgeting, loss of FP32 precision in the audio cache when mixed precision is disabled, runtime options on resume, and missing/late ESR handling (issue #36).
- Improved native audio prefetch routing, single-width export, checkpoint/resume handling and legacy preset compatibility.
- Expanded native numerical, gradient, training, checkpoint, UI and hardware benchmark coverage, including optimization ablations. Physical-device performance varies; software Vulkan CI does not establish a speedup on real GPUs.
- Updated build/test GitHub Actions, build provenance and native dependency inventories, including resolved trainer and cpugrad sources. Removed the separate macOS 26 check from ordinary CI while retaining it in the manual macOS workflow.
- Version-specific, attested draft installer builds can refresh the 0.10.1 draft from development branches or main; already-published release assets are protected. The published 0.10.0 downloads and signed manifest remain unchanged.
