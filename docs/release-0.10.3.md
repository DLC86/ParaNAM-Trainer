## Vulkan training and hardware optimization

- Added optional uniform-buffer weight reads for conventional arithmetic, with the original storage-buffer implementation retained and a per-layer fallback for oversized weight blocks.
- Added read-only restricted weight accesses and optional aligned vector loads for activations and input gradients, including FP16 activation and BF16 gradient storage. Scalar loads remain available.
- Added an AMD Mesa RADV-specific weight-gradient tiling default; the benchmark can still select other supported variants.
- Added an alternative shared-input Dense kernel for the GPU conditioner, with a separate forward/gradient benchmark and exact-geometry profile selection.
- The hardware optimization benchmark measures the new alternatives without changing the configured arithmetic precision. Existing numerical acceptance limits remain unchanged.
- The Vulkan benchmark now measures the packed static FP32 Lite and Full shapes first, including Lite, and reserves its final budget for the Dense conditioner benchmark instead of letting Dense consume the acoustic tuning time.
- Static Vulkan training now overlaps CPU validation ESR with the next epoch by default, with adaptive fallback to GPU ESR; parametric validation remains opt-in and explicit settings still override the default.
- Fused Vulkan steps skip the unused RMS-level dispatch for losses that do not use it, and GPU timestamp results are read only when timings are requested instead of after every static step.
- Fused static Vulkan steps upload one shared weight vector per width instead of replicating it for every window (`W.stride=0` command variants for streamed, resident, split and prefetch steps; per-window weights keep the replicated upload). `PARANAM_VULKAN_SHARED_WEIGHTS=0` restores the old upload for A/B measurement.
- Residual MRSTFT with resident target spectra is now the static Vulkan default, with exact resident-offset cache lookup instead of stacking and hashing targets every step; the native cache still falls back to dual-real FFT when its budget does not fit, parametric training stays opt-in, and `PARANAM_VULKAN_MRSTFT_RESIDUAL=0` opts out.
- Optional second compute queue for Lite/Full overlap: `PARANAM_VULKAN_DUAL_QUEUE=1` submits the Full width on queue index 1 of the compute family when available, falling back to the single queue otherwise. Default off pending per-GPU measurement.

Thanks to Mike Oliphant and the nam-cpu-trainer/cpugrad project for the upstream optimization ideas.


## Hardware profiles and maintenance

- Added an editor for manually selecting saved hardware-benchmark choices using descriptive labels.
- Compatible CPU and Vulkan profiles now survive application updates; GPU driver and exact workload checks remain in place.
- Stabilized the bit-exact split-batch regression test by disabling autotuning only in that test.
- Updated the combined application's GPL-3.0 license, preserved the original MIT notice and expanded third-party attribution and packaged license notices.
