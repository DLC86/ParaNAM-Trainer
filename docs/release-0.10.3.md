## cpugrad engine and the four training devices

- Training now runs on the native **cpugrad** engine (IllusionFpv's `pnam`
  fork of Mike Oliphant's cpugrad, pinned at build time): the gpugrad Vulkan
  backend for GPU training and the cpugrad CPU kernels for CPU training,
  including on Kaggle and Colab via the bundled Linux
  `libparanam_cpugrad.so`.
- There are exactly four training devices: **GPU**, **CPU**, **Kaggle** and
  **Colab**. The Automatic device is removed. Legacy selections migrate:
  Vulkan GPU and PyTorch GPU become GPU; Fast CPU and PyTorch CPU become CPU.
- The separate Vulkan A2 engine and the PyTorch CUDA/ROCm/Metal training
  devices are removed, along with the optional NVIDIA/CUDA runtime download
  and installer task. No CUDA or ROCm libraries are bundled or downloaded;
  GPU training uses the system Vulkan driver. PyTorch remains only for
  checkpoint evaluation, export and playback/compare model handling.
- Advanced training settings gain an explicit **MRSTFT spectral
  convergence** checkbox, on by default (the historical ParaNAM loss).
  Unchecking it trains with log-magnitude MRSTFT only, on GPU, CPU,
  Kaggle and Colab; it is independent of the opt-in MRSTFT residual FFT.

The Vulkan A2 optimization notes below describe the engine this replaces and
are retained as development history.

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
- Residual MRSTFT with resident target spectra now uses exact resident-offset cache lookup instead of stacking and hashing targets every step when explicitly enabled; it remains opt-in and off by default after RTX 4060 measurement showed it significantly slower.
- Backward pass memory-traffic defaults, from RTX 4060 profiling (Full backward was the majority of GPU time and bandwidth-bound on redundant gradient reads): `layer_dx` computes four outputs spaced by the dilation per thread with a sliding register cache of dPre tap values (one global load per output/channel instead of one per tap, same accumulation order; `PARANAM_VULKAN_DX_SLIDE=1` opts out), backward barriers are scoped to the gradient region each dispatch writes (`PARANAM_VULKAN_SCOPED_BACKWARD=0` opts out), and the shared weight-gradient transpose reduces with a parallel tree instead of a serial 64-term sum (changes FP32 summation order within existing tolerance). Saved acoustic profiles from older builds are invalidated (acoustic-v7) so the new defaults take effect; rerunning the hardware benchmark re-tunes and re-saves a profile.
- `PARANAM_VULKAN_PROFILE=layers` now also prints an aggregated per-kernel mean-ms summary to stdout every 128 submissions, visible in the training log instead of only on stderr.
- Optional second compute queue for Lite/Full overlap: `PARANAM_VULKAN_DUAL_QUEUE=1` submits the Full width on queue index 1 of the compute family when available, falling back to the single queue otherwise. Default off pending per-GPU measurement.

Thanks to Mike Oliphant and the nam-cpu-trainer/cpugrad project for the upstream optimization ideas.


## Hardware profiles and maintenance

- Added an editor for manually selecting saved hardware-benchmark choices using descriptive labels.
- Compatible CPU and Vulkan profiles now survive application updates; GPU driver and exact workload checks remain in place.
- Stabilized the bit-exact split-batch regression test by disabling autotuning only in that test.
- Updated the combined application's GPL-3.0 license, preserved the original MIT notice and expanded third-party attribution and packaged license notices.
