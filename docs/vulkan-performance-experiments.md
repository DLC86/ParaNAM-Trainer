# Experimental Vulkan performance options

In Advanced Training Settings, with a Vulkan device (including Colab/Kaggle Vulkan):

- **Asynchronous CPU ESR (experimental):** calculates both validation ESR and, when due, Train ESR on the native CPU evaluator using a snapshot of the completed epoch while the GPU trains the next one. At most one epoch is pending. Weights, Adam moments, scheduler counters and checkpoint selection remain associated with the same epoch. The worker drains the pending checkpoint before normal completion or a device switch. The worker compares the exposed CPU wait with GPU evaluation time, separately for validation-only and validation plus Train ESR, probes GPU placement after significant delays, and periodically rechecks CPU overlap. In-flight CPU results are always completed; only future evaluations change device. The final epoch uses GPU evaluation directly because there is no next epoch to overlap. CPU/GPU figures may differ slightly.
- **Deferred Vulkan barriers (always enabled):** changes the backward scheduling to overlap each weight-gradient dispatch with preparation of the next layer. A second preactivation-gradient scratch region prevents an overwrite race. The number of synchronization points is not reduced; their placement changes. Deferred barriers are the default for every job, regardless of old project settings. Asynchronous ESR remains opt-in until physical GPU measurements are available. Both apply to static, HyperA2 and FiLMA2 jobs, including batch-split Vulkan training.

The native A2 forward/backward engine also accepts **16 channels** for experimental kernel evaluation. The weight-gradient kernel tiles four output channels per workgroup to avoid keeping all 256 weights live in registers and to keep shared-memory requirements bounded. This is not a new exportable architecture or a change to the application's 3/8-channel model sizes.

## Benchmarks

Build the native libraries first. From the repository root:

```bash
# One GPU, compare baseline vs barriers, CPU ESR overlap and both combined
python scripts/bench_vulkan_multi_gpu.py /tmp/vulkan-one --devices 0 --pipeline

# Two distinct GPUs, includes the single-GPU reference
python scripts/bench_vulkan_multi_gpu.py /tmp/vulkan-two --devices 0,1 --pipeline

# Kaggle T4 x2 (no account access required by the script)
python scripts/bench_vulkan_multi_gpu.py /kaggle/working/vulkan-bench --notebook --devices 0,1 --pipeline

# Raw backward timings and gradient comparison for 3, 8 and 16 channels
python scripts/bench_vulkan_wgrad.py --device 0 --frames 8192 --batch 16
```

The end-to-end benchmark records median wall time, final ESR, phase timings and sampled NVIDIA VRAM/utilization (when available). It checks distinct physical GPU UUIDs and rejects CPU fallbacks. The kernel benchmark verifies gradient agreement between scheduling variants and reports the 8-channel tiled comparison and raw 16-channel timings. No physical-GPU speedup is assumed before measurement.

Train ESR follows the requested cadence (first, multiples of N, final; every epoch only for checkpoint selection using Train ESR). If the exported best model was selected at an unscheduled epoch, measure its Train ESR once during final export.

Developer environment overrides: `PARANAM_VULKAN_ASYNC_VALIDATION=1`, `PARANAM_VULKAN_DEFER_WGRAD=0` (benchmark legacy scheduling only), `PARANAM_VULKAN_VALIDATION_THREADS=4` (capped by the configured training workers), and `PARANAM_VULKAN_WGRAD_TILE=1` (force tiling on 8 channels for comparison; 16 always tiles).

## Residual FFT cache

The optional MRSTFT residual FFT uses FP64 real FFTs with cached twiddle and bit-reversal plans, parallel target preparation, a bounded shared RAM cache across all widths/devices, and per-engine adaptive device caches (up to 256 MiB or 1/64 of the device-local heap by default). Host budget is set to up to 1/8 of available RAM, capped at 4 GiB; the native fallback budget is 512 MiB. Cache uploads and the dependent training step are submitted together rather than waiting on a separate fence. On very large datasets cache misses still incur transfers or fresh transforms. Cache summaries report GPU hits/misses, RAM hits and actual FP64 calculations. Developer overrides: `PARANAM_VULKAN_MRSTFT_HOST_CACHE_MB`, `PARANAM_VULKAN_MRSTFT_CACHE_MB`, `PARANAM_VULKAN_MRSTFT_THREADS`.

Static jobs now compute only Validation ESR (including asynchronous evaluation when enabled). The frozen training/validation audio split is unchanged; no Train ESR tail is evaluated. Parametric jobs retain the requested Train ESR cadence.

## Host batch pipeline

Vulkan prepares the next batch on a dedicated single-worker CPU executor while the current batch is running. It keeps at most two host batches live (current + next), including packed input windows, target samples, resident offsets and waveform/MRSTFT coefficients. It never writes the current batch's model parameters, optimizer state, or Vulkan staging buffers. Streamed full-sized contiguous inputs can be submitted without repacking. Full, Lite, and multi-device paths preserve the same batch order and gradient/Adam dependencies; when only one width is active the fused step also avoids an unnecessary width-thread handoff. Set `PARANAM_VULKAN_PREFETCH=0` for an A/B run with synchronous preparation. The existing profile reports `batch preparation wait` (unhidden time). Vulkan fences and multi-device whole-batch norm synchronization are still required; this is host double buffering, not concurrent updates or independent GPU transfer queues.

## VRAM double buffering (experimental)

The opt-in Advanced Training Settings checkbox enables a second Vulkan queue where available (dedicated transfer family preferred, otherwise another queue in the compute family). For complete streamed fused training batches, a background producer alternates two small device-local input/target slots per engine, while the consumer waits on the matching GPU semaphore and copies the slot into the existing compute arena. The consumer fence guards reuse and Adam/checkpoint order is unchanged. No activation/gradient/model arenas are duplicated. The slots are allocated after the resident dataset; if all training audio is resident they are skipped. The per-engine budget is the smaller of 32 MiB for both slots and 1/128 of the largest local heap; when the Vulkan memory-budget extension is available it is further capped at 1/16 of the reported remaining budget. Unsupported queues, old libraries and allocation failures retain host-only prefetch. A physical separate queue does not guarantee independent DMA hardware. Coefficients and residual-spectrum cache uploads still use the ordinary compute submission. Enable or override for benchmarks with PARANAM_VULKAN_DOUBLE_BUFFER=1/0, with host prefetch enabled. PARANAM_VULKAN_TEST_UPLOAD_QUEUE=1 is a test-only single-queue fallback for software Vulkan; it does not demonstrate performance overlap.
