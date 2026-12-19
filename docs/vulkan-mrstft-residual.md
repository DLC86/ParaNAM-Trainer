# Experimental Vulkan residual MRSTFT

**Advanced Training Settings → MRSTFT residual FFT (experimental)** enables an experimental path for the existing
MRSTFT (including spectral convergence and the log-magnitude soft floor). The
default remains the dual-real FFT until the gradient tests and physical GPU benchmarks are complete. The checkbox is available for Vulkan, Automatic when Vulkan is available, and cloud Vulkan; it is disabled when MRSTFT is disabled. The setting is stored per project, preset and job. Developers may override it with `PARANAM_VULKAN_MRSTFT_RESIDUAL=0` or `1`.

Target spectra are calculated in double precision with the original reflect
padding and Hann window, then stored as complex float32 in a bounded GPU LRU
cache. For a cached target, the GPU transforms the waveform residual and
reconstructs the predicted spectrum. The magnitude difference is calculated
without subtracting two nearly equal magnitudes when neither is clamped.
Targets not available in a cache use the existing FFT. Split batches still
combine the spectral convergence partials in whole-batch order.

The cache is adaptive per engine: the default upper bound is 64 MiB (override
with `PARANAM_VULKAN_MRSTFT_CACHE_MB`), further limited by device-local heap
size and the Vulkan storage-buffer range. No cache is allocated if it cannot
fit at least one local batch; allocation failure falls back to the original
FFT. The existing independent adaptive resident-audio cache is unchanged.
Lite and Full use separate spectrum caches. Only misses perform a CPU double
FFT and a device upload; a cold cache or a working set larger than its capacity
can therefore be slower than the original path.

Benchmarks (build native libraries first):

- One physical GPU: `python scripts/bench_vulkan_mrstft.py --devices 0`
- Two physical GPUs: `python scripts/bench_vulkan_mrstft.py --devices 0,1`
- Kaggle T4 x2 end-to-end: `python scripts/bench_vulkan_multi_gpu.py /kaggle/working/vulkan-bench --notebook --residual`

The microbenchmark reports cold-cache, warm-cache and changing-target wall
times (including transfers), plus gradient error against the existing CPU
loss. The end-to-end benchmark compares the same single/two-GPU training
configurations with and without the residual path, including partial audio
residency and sampled NVIDIA VRAM. Vulkan software CI checks numerical
correctness and split synchronization, not physical-GPU speed.
