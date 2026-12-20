# Vulkan optimization ablations

The branch push starts **Vulkan optimization benchmark** on the standard
GitHub Linux runner (Mesa software Vulkan). Download the JSON and
`vulkaninfo.txt` from its artifact. These timings are functional comparisons,
not evidence of RTX/Tesla throughput. Unsupported precision modes are explicitly
reported, never timed as if active.

On a configured Linux GPU runner, or locally after building the native engine:
```sh
python scripts/bench_vulkan_optimizations.py --device 0 --frames 8192 --batch 16 --repeats 5 --output kernels.json
python scripts/bench_vulkan_multi_gpu.py results --devices 0,1 --pipeline --residual --exchange --ablation
```
The second command requires the native Fast CPU library, project dependencies
and two distinct Vulkan GPU UUIDs (use `--devices 0` for one GPU). The
workflow's self-hosted mode assumes a trusted configured Linux runner with
Vulkan SDK, GPU driver, Python and build tools already available. No account,
credentials or real captures are needed. Manual dispatch is available when
GitHub registers the workflow on the default branch.

The kernel report compares FP32, 16-bit storage, packed arithmetic, packed with
FP32 accumulation, Cooperative Matrix (forward, input/weight gradient), deferred
barriers, tap splitting, tiling, autotuning, fused waveform MSE (full, partial,
trainable IR), FiLM conditioning, fused overlap-add and residual FFT. Precision
comparisons use the same seeded inputs and report relative L2 output/gradient
error; the tolerances are diagnostic, not proof of equal training convergence.
The training report compares audio residency and partial cache, GPU optimizer,
host preparation, double buffering, CPU ESR overlap, compact transfers,
residual FFT, and single versus multi-GPU scheduling. Some optimizations
(e.g. adaptive VRAM allocation and ESR fallback) require conditions that
cannot be forced by an ordinary software-runner timing.

FiLM GPU conditioning is explicitly enabled by `PARANAM_VULKAN_FILM=1`.
The shared Lite/Full gradient is merged on the host after local reductions;
the MLP, modulation, base gradient and parameter gradients run on one selected
device, but Adam still runs on the CPU. GPU IR uses a direct FIR; long filters
may be slower than the CPU FFT path. Disable fused MSE with
`PARANAM_VULKAN_FUSED_MSE=0` for comparison. Cooperative Matrix is opt-in via
`PARANAM_VULKAN_FP16=1 PARANAM_VULKAN_COOP=1`; incompatible SDKs and drivers
use conventional kernels. Neither experimental arithmetic nor FiLM GPU
conditioning is enabled by default until validated.
