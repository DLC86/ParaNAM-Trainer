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


## Per-layer convolution tuning and detailed profiling

The automatic Vulkan calibration now checks the forward output and summed
backward gradient against its original kernels before timing candidate
combinations. It keeps a candidate only if the relative L2 error is at most
1e-5 and the median combined GPU time improves by at least 5%. In addition
to tap splitting and output tiling it tests adaptive 16/32/64 samples per
thread and an optional shared-memory transpose of convolution weights.
This transpose leaves the serialized model, gradient order and checkpoints
unchanged. Adaptive chunk sizes use independent per-layer partial counts;
head/rechannel retain their original chunk size. Cooperative Matrix keeps
its own chunk scheme. Deterministic training skips timing-based calibration
and keeps the original fixed reduction order.

Diagnostic overrides (not app settings):
- `PARANAM_VULKAN_WGRAD_ADAPTIVE=0|1|32|64`: baseline, heuristic, forced
  32/64 samples per layer. Requires the baseline `WGRAD_S=16`.
- `PARANAM_VULKAN_WEIGHT_LAYOUT=0|1`: original or transposed shared weight
  layout (conventional FP32 arithmetic, including 16-bit storage).
- `PARANAM_VULKAN_PROFILE=dispatches`: individual shader timings with
  layer index, specialization constants, workgroup grid, and invocation
  count. Like `layers`, this serializes dispatches with barriers; timings
  are diagnostic and must not be interpreted as normal overlapped throughput.

The ablation JSON reports the actual chosen layer sample counts and weight
layout rather than just the requested settings. For isolated comparisons,
use `scripts/bench_vulkan_wgrad.py --profile dispatches` (or `--sweep`).

### Comparing training configurations on physical hardware

The extended autotuner is enabled for ordinary nondeterministic Vulkan
training. Set `PARANAM_VULKAN_EXTENDED_AUTOTUNE=0` to restrict the candidate
set to the earlier adaptive chunk and weight-layout choices; `PARANAM_VULKAN_AUTOTUNE=0`
disables calibration. The training log records the selected configuration
for each actual training/resident engine and evaluation engine, plus the
throughput of each epoch separately from the cumulative rate.

For packed FP16 and Cooperative Matrix, the physical-device startup check
compares the requested arithmetic to conventional 16-bit storage using
identical weights, input and output gradients. The native status
`precision_check` is 0 when not checked, 1 when passed and 2 when falling
back; software Vulkan may opt in with `PARANAM_VULKAN_PRECISION_CHECK=2`.
This synthetic check is not a substitute for end-to-end convergence and
performance tests. `device_group_size` reports Vulkan grouping, not verified
peer-memory support: physical-device exchanges still use the host fallback.

`PARANAM_VULKAN_REUSE_ACTIVATIONS=1` enables an experimental joined-window
MSE path for nonresident uniformly paired batches. It must not be used to
infer speedups for resident HyperA2/MRSTFT training. CPU contiguous-window
reuse also supports independent waveform and spectral losses and retains
the original loss windows.

Native CPU builds optionally produce separate AVX-512, SVE and SVE2 engines
when the compiler supports them. Use `PARANAM_FAST_CPU_ISA=auto` or
`avx512`, `sve`, `sve2` to request a supported installed variant; the
default `baseline` is retained pending physical CPU comparisons. The
loader checks OS-enabled features before loading the library. AMX is not
enabled because its commonly available floating-point matrix modes reduce
the input precision relative to the existing FP32 training path.
