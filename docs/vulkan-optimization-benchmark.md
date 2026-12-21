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

The packed/cooperative arithmetic check now runs after autotuning, so it
validates the actual selected configuration. A rejected configuration is
retuned using conventional kernels.

`PARANAM_VULKAN_REUSE_ACTIVATIONS=1` enables experimental joined acoustic
windows for uniformly paired batches, including resident HyperA2, ESR and
MRSTFT. Individual loss windows remain independent (including pre-emphasis
and STFT reflection padding). Joined resident engines share the audio buffer
and copy pending gradients, weights and optimizer moments directly within
the same logical Vulkan device when switching batch geometry. Each multi-GPU
share must have an even number of windows. Unpaired, packed/cooperative,
or memory-constrained batches retain the original path. This previously required opt-in
pending physical-GPU training benchmarks.

Complete waveform-only batches, including ESR and level loss, can use a
single acoustic submission without FFT. Short spectral batches attempt an
exact-size fused Vulkan engine before using the separate spectral or CPU
fallback. HyperA2 can keep conditioner/Adam resident for waveform-only
training as well. The shared FiLM conditioner and Adam now have one
resident state, with a CPU/GPU numerical and timing calibration before
automatic selection. Lite and Full contributions are combined once, including
when acoustic gradients have been reduced across multiple GPUs. Epoch
checkpoints retain the same weights and moment layout.

VRAM double buffering is automatically attempted for streamed batches,
including older saved jobs. Fully resident audio needs no double buffering;
when allocation or queue support is unavailable the existing host prefetch
path remains available. The diagnostic environment override
`PARANAM_VULKAN_DOUBLE_BUFFER=0` is retained for benchmarks.

Native CPU builds optionally produce separate AVX-512, SVE and SVE2 engines
when the compiler supports them. CPU workers calibrate installed supported
variants against the baseline using synthetic forward/backward samples for
the active widths and NY (capped at 8192), selecting a variant only if it
matches FP32 and wins by at least 5%. The log includes timings and selection.
Use `PARANAM_FAST_CPU_ISA=baseline` to skip automatic ISA selection or name
a variant to restrict the trial. Deterministic jobs retain the baseline.

On supported Linux x86-64 compilers, the AMX weight-gradient kernel computes
four BF16 cross-products with FP32 accumulation and retains the original
SIMD kernel for unsupported shapes, extreme/nonfinite values, unavailable
CPU instructions or missing per-thread OS tile permission. It remains
opt-in via `PARANAM_FAST_CPU_AMX=1`; the worker checks the actual tile
kernel numerically and benchmarks the whole acoustic forward/backward
before keeping it enabled. Actual physical AMX/SVE and vendor-GPU
performance still requires suitable hardware.

### Adaptive whole-batch choices

The 16-bit storage setting is preserved. With no explicit packed/cooperative
override, supported arithmetic modes are compared with conventional storage16,
then the selected mode is tuned and checked again. The selected storage
precision is never increased or reduced by this comparison.

Automatic CPU MRSTFT compares AudioFFT, PFFFT and NumPy (the latter is excluded
if residual FFT was requested), including a near-convergence fixture. Explicit
backend choices remain fixed. Automatic worker counts compare full batches
with the selected widths and loss. CPU and Vulkan activation reuse compare
ordinary and paired windows, and resident HyperA2 compares the actual
conditioner and base gradients after the previous pending Adam update has
been consumed exactly once. No trial schedules an optimizer update.

Streamed spectral batches compare alternating GPU transfer slots against
host staging; rejected slots are retired before training continues. Fully
resident datasets still skip uploads. CPU and Vulkan trainable IR select
direct or FFT adjoints by numerical equivalence and timing for the actual
window/tap shape; short Vulkan IRs retain direct FIR.

Multi-GPU workers sample actual complete-step timings and consider a new
partition at five-epoch boundaries. A proposed partition must improve
predicted device completion time by 10%; replacement arenas, audio coverage
and optimizer residency must fit, and a real complete-batch comparison must
match gradients and improve by 5%. The old engine remains intact on rejection.
The worker does not change window order, Adam clocks or checkpoint layout.
Device-to-device exchanges still use the host fallback.

Native choice caches are scoped to one worker invocation (including all
members and shapes of that job), keyed by hardware, driver, numerical mode
and geometry. CPU choices live in memory; native Vulkan choices use a unique
worker temporary directory removed when the invocation exits. Pause, stop,
resume and another job never reuse old results. Previously saved app caches
are ignored. `PARANAM_AUTOTUNE_CACHE=0` disables even this job-local cache.
`PARANAM_NATIVE_AUTOTUNE=0` disables Python calibrations;
`PARANAM_VULKAN_AUTOTUNE=0` disables native Vulkan tuning. Explicit diagnostic
overrides remain available; deterministic training retains fixed choices.

Calibration uses real work to warm each physical GPU for at least two seconds,
then two warmup submissions and two four-sample measurement blocks per
candidate in reference/candidate/candidate/reference order. A candidate must
win both comparisons by 5%; repeated measurements with high variation are
retried and unstable results are not persisted. A second comparison against
the original reference confirms the winning optimization. CPU calibration uses
the same order-balanced method. Read-only aligned vec4 weight loads in the
conventional A2 forward/input-gradient shaders are an additional guarded
candidate (inspired by cpugrad's December 20 vector loads). Unaligned rows
and tails retain scalar loads; no weight or gradient order changes.
Physical hardware measurements remain necessary.

After five valid epoch rates, and on sustained 8% drift thereafter (20-epoch
cooldown), eligible Vulkan jobs compare a fresh engine at an epoch boundary
against the old one using the same real batch and checkpoint state. The old
engine is retained if memory, precision, coverage, numerical checks or speed
fail. FiLM and trainable IR can also compare their complete native loss and gradients;
regular multi-device balancing remains available. Fast CPU rechecks FFT and
activation reuse while retaining the current ISA and thread pool.

### Additional precision-preserving candidates

The native acoustic search now measures independent input-gradient and
preactivation-gradient workgroups, a fixed FP32 shared-memory reduction tree,
2/4/8 output-channel tiles with 1/2 convolution taps per workgroup, scoped
forward barriers, and direct cooperative-matrix weight loading where supported.
A candidate is rejected unless both its prediction and summed gradient are
within 1e-5 relative L2 of the same-storage reference. Automatic packed and
cooperative arithmetic selection uses the same strict threshold; explicit
diagnostic arithmetic overrides retain their former experimental checks.
The MRSTFT search independently selects workgroups for the three resolutions,
overlap-add workgroups and fused/separate overlap-add using the same loss.
Resident audio can fuse input gathering with rechanneling (bitwise checked
output and gradient); residual spectra can use an upload-revision-scoped
offset index rather than reconstruct/hash identical target samples. Deferred
timestamp readback is measured separately and remains disabled when profiling.
Resident HyperA2 can compare uniform consecutive groups of 2–4 windows against
the original individual windows with independent loss normalization and the
same GPU Adam state. Packed/cooperative and incomplete groups retain individual
windows. These changes do not eliminate the fence or shared gradient-norm
readback, and do not implement GPU-to-GPU communication.

Live calibration audits the real complete step after epochs 1 and 5, then at
20-epoch intervals (and on sustained drift). In addition to fresh engines, a
single-device candidate explicitly compares the other weight-gradient split
policy. The old engine is retained on an invalid/numerically different or
slower trial. After a successful switch, precision and the actual resident
kernel configuration are logged. Physical results, especially cooperative
matrix measurements and absolute throughput, require compatible real GPUs.

Mixed resident HyperA2 batches are optionally bucketed into acoustic groups
of one to four consecutive windows per physical device. The original loss
rows are reassembled in their original order for global MRSTFT normalization.
Each bucket receives the same optimizer state, applies pending Adam once and
returns its acoustic gradient; only the globally summed conditioner gradient
is retained. Real complete-step timing and a 1e-5 relative gradient guard
select this path; the ordinary path is retained if slower or resource limited.
Packed and cooperative precision are checked at the same storage/arithmetic
mode rather than silently switching them. Cooperative input-gradient kernels
also compare a coalesced shared pre-load of convolution weights against
direct matrix loads, with identical half conversion and FP32 accumulation.

If clipping, nonfinite gradient skipping, profiling and cross-device reduction
are all inactive, resident HyperA2 may submit asynchronously and reap its
fence before the next staging access or checkpoint. Full gradient parity and
steady-step timing are required. Necessary CPU/GPU dependencies remain
synchronous. Cooperative matrix hardware coverage still requires capable GPUs.

The Advanced Training **Enable autotuning** checkbox is enabled by default for
Fast CPU, Vulkan and cloud Vulkan. Unchecking it disables timed native ISA,
kernel, FFT, partition and live tuning for the job. The hardware defaults use
compatible installed ISA variants, physical-core worker limits, conventional
GPU arithmetic at the requested storage precision and vendor/subgroup kernel
heuristics. Explicit loss/precision settings and safety checks are not relaxed.
