# ParaNAM Trainer 0.10.0

This release includes the changes since the public 0.9.6 release. The intervening 0.9.7 development builds are superseded by 0.10.0.

## New default parametric training recipe

- **200 epochs**, HyperWavenet A2, Packed Full + Lite, Adam, batch 16 and NY 8192.
- Audio LR 0.004 and hypernetwork LR 0.001; both use 0.994 decay, multiplier ×1, and the new **Dataset-adaptive (√)** cadence.
- The adaptive interval is √(62 × optimizer updates per epoch), the geometric mean of the 62-update and epoch clocks. It accounts for complete training batches, not validation captures, preserves fractional intervals, and is independently selectable for the audio and hypernetwork learning rates. Scheduler state is preserved per job.
- Low-rank weight generation (rank 4), one 16-neuron hidden layer, shared dilated convolution kernels and summed Full/Lite loss.
- Dual File-normalized ESR (Faverooo), pre-emphasis 0, raw MSE weight 1, relative energy floor 80 dB and Waveform Loss Scale 1. MRSTFT enabled at 0.0005, weight decay 0.000040000000, lowest validation ESR checkpoint selection, gradient clipping at norm 1, SNR weighting off, non-finite gradient checking off, deterministic training off.
- Native AudioFFT (FP64), automatic training threads and profiling off. Default local device is Automatic.
- This recipe is applied to fresh parametric projects and when explicitly selecting **Default**. Existing user settings and frozen jobs retain their saved recipe. Personal presets continue to preserve the current epoch budget and device when loaded. Static and FiLMA2 architecture-specific advanced recipes are otherwise unchanged.
- Dataset-adaptive (√) is the first choice in both LR decay selectors. Compact, fixed-size Save as and Delete buttons; wider decay multiplier selectors avoid clipped values.

## Vulkan GPU and native training

- **Automatic now prioritizes Vulkan GPU → PyTorch GPU → Fast CPU → PyTorch CPU.** Vulkan GPU and PyTorch GPU are also independently selectable in Training device, alongside Fast CPU and CPU. Explicit GPU selections require the selected backend; Automatic provides the ordered fallbacks. Unsupported hardware, recipes or compatible-checkpoint conversion limitations are handled without silently discarding training state.
- Vulkan runs native A2 forward/backward and the MRSTFT gradient on supported hardware (Windows, Linux and macOS). The conditioner, remaining losses, optimizer, checkpoints and export retain native training semantics. Software-only Vulkan devices are not selected.
- **Vulkan GPU is the default remote Training engine** for Kaggle and Colab when the Linux native runtime is bundled; PyTorch (CUDA) remains selectable. NVIDIA Vulkan loader/ICD setup and forward/backward probing are performed in the notebook.
- Kaggle T4 ×2 can split batches across both GPUs; single-window workloads stay on one GPU.
- Faster native Adam updates, vectorized HyperA2 conditioner targets, less frequent command polling, overlapped CPU loss work and GPU execution, improved validation and Vulkan weight-gradient dispatch, including optimizations for narrow GPU subgroups and convolution-tap workgroups.
- Reduced Vulkan MRSTFT backward FFT work and added per-kernel/layer profiling. See [Vulkan speedup notes](vulkan-speedups.md).
- Added opt-in **16-bit GPU training (experimental)**, off by default: FP16 intermediate activations, BF16 layer gradients, and packed FP16 forward/input-gradient convolution for A2 Full on supported GPUs. Weights, weight-gradient accumulation and Adam remain FP32; unsupported precision features fall back to compatible GPU precision. Available for explicit Vulkan, Automatic when Vulkan is available, and cloud Vulkan. RX 7600 benchmarks show approximately 25% shorter GPU steps versus the earlier FP32 path, with comparable ESR in one 100-epoch DC30 comparison; other devices and recipes require validation. See [packed math results](vulkan-packed-math.md).
- High-resolution batch timing fixes underreported iteration rates and inflated ETA for fast batches on Windows.
- Fast CPU fixes for switch position names, declared hypernetwork activation and exclusion of synthetic mute captures from Train ESR. Native training covers static A2, HyperA2 and both FiLMA2 variants.
- Added configurable **Waveform Loss Scale** for both Dual File-normalized ESR variants, without changing reported ESR, other loss terms or synthetic mute targets. Default 1; supported by native and PyTorch workers.
- Loss-dependent weight decay defaults: 0.000040000000 for both parametric dual-file ESR losses; 0.000000317000 for other losses. Legacy implicit weight decay is retained when resuming older checkpoints.
- ROCm training avoids the problematic validation pinning path while retaining pinned memory for training batches.

## Capture, project portability and Retrain

- **Re-check all captures** reruns applicable offline recording QA on completed static and parametric recordings, with progress and cancellation: WAV format, length, finite samples, clipping, near-silence, duplicated samples, timing markers, clean-loopback program timing and alignment when raw recordings are available.
- Inspect individual preserved multi-pass takes and repeat Linear Volume waveform verification without changing calibration decisions. Recalculate and backfill Replicate ESR, refresh the Capture table and persist QA metadata. Synthetic mute captures are skipped; unavailable historical checks are reported explicitly.
- Existing WAVs, status, delay labels and queued training data are not changed by rechecking. Suppressed inappropriate near-silence warnings at minimum Linear Volume.
- Matched the Passes selector to Capture order.
- Improved portable capture plan checks and preservation of historical calibration on plan edits. Fixed Retrain snapshot references and spurious plan-change detection for previously captured projects, including projects moved between computers.
- Explicit Train Input/Output dBu metadata takes priority for export, without changing historical capture calibration or dataset gain compensation. The frozen metadata is shared by native and PyTorch training.

## Editor and Compare

- Added editable model Name metadata.
- **Check model stability** performs isolated offline Quick, Standard or Thorough stress tests for NAM and PNAM models, including Full/Lite, deterministic control sampling, noise, tones, impulses and silence. Reports output peak/RMS, nonfinite results, worst control combinations, waveforms and compatible weight statistics; export the report as JSON. No audio is sent to outputs and the model is not modified.
- Show a completed report even if the worker has not exited, skip interpreter teardown in the isolated worker, add stall handling and retain reports if forced cleanup is necessary.
- Compare uses the updated shared PNAM Player playback runtime and NeuralAmpModelerCore 0.7.0-derived planar A2 kernels, with SIMD dispatch for AVX2/FMA, AVX, SSE2, NEON and Cortex-A72/A76, plus incremental ring mirror updates. A DC blocker is always enabled for Compare playback. Thanks to TONE3000 for the planar SIMD and register tiling work in [nam-a2-engine](https://github.com/tone-3000/nam-a2-engine).

## Remote training and checkpoint recovery

- Improved Kaggle OAuth refresh, private dataset creation/reconciliation and readiness verification when API status endpoints return 401/403. More reliable notebook startup and log streaming.
- Hardened Kaggle pause/stop/device switching at a completed epoch boundary: direct Contents API command with cell fallback and readback, retries, reconnection, longer checkpoint packaging timeout, verified checkpoint transfer before runtime release and more specific credential-safe error messages.
- Automatic Colab training runs inside an active notebook cell; native Vulkan jobs periodically save verified local epoch backups for recovery after runtime loss. Improved reconnection through temporary runtime lookup omissions, reuse of staged captures and safe retry of older packages.
- Preserve compatible full optimizer and LR scheduler state across native/PyTorch device transfers and remote checkpoint restoration; maintain legacy compatibility without silently resetting training.

## Security, recovery and release engineering

- Replaced unrestricted pickle-based desktop training checkpoint loading with JSON and safetensors storage; legacy checkpoints use restricted loading where supported, with a separate migration tool. Added format detection and cross-version tests.
- Durable previous checkpoint and JSON backups, atomic replacement and validation, recovery review and explicit restoration without silently restarting or deleting recordings. See [state recovery](state-recovery.md).
- Added publisher Ed25519 verification key, signed release-manifest support, installer checksum and provenance verification, and local signing tools for verified drafts. The release manifest must be signed by the maintainer after building.
- Added per-platform CycloneDX build inventories (SBOMs), exact native-library/source provenance, installer attestations and optional Apple Developer ID signing configuration. Signing and notarization depend on the configured credentials; a draft is not proof of notarization.
- Updated shared native runtime dependencies and packaging, including Vulkan SDK handling on Windows without requiring the SDK installer.
- Expanded regression coverage for capture QA, playback, native training, portable checkpoints, cloud recovery, model stability, presets and secure updates.

## Downloads

The draft build produces Windows x64, Linux amd64 DEB and x86_64 tar.gz, macOS Apple Silicon and Intel installers, plus four per-platform build inventories. The release remains a draft pending verification and signing.

## Vulkan on macOS and GPU diagnostics

- macOS installers include the Vulkan loader and MoltenVK; Apple Silicon installers also include KosmicKrisp for compatible macOS 26 or later systems. Automatic prioritizes Vulkan (KosmicKrisp when available, then MoltenVK) over PyTorch Metal, Fast CPU and CPU. Explicit **KosmicKrisp GPU** and **MoltenVK GPU** selections do not switch drivers automatically.
- The Queue Device column identifies the Vulkan driver in actual use on macOS. Vulkan remains experimental on macOS; CI on Apple Paravirtual hardware is not a substitute for testing physical Macs. The Intel installer retains the Monterey deployment-target verification.
- Log actual GPU precision and hardware feature support separately for A2 Lite and Full. Unsupported 16-bit storage retries in FP32; unsupported FP16 arithmetic retains 16-bit storage with FP32 arithmetic. Enable profiling to record mean GPU forward, backward and MRSTFT submission times per epoch. Mixed precision stays off by default.
- All five installers and four inventories are rebuilt from the same commit, with the exact Apple Silicon DMG driver smoke test and exact-source regression checks required before draft asset replacement.
