# ParaNAM Trainer 0.9.2

## NVIDIA installation and upgrades

- Automatically remove obsolete managed NVIDIA runtimes and stale downloads when installing or reusing the GPU component. Compatible engines and current resumable downloads are preserved; cleanup is skipped while a GPU training worker is running.
- Replace the fixed four-times-download free-space requirement with the peak of sequential download/extraction, accounting for cached bytes, actual ZIP directory sizes and a 256 MiB safety margin. Verify the actual archive before extracting; interrupted extraction counts existing file allocations.

## Integrated cloud clients and Python 3.12

- Desktop installers now use CPython 3.12 on Windows, Linux, Apple Silicon and Intel macOS. NVIDIA wheel manifests are regenerated for the new ABI; previously downloaded Python 3.11 GPU engines are not reused.
- Kaggle: the official Kaggle 2.2.5 client is bundled. Sign in through the default browser from Train → Kaggle account; ParaNAM obtains the authenticated username without a manually installed CLI. Existing Kaggle credentials remain supported.
- Colab: the automatic GPU provider uses the official Colab CLI 0.8.0 Python backend for runtime allocation, chunked/checksummed uploads, remote execution, progress and result retrieval. Authorize the official Google OAuth client in the browser and paste the authorization code in ParaNAM once; credentials are kept in the OS keyring.
- Colab automatic releases the runtime on completion or Stop. Pause saves the last durable training checkpoint, downloads and verifies optimizer/model state, and releases the GPU; Resume restores it on a new runtime using the frozen capture package (a fresh upload is necessary). Retry reconnects to an existing runtime. Colab (Manual) remains available. GPU availability, compute units and OAuth eligibility are controlled by Google. Real GPU pause/resume requires account-level validation.
- Kaggle sign-in now explains phone verification for GPU/Internet access. Cancel before submission retains the private dataset; after submission the Cancel button opens the notebook for cancellation on Kaggle and the Queue monitors the confirmed terminal state. Resume after cancellation starts a fresh notebook version using the existing dataset, not a checkpoint. Open notebook/Colab buttons are available for cloud jobs.
- Headless cloud startup no longer installs desktop audio drivers; reports missing training dependencies and checks PyTorch CUDA, NVIDIA devices and a real forward/backward calculation. Kaggle explicitly requests the T4 GPU shape and latest runtime image.

## macOS audio routing

- Read-only system mono audio protection: Core Audio stereo-to-mono mixing blocks calibration, connection tests and captures; active captures poll and discard a take when mixing is detected. Windows and supported PipeWire systems warn when mono is enabled, with blocking only for mixer-dependent host APIs. Direct ASIO/WDM-KS/ALSA/JACK routes are not blocked merely by the global setting. Unknown or unavailable settings do not block audio.

- Core Audio supports independently selected input and output devices in Settings, including USB interfaces exposing separate endpoints. Duplex and aggregate devices remain supported; ASIO and other drivers retain their existing device selection.
- Full-width streams use Core Audio's default channel mapping for capture, calibration, Test connection and Compare. Separate endpoint pairs remember their own routing and calibration. Existing capture continuity and loopback checks remain active.
- Use matching sample rates and a stable common clock. The reported Sonulab StompStation PRO output-level discrepancy still requires hardware validation; no automatic gain correction is applied.

## Remote training and queue devices

- The Device column identifies CPU, GPU, Fast CPU, Kaggle, and Colab jobs.
- A private Kaggle GPU job can run in parallel with a local job. ParaNAM uses your authenticated Kaggle CLI to submit the captures, check the notebook and import completed models.
- Colab creates a notebook and input ZIP for you to run in a Google account. Import the downloaded output ZIP from the queue row.
- HyperWavenet A2 now applies the same recipe as new parametric projects and Reset to default: Adam, batch 16, learning rates 0.004 / 0.001, independent per-epoch decay (0.994⁴ audio and 0.994 hypernetwork), NY 8192, MRSTFT 0.0005, dual file-normalized ESR with 80 dB relative energy floor, low rank 4, hidden size 16 and one hidden layer. Other presets, static defaults, existing projects and frozen jobs retain their settings.

## Fast CPU (Mike Oliphant)

- Added a training device for static A2, HyperA2, and FiLMA2 Linear and Neural. The training worker uses Mike Oliphant's A2 forward and backward kernels, with independent conditioning and Adam updates outside PyTorch.
- New Fast CPU jobs expose the same architecture-specific advanced settings as local PyTorch training, except cuDNN benchmarking. Static A2 supports Adam/AdamW, decay, weight decay, MRSTFT, gradient clipping and independent Full/Lite validation selection; parametric training supports SNR loss weights and all three checkpoint criteria. Deterministic mode uses ordered seeded batches and single-threaded numerical execution. Existing native job templates retain their original recipe; use Retrain to opt into the new one. Native checkpoints remain separate from PyTorch checkpoints.
- cuDNN benchmarking is shown only when Automatic training can use NVIDIA CUDA. The Windows Fast CPU engine requires AVX2.
- Fast CPU now uses native C++ MRSTFT forward/gradient computation, reuses per-window kernels and buffers, and parallelizes the loss across training windows. Windows builds prefer clang-cl 19+ (with the full Windows SDK PATH) rather than the substantially slower MSVC backward pass; falls back to MSVC when needed.
- Three Fast CPU-only Advanced Training Settings: **MRSTFT backend** (Native AudioFFT FP64 default, Native PFFFT FP32, or NumPy), **Training threads** (Automatic: min of 8, batch size and logical CPU count; manual override; deterministic mode always uses one), and **Enable performance profiling** (off by default; per-epoch log and JSONL timings). Settings persist per capture type/project and in frozen job snapshots. Developer environment overrides remain available. On a five-epoch, 24-capture HyperA2 benchmark, AudioFFT took 221 s, PFFFT 216 s and NumPy 275 s; hardware and settings affect the result.
- Native component source and build instructions are in [native/fast_cpu](../native/fast_cpu/README.md).

## Faster AMD GPU training

- Integrated the ROCm convolution backward optimization contributed by [IllusionFpv](https://github.com/IllusionFpv) in [PR #11](https://github.com/DLC86/ParaNAM-Trainer/pull/11).
- Rewrites the gradient calculation for small dilated convolutions using batched matrix multiplication, with optimized pointwise convolutions. The contributor reported HyperA2 training improving from approximately 1.8 to 9.9 iterations/s on a Radeon RX 7600 under Windows. Actual performance depends on hardware, model and training settings.
- Automatically enables the optimized path only for training on an AMD ROCm GPU (Windows or Linux with a compatible ROCm PyTorch installation), with an opt-out when torch.compile is enabled. NVIDIA CUDA, Apple MPS and CPU training retain their existing path.
- Extends the optimization to static A2 Full/Lite training and active learning. Model format and training objectives are unchanged.

## Optimized Compare playback

- Uses the consolidated PNAM Player DSP from its main branch and the shared parametric NAM Core.
- Adds AVX2/FMA and AArch64 NEON inference kernels for supported A2 Full/Lite, HyperA2 and FiLMA2 Linear/Neural models, including per-sample weight ramps and an automatic CPU capability fallback.
- Preserves the existing 100 ms control-update interval, 100 ms linear smoothing, calibration, Linear Volume, Full/Lite selection and control ordering.
- Retains the generic WaveNet GEMM delta-convolution path. Existing NAM/PNAM files do not require conversion or retraining.
- Includes native playback, SIMD kernel parity and fallback regression checks. Playback performance improvements have not yet been benchmarked independently.

The AMD optimization does not add a bundled ROCm installation to the standard installers. Linux ROCm performance and platform-specific playback performance still require hardware validation.


### Training progress reliability

- Fast CPU reports data loading, batch progress, iterations per second, validation/train ESR evaluation and checkpoint writing. A local elapsed heartbeat continues during long operations; switching queue rows no longer resets the display clock.
- Native atomic state writes retry transient Windows sharing violations. A temporarily locked progress file does not abort training.
- Automatic Colab and Kaggle relay batch progress, throughput and remote log output, preserve local elapsed time while connecting/uploading, and are recognized as active jobs in the Queue.

- Fix missing Colab kernel execution helper after allocation and reconnect to an expired runtime only after verifying that it no longer exists. Handle Kaggle HTTP 409 by reconciling the exact notebook status instead of repeating an uncertain submission; classify service conflict reasons without exposing raw responses. Add mocked end-to-end Colab orchestration and conflict recovery tests.

### Model export parity

- All training backends now export effective backend, waveform loss and MRSTFT weight. Fast CPU final and intermediate exports use NAM's standard date, loudness and gain calculations, shared validation metadata (including independent static Full/Lite metadata), and the same lossless float32 weight decimal compaction as PyTorch. Internal native checkpoints remain unchanged. Colab and Kaggle use the same frozen PyTorch source and preserve exported weight values and metadata on import.

- Schedule one Colab job and one Kaggle job concurrently, independently of local training. Preserve terminal-style cloud epoch updates instead of duplicating lines. Recover a reported Kaggle notebook-name conflict once with a separate private notebook name, reusing the existing dataset.

- Prefer the official Kaggle SSE log stream for live progress, reconnect with replay suppression and fall back to periodic log reads when unavailable. Status and final export stay independently polled. Improve HTTP 409 classification and recover a verified private notebook using its server-assigned numeric ID when possible.

- Package Kaggle source directly under `source/` (no nested ZIP), validate the actual mounted/extracted training package, and support legacy extraction layouts. Retrying a failed notebook verifies the prior session, upgrades a legacy private dataset in place, and submits a corrected version of the same notebook. Decode persisted Kaggle JSON log events into plain text without replaying SSE history. Fix Open Kaggle notebook to use the notebook reference rather than the dataset slug.

### macOS stability (issue #12)

- Update the Apple Silicon and Intel macOS bundles from PySide6/Qt 6.8.3 to 6.12.1. This includes Qt's Cocoa accessibility lifetime fixes (QTBUG-134784, QTBUG-137100, QTBUG-149612), addressing the likely cause of the reported main-thread Objective-C release crash. Native Cocoa GUI smoke testing now runs against the actual frozen app and the mounted DMG as well as existing offscreen tests. Accessibility is not disabled. The updated Qt wheels require macOS 14 or newer. Confirmation on the affected Mac remains necessary.

### Unified Qt desktop runtime

- Update all current 0.9.2 installers and current-source CI tests to PySide6/Qt 6.12.1, including Windows and Linux. Verify the exact Qt and binding versions before building; exercise native Windows, Cocoa and XCB plugins in the actual frozen binaries in addition to offscreen tests. Headless Linux CI uses Xvfb. The old checkpoint-generation phase retains its historical Qt version for migration fidelity.
