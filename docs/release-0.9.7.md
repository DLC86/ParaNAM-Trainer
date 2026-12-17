# ParaNAM Trainer 0.9.7

## Model stability check

- Added **Check model stability** to the Editor for NAM/PNAM files, including Full/Lite.
- Quick, Standard and Thorough offline stress tests use the native Compare engine at the model sample rate, with deterministic control sampling, noise, tones, impulses and silence.
- Report output peaks/RMS, non-finite values, worst control combinations and waveforms, compatible weight statistics and exportable JSON. Cancel stops the isolated worker; models and training are unchanged.

## Re-check all captures

- Added a **Re-check all captures** button on the Capture page for static and parametric projects.
- Re-run offline checks on completed recordings, including WAV format, length, finite samples, clipping, near-silence, duplicated samples, timing markers, clean-loopback program timing and alignment consistency when the corresponding raw recordings are available.
- Inspect individual preserved multi-pass recordings and repeat the Linear Volume waveform check without changing the existing calibration decision.
- Recalculate Replicate ESR from the saved training return and matching dry reference segments, including older captures that did not have a Replicate ESR value. Update the Capture table and persist the new QA metadata.
- Report unavailable checks explicitly; callback timestamps, live overflow/underflow and exact callback boundaries cannot be reconstructed from older WAVs.
- Support progress and cancellation. Synthetic Mute captures are skipped. Audio files, capture status, saved delay labels and queued training data are not changed.

## Capture page

- Matched the Passes selector's height and compact styling to the Capture order selector.

## Vulkan GPU training

- Added **Vulkan GPU** to the Training device selector on Windows and Linux. The A2 forward and backward passes and the MRSTFT loss run on a Vulkan 1.2 GPU (tested on AMD and NVIDIA); the conditioner, losses, Adam, checkpoints and export stay on the CPU, so the trained model is the same Fast CPU model.
- HyperA2 training runs about 3x faster on an NVIDIA T4 and about 7x faster on an AMD RX 7600 than the Fast CPU library, and 2.5-6x faster than PyTorch on the same GPU.
- Off by default. If the GPU or driver is not suitable, the training log says why and training continues on the CPU.
- Kaggle and Colab also offer **Vulkan GPU** in the Training engine selector. The notebook verifies hardware Vulkan before training, and Kaggle T4 ×2 can split the batch between both GPUs. The default cloud engine remains PyTorch (CUDA).

- Added **Waveform Loss Scale** for Dual File-normalized ESR, including the RMS-level variant. The default 1 preserves existing training; 0.007924466 approximately restores the old RMS-normalized MSE scale for pre-emphasis 0 and raw weight 1. Other loss terms, synthetic mute targets and reported ESR are unaffected. Supported by both PyTorch and Fast CPU, with settings frozen per job.

## Calibration and Compare playback

- Explicit Input/Output dBu values in Train metadata now take priority in exported parametric models. Historical capture calibration remains the fallback and continues to determine dataset gain compensation. Current Settings are used only to initialize projects without a capture history or calibration.
- Use the same frozen export metadata for PyTorch and Fast CPU/Vulkan, including device switches. Previously queued jobs retain their stored configuration.
- Compare now uses the PNAM Player 0.6.0 playback runtime and shared NeuralAmpModelerCore planar A2 backend (AVX2/FMA, AVX, SSE2, NEON, Cortex-A72/A76), including incremental ring mirror updates. The existing Compare-only DC filter remains enabled. Thanks to TONE3000 for the planar SIMD kernel and register tiling work in [nam-a2-engine](https://github.com/tone-3000/nam-a2-engine).

## Vulkan performance

- Profile per-layer dispatches, split weight-gradient workgroups by convolution tap and reduce MRSTFT backward FFT work. See [Vulkan speedup notes](vulkan-speedups.md) for experiments and measurements; experimental 16-bit storage is not enabled.
