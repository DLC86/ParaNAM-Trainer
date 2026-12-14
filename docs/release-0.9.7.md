# ParaNAM Trainer 0.9.7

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
