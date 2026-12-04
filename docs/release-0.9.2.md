# ParaNAM Trainer 0.9.2

## Fast CPU (Mike Oliphant)

- Added a training device for static A2, HyperA2, and FiLMA2 Linear and Neural. The training worker uses Mike Oliphant's A2 forward and backward kernels, with independent conditioning and Adam updates outside PyTorch.
- HyperA2 and FiLMA2 use their ParaNAM presets on Fast CPU, including the waveform loss, MRSTFT and independent decay schedules. Their advanced controls remain available where supported. The Fast CPU static recipe uses waveform MSE. Native jobs support pause and resume through their own checkpoints.
- cuDNN benchmarking is shown only when Automatic training can use NVIDIA CUDA. The Windows Fast CPU engine requires AVX2.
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
