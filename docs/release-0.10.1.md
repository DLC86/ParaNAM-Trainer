# ParaNAM Trainer 0.10.1

Maintenance and native training performance update after 0.10.0.

## Fast CPU training

- Updated the convolution and gradient kernels using the optimized upstream cpugrad revision, while preserving the existing A2 weight layout and FFT backends.
- Reuse the exact target MRSTFT magnitude spectra when Lite and Full process the same training window, with content-based invalidation. The default objective is unchanged.
- The build inventory records both the trainer source and the optimized cpugrad source, including their resolved submodules.

## Experimental advanced training options

These options preserve the previous behavior by default.

- **A2 activation:** standard LeakyReLU or NAM-compatible FastTanh, including the native Fast CPU and Vulkan engines.
- **MRSTFT log-magnitude soft floor:** opt-in dBFS threshold to reduce the log-magnitude penalty in very quiet bins; spectral convergence is unchanged.
- **Trainable impulse response (static):** optional causal FIR after the A2, initialized as an identity filter, with the first tap fixed. Supported for static Lite, Full and packed A2. Models export as Sequential NAM children (WaveNet + Linear), requiring a compatible player. Vulkan accelerates the A2; the FIR itself runs on the CPU. The same setting is retained in the frozen training configuration and checkpoint layout.

- **MRSTFT residual FFT (experimental):** opt-in double-precision target-spectrum preparation with an adaptive device cache and residual FFT for more accurate magnitude differences near convergence. Supports split GPU batches, spectral convergence and the soft floor; off by default pending physical GPU performance measurements.

## Vulkan GPU training

- Reduce full shared-weight batch gradients on the device before reading them back, preserving the original per-window reduction for partial or split batches.
- Fused Vulkan training steps, including waveform and whole-batch MRSTFT gradients, with global normalization on split GPU batches.
- Resident training audio with deduplicated inputs, shared Lite/Full GPU allocation, adaptive partial caching, and GPU-side window extraction; the HyperA2 conditioner and optimizer can also remain on supported devices.

- Disabled packed FP16 arithmetic by default on NVIDIA GPUs to avoid the training slowdown observed on an NVIDIA L4 with the A2 Full architecture. The 16-bit memory option still uses 16-bit storage with FP32 arithmetic on supported NVIDIA devices.
- Other GPU vendors retain the existing packed arithmetic behavior. Developers can explicitly force the packed path for benchmarking with `PARANAM_VULKAN_PACKED=2`.
- Updated Vulkan regression coverage and precision documentation. FP32 remains the default training precision.

## Release packaging

- Rebuilt all supported installers from the selected 0.10.1 source branch, with exact-source CI checks, build attestations and dependency inventories.
- The draft release workflow is now version-specific and refuses to replace assets of an already-published release. The published 0.10.0 downloads and signed manifest remain unchanged.
