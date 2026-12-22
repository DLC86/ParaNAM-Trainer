# ParaNAM Trainer 0.10.2

## What's new

### Vulkan hardware optimization

- FP16 Packed (including FP32 accumulation) and Cooperative Matrix are validated on the complete benchmark step with a maximum relative L2 error of 0.1% for output and gradient against conventional FP32 arithmetic with identical 16-bit storage. The startup self-check on random weights only rejects broken arithmetic (2% output, 5% gradient).
- The standalone hardware benchmark applies this 0.1% limit when comparing a different arithmetic mode at unchanged storage precision. Synthetic kernel probes for scheduling, layout, reduction, barrier and resident gather choices allow 0.1% during offline search. The complete step still enforces 0.01% against untuned kernels using the same arithmetic, independently of the 0.1% arithmetic comparison against FP32. If the tuned kernels fail, the arithmetic-only defaults can still compete. Unrelated precision and loss settings are unchanged.
- Non-finite results and arithmetic candidates exceeding the tolerance are still rejected, with fallback to conventional arithmetic. Rerun Hardware Optimization to calibrate the new native library; profiles from the previous release are no longer compatible.

- Hardware Optimization compares each supported arithmetic mode separately on the complete resident acoustic step, without an isolated-kernel speed preselection. Stable improvements of at least 1% are eligible for kernel tuning and the final benchmark comparison.
- Detailed benchmark results now include each arithmetic candidate, actual precision flags, native, intra-arithmetic kernel and full-step numerical errors, timing, rejection reasons and the selected mode. Unsupported or numerically invalid modes cannot be saved.

**Full changelog:** https://github.com/DLC86/ParaNAM-Trainer/compare/v0.10.1...v0.10.2
