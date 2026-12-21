# ParaNAM Trainer 0.10.2

## What's new

### Vulkan hardware optimization

- FP16 Packed (including FP32 accumulation) and Cooperative Matrix now use a maximum relative L2 error of 0.1% for output and gradient validation against conventional FP32 arithmetic with identical 16-bit storage.
- The standalone hardware benchmark applies the same 0.1% limit when comparing a different arithmetic mode at unchanged storage precision. Kernel scheduling, layout, barriers and transfer-only comparisons use a maximum relative L2 error of 0.01%, including in the final benchmark comparison. Unrelated precision and loss settings are unchanged.
- Non-finite results and arithmetic candidates exceeding the tolerance are still rejected, with fallback to conventional arithmetic. Rerun Hardware Optimization to calibrate the new native library; profiles from the previous release are no longer compatible.

**Full changelog:** https://github.com/DLC86/ParaNAM-Trainer/compare/v0.10.1...v0.10.2
