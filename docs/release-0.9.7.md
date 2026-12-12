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
