# ParaNAM Trainer 0.9.6

## Improved model loudness normalization

- Adopted the official NAM loudness algorithm from [upstream PR #711](https://github.com/sdatkinson/neural-amp-modeler/pull/711), including the exact reference WAV.
- Loudness now uses seven 250 ms instrument-shaped pink-noise bursts from -39 to -15 dBFS, ITU-R BS.1770 K-weighting, the mean of the per-burst dB levels, and NAM's +3 dB calibration offset.
- Applied to static NAM and parametric PNAM exports (including HyperA2 and FiLMA2), across PyTorch CPU/GPU, Fast CPU, Colab and Kaggle. Parametric measurements use the nominal neural control settings; a separate Linear Volume attenuator retains its existing maximum-volume reference.
- Full and Lite have independent loudness metadata in packed models. The outer metadata represents the highest trained width. Dataset output compensation is reflected in the exported loudness.
- Fixed Fast CPU Only Lite static exports inheriting loudness and compression metadata from the untrained Full slot. Only the trained width is measured in single-width native static exports.
- The model file format and the player's -18 dB normalization target remain unchanged. Previously exported models are not rewritten.

New and intermediate exports from the updated trainer use the new measurement. Cloud jobs already executing older bundled source must use the updated source for subsequent exports.
