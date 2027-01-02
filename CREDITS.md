# Credits and acknowledgements

ParaNAM Trainer is a derivative of existing open-source NAM projects. The credits
below identify the origin of the work; they do not replace the original licenses
or imply endorsement by the original authors.

## Original NAM and parametric work

The **Truncated (Phillip Self)** input includes Phillip Self's original
`inputTrunc.wav` from the [training-inputs-v1 release](https://github.com/phillipmself/neural-amp-modeler-parametric/releases/tag/training-inputs-v1).
ParaNAM adds the bundled NAM standard validation prefix/tail without changing
the original 38-second training audio. Exact hashes are in `paranam/assets/manifest.json`.

| Author / project | Contribution used by this application |
| --- | --- |
| **[Phillip Self](https://github.com/phillipmself)** — [neural-amp-modeler-parametric](https://github.com/phillipmself/neural-amp-modeler-parametric) | Original parametric trainer, hypernetwork/conditioning implementation, parametric model families, capture/planning and active-learning foundations. ParaNAM was created from DLC86's `Knobs+Switch` derivative of this project. |
| **Phillip Self** — [NamParametricPlugin](https://github.com/phillipmself/NamParametricPlugin) and [NeuralAmpModelerCoreParametric](https://github.com/phillipmself/NeuralAmpModelerCoreParametric) | Original plugin and parametric inference implementation underlying the native playback runtime. |
| **[Steven Atkinson](https://github.com/sdatkinson)** and NAM contributors — [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler), [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore), [AudioDSPTools](https://github.com/sdatkinson/AudioDSPTools) | Original NAM training/model infrastructure, static NAM/A2 implementation, inference core and resampling infrastructure. Original copyright/license notices remain in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#upstream-neural-amp-modeler-mit-notice) and the pinned dependencies. |
| **[TONE3000](https://github.com/tone-3000)** and NAM/A2 contributors | Published A2 training references and bundled standard capture sweep; web-player IRs and DI preview recordings, as itemized below. |
| **[Carmelo Di Lio (DLC86)](https://github.com/DLC86)** | ParaNAM desktop wizard, packaging, HyperA2 extensions, knobs/switches workflow, calibration, training queue and Compare integration. The native runtime is built from the [DLC86 plugin fork](https://github.com/DLC86/PNAM-Player). |

The exact playback-runtime revision is pinned by the Git submodule
`external/playback-runtime`. Its licenses and third-party notices are bundled
with the application. Upstream commit history retains additional contributor
attribution; this summary does not replace it.

**[Mihir Shrivastava](https://github.com/MihirShrivastav)** — [nam-runtime-x86-turbo](https://github.com/MihirShrivastav/nam-runtime-x86-turbo) inspired the shared A2 SIMD inference kernels used in Compare. The original MIT notice is retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Training loss and numerical libraries

Starting with ParaNAM Trainer 0.11.0 the GPL native training engine resides in [PNAM-Engine](https://github.com/DLC86/PNAM-Engine), while the MIT compute backend and GPU conditioner reside in [cpugrad-PNAM](https://github.com/DLC86/cpugrad-PNAM). The adapted HyperA2 GPU shader is released under MIT with IllusionFpv's permission; the original copyright notices and GPL CPU training paths remain preserved.

**[Mike Oliphant](https://github.com/mikeoliphant)** — [nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer) is the inspiration and source of the native A2 forward/backward kernels used by Fast CPU. ParaNAM integrates the pinned trainer and its dependencies with its own static and parametric Full/Lite training, conditioning and losses. See [PNAM-Engine](https://github.com/DLC86/PNAM-Engine) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the pinned source, original licenses and attribution. The single-submission Vulkan training step, with the loss on the GPU, follows the approach of the Vulkan backend in Mike Oliphant's [cpugrad](https://github.com/mikeoliphant/cpugrad).

**[IllusionFpv](https://github.com/IllusionFpv)** — contributed further performance optimizations to the Fast CPU training backend, as well as the AMD ROCm convolution backward optimization ([PR #11](https://github.com/DLC86/ParaNAM-Trainer/pull/11)). His [cpugrad fork](https://github.com/IllusionFpv/cpugrad) (`pnam` branch: gpugrad Vulkan backend with spectral-convergence MR-STFT and 16-bit support, building on Mike Oliphant's cpugrad) is pinned as the source of ParaNAM's `paranam_cpugrad` native engine, including the Linux library shipped to Kaggle/Colab workers. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the pinned revision and licenses.

**Nicola / IllusionFpv** — [Bolt Trainer](https://github.com/IllusionFpv/bolt-trainer) is a source of GPL native training paths and optimization references in PNAM-Engine.

**Popstar** — the HyperA2 comparison and ideas behind mixed-capture batches, run-length-aware learning-rate scheduling, EMA and adaptive gradient clipping; independently implemented in ParaNAM.

**PANAMA authors** — [Parametric Active-learning for Neural Amp Modeling Assistance](https://arxiv.org/abs/2509.26564), source of the active-learning and sampling methods adapted by the parametric trainer.

**[Faverooo](https://github.com/Faverooo)** — source of the Dual File-normalized
ESR objective and inspiration for the Colab-based FiLMA2 training presets. The
[ParametricNAM-Capture project](https://github.com/Faverooo/ParametricNAM-Capture)
also supplies the bundled CaptureStimulus. ParaNAM adapts these training ideas
and the stimulus to its own Full/Lite training and held-out-audio protocol.

**Christian J. Steinmetz and Joshua D. Reiss** created
[auraloss](https://github.com/csteinmetz1/auraloss), used for audio-focused loss
functions including MRSTFT. The vendored copy in `nam/_dependencies/auraloss`
includes adaptations from the
[Atkinson Advanced Modeling fork](https://github.com/Atkinson-Advanced-Modeling/auraloss).
Its complete Apache-2.0 license is retained in
[nam/_dependencies/auraloss/LICENSE](nam/_dependencies/auraloss/LICENSE).

Reference: Steinmetz, Christian J. and Reiss, Joshua D. (2020),
*auraloss: Audio focused loss functions in PyTorch*, DMRN+15.

The native engine also uses **Eigen's authors and contributors** (MPL-2.0 subset)
and **Niels Lohmann and contributors**' nlohmann/json (MIT). The pinned source
trees retain their notices; the installer includes their license texts.

AudioDSPTools' resampling code also derives from the **iPlug 2 developers**,
**Oli Larkin**, **John Schwartz / Cockos**, **Cockos WDL contributors**, and
**Paul Walker (baconpaul) / Surge Synth Team**'s Lanczos resampler. Their original
notices, including the Lanczos file's specific MIT/BSD-context permission, are
reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Runtime and tools

Thanks to the authors and maintainers of these projects and their dependencies:

| Project | Role / upstream |
| --- | --- |
| Python / Python Software Foundation | Bundled interpreter — [python.org](https://www.python.org/) |
| PySide6 / Qt Project and The Qt Company | Desktop interface — [Qt for Python](https://doc.qt.io/qtforpython/) |
| PyTorch and its contributors | Training and tensor operations — [pytorch.org](https://pytorch.org/) |
| Lightning AI and contributors | PyTorch Lightning, Lightning Fabric and TorchMetrics — [Lightning](https://github.com/Lightning-AI/pytorch-lightning), [TorchMetrics](https://github.com/Lightning-AI/torchmetrics) |
| NumPy, SciPy, librosa and Matplotlib contributors | Numerical, signal-processing, audio-loading and plotting support — [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [librosa](https://librosa.org/), [Matplotlib](https://matplotlib.org/) |
| Matthias Geier and sounddevice contributors; PortAudio authors | Audio-device access and streaming — [sounddevice](https://github.com/spatialaudio/python-sounddevice), [PortAudio](https://github.com/PortAudio/portaudio) |
| SoundFile and libsndfile contributors; Warren Weckesser and wavio contributors | WAV/audio file I/O — [SoundFile](https://github.com/bastibe/python-soundfile), [libsndfile](https://github.com/libsndfile/libsndfile), [wavio](https://github.com/WarrenWeckesser/wavio) |
| Pydantic, filelock, psutil, tqdm and TensorBoard contributors | Validation, process/file handling and training support — [Pydantic](https://github.com/pydantic/pydantic), [filelock](https://github.com/tox-dev/filelock), [psutil](https://github.com/giampaolo/psutil), [tqdm](https://github.com/tqdm/tqdm), [TensorBoard](https://github.com/tensorflow/tensorboard) |
| PyInstaller, Inno Setup, CMake and platform packaging-tool contributors | Application and installer build tools — [PyInstaller](https://pyinstaller.org/), [Inno Setup](https://jrsoftware.org/isinfo.php), [CMake](https://cmake.org/) |

Each component retains its own license. The combined application is distributed
under GPL-3.0-only; original MIT-covered upstream code retains its MIT notice
in THIRD_PARTY_NOTICES.md. Dependencies, fonts, graphics and recordings retain their own terms.

## Recordings, fonts and branding

- **[Faverooo / ParametricNAM contributors](https://github.com/Faverooo/ParametricNAM-Capture)** supply `CaptureStimulus.wav` (MIT). ParaNAM bundles an adaptation with the standard initial 10-second and final 9-second validation regions. The pinned source and hashes are in [paranam/assets/manifest.json](paranam/assets/manifest.json); the license is in [paranam/assets/Faverooo-Capture-LICENSE.txt](paranam/assets/Faverooo-Capture-LICENSE.txt).
- **TONE3000** supplies `T3K-sweep-v3.wav`. The fixed `validation.wav` is distributed
  through **Phillip Self's parametric trainer**. Exact download sources and hashes
  are recorded in [paranam/assets/manifest.json](paranam/assets/manifest.json).
- **TONE3000's web-player contributors** supply the six IRs and eight DI preview
  recordings. Their original MIT license, exact upstream revision, URLs and hashes
  are retained in [the IR collection](paranam/assets/irs/manifest.json) and
  [the preview collection](paranam/assets/previews/manifest.json).
- **The Tone Scientist** supplies the TTS logo. The logo and NAM On Steroids styling/calibration references
  come from [NAM On Steroids / NAM Oversampler](https://github.com/DLC86/NAM-Oversampler).
  Branding retains its owner's rights.
- **TTS input v11** is a user-provided capture signal, included at the repository
  owner's request. Its exact bytes and checksum are recorded in the capture asset
  manifest; the recording retains its owner's rights.
- **The Inter Project Authors** — [Inter](https://github.com/rsms/inter),
  [SIL Open Font License 1.1](paranam/assets/Inter-OFL.txt).
- **The Michroma Project Authors** — [Michroma](https://github.com/googlefonts/Michroma-font),
  [SIL Open Font License 1.1](paranam/assets/Michroma-OFL.txt).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for distribution notices and
the original source/license locations.

The offline WAV alignment, portable hardware profile workflow and Metal timestamp/transfer synchronization improvements were inspired by Mike Oliphant’s [nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer) and [cpugrad](https://github.com/mikeoliphant/cpugrad/commit/8b9168773440d3d37d3754c498920d35824d044f); ParaNAM implements these using its own capture and profile formats.
