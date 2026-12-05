# ParaNAM Trainer

Capture your gear, train a model, and compare it with the real rig in one desktop app.
ParaNAM supports parametric models with knobs and switches, and batches of static models.

**[Download ParaNAM Trainer](https://github.com/DLC86/ParaNAM-Trainer/releases/latest)** · [0.9.0 release notes](https://github.com/DLC86/ParaNAM-Trainer/releases/tag/v0.9.0)

**New in 0.9.0:** The new **Dual File-normalized ESR loss (Faverooo)** and revised default HyperWavenet A2 training recipe can substantially reduce ESR, including on unseen validation captures, compared with 0.8.5. Existing projects can adopt the new recipe using **Reset to default** in Advanced training settings. Results depend on the rig and dataset.

Other highlights include simultaneous multi-input capture, calibrated multiple sends, a persistent native audio engine with improved recording-integrity checks, experimental FiLMA2 models, bundled Faverooo CaptureStimulus and bulk queue management.

| Model type | Result |
| --- | --- |
| **Parametric** | One `.pnam` with **ParametricSlimmableContainer Full + Lite**, with the controls you defined; HyperWavenet A2 or experimental FiLMA2 Neural/Linear |
| **Static** | An independent `.nam` containing **A2 Full + Lite** for each named capture and selected input |

Both sizes are trained together. There is no Full/Lite choice at capture time;
select the playback size later in a compatible player.

## Credits

ParaNAM Trainer builds on **[Phillip Self](https://github.com/phillipmself)**'s
[parametric trainer](https://github.com/phillipmself/neural-amp-modeler-parametric),
including its capture workflow, parametric models and hypernetwork implementation,
and **[Steven Atkinson](https://github.com/sdatkinson)**'s
[Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler).
Special thanks to **[Faverooo](https://github.com/Faverooo)** for the Dual File-normalized ESR objective, the training recipe that inspired the FiLMA2 presets, and the bundled [ParametricNAM-Capture CaptureStimulus](https://github.com/Faverooo/ParametricNAM-Capture).

Native playback also derives from Phillip Self's NAM Parametric Plugin and
NeuralAmpModelerCoreParametric. This fork's desktop application and extensions
are maintained by [DLC86](https://github.com/DLC86).

See [CREDITS.md](CREDITS.md) for contributors and component-specific attribution,
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licenses and asset sources.

## Install

Choose the package for your computer from the linked release:

| System | Package | Training options |
| --- | --- | --- |
| Windows 10/11 x64 | Setup `.exe` | CPU; optional NVIDIA GPU support |
| macOS Apple Silicon | `.dmg` | Apple Metal or CPU |
| macOS Intel | `.dmg` | CPU |
| Ubuntu/Debian-compatible Linux x64 | `.deb` | CPU; optional NVIDIA GPU support |
| Other compatible Linux x64 desktops | Portable `.tar.gz` | CPU; optional NVIDIA GPU support |

The installers include Python, Qt, PyTorch, the audio libraries and the bundled
capture signals. End users do not need Anaconda, a CUDA toolkit, build tools or a
terminal. Install your audio interface's normal driver.

Windows setup offers optional NVIDIA support, with its progress shown inside the
installer. Linux offers it on first launch. You can also use **Add NVIDIA GPU
support** on the **Train** page; the button is hidden when the component is already
installed. The GPU engine is downloaded from official sources, stored outside the
app and reused across updates. A compatible NVIDIA driver is required. CPU
training and the bundled capture signals work offline.

All 0.9.2 desktop installers include PySide6/Qt 6.12.1. macOS uses Metal where supported, with separate Apple Silicon and Intel packages. The macOS installers require macOS 14 (Sonoma) or newer and include the Cocoa accessibility fixes. Windows 10 22H2/11 and Ubuntu 22.04 or compatible newer distributions remain targeted.
Builds are unsigned, so macOS may require allowing the app through its normal
security interface. Linux packages target Ubuntu 22.04 or newer and compatible
system libraries.

## The workflow

The sidebar contains **Projects → Plan → Capture → Train → Queue → Compare → Editor**.
**Settings** stays at the bottom of the sidebar. You can return to earlier pages
to edit the setup. When the capture plan changes, matching recordings are reused
and other takes stay on disk outside the active plan.

All screenshots below were captured from the real **ParaNAM Trainer 0.9.0** Qt interface,
using the same **Studio Amp Demo** project, dark theme and 1800 × 1440 window.
Interface labels, calibration values and synthetic captures are demonstration data.
The loaded model is an untrained demonstration export; the Queue history is illustrative,
not a model-quality or training-speed benchmark. See the [screenshot capture notes](docs/screenshots/README.md).

### Projects

Create a project with **+ New project**, use **Open project…**, or double-click a
recent project. Opening a project takes you directly to **Plan**. Projects are
saved locally as you work, and file dialogs remember the last folder you opened.
The recent-project list retains up to 100 projects. **Clear cache** removes unused
training instances and unreferenced audio cache files while preserving exported
models and data required by queued jobs.

**Import dataset JSON…** creates a project from parametric captures rendered by
another application, including circuit simulators. Producers can choose their own
settings and filenames using the [capture-dataset v1 format](docs/capture-dataset.md).

![Projects — v0.9.0 project management, dataset import and Clear cache](docs/screenshots/projects.png)

### Settings — routing and level calibration

Choose the audio interface and its driver-reported channels:

- **Send 1 (Main)** feeds the reamp/rig; **Return 1 (Main)** receives the load box or microphone.
- **Add output** and **Add input** configure additional named sends and returns, with optional independent level calibration.
- A separate loopback output/input pair provides the clean timing reference; loopback is enabled by default. Capture inputs must be distinct from the timing loopback.
- **Instrument input** receives the guitar for comparison playback; **Monitor out L/R** feed speakers or headphones.

Disable direct monitoring on channels used for comparison. Capture buffer choices come from the driver: 2048 samples is the default when available, otherwise the highest reported value is used. Interfaces without a selectable buffer show **Driver managed**.

A persistent duplex stream serves meters, Test connection, calibration and captures, using a preallocated native C++ PortAudio callback with a Python fallback. **Test connection** sends a 1 kHz sine wave and shows live sample-peak dBFS meters for configured routes. Return monitoring and capture timing verification are global preferences.

Guided level calibration uses the shared stream. Select a physical send, measure its RMS voltage and enter it to establish the output reference; connect the measured signal directly to the selected return or Instrument input to calibrate its input reference. Frequency and level are adjustable. Output level supports three decimal places and −inf (mute); changing it scales the Send references, loopback playback and remembered measured voltage.

Calibrated additional sends compensate their output relative to Send 1 during capture and Test connection; uncalibrated sends apply no offset. The available output level is automatically limited to prevent compensated sends exceeding digital full scale.

Routing and calibration are remembered per interface and driver, including an explicit **None** interface selection. Capture calibration is retained in each recording/project and frozen training instance, so later Settings changes do not rewrite previous captures.

For simultaneous parametric captures, a missing secondary Return reference inherits the primary calibration. Training uses the highest captured calibration as the common output reference, with attenuation-only dataset compensation and unchanged original WAVs. Static models instead retain each input's own reference without applying a calibration gain; uncalibrated secondary inputs omit output calibration metadata.

See the [level-calibration guide](docs/level_calibration.md) for the procedure.

![Settings — v0.9.0 two sends, two returns, separate loopback and independent calibration](docs/screenshots/settings.png)

*The demo routes DI and Mic to inputs 1 and 3, with separate timing loopback on input/output 2. Send 2 shows its calibrated −2 dB correction.*

### Plan — model type, input signal and controls

Select **Parametric** or **Static** under **Model type**. The training input choices are:

- **Standard** — bundled TONE3000 sweep.
- **TTS input v11** — bundled.
- **Truncated (Phillip Self)** — bundled.
- **Faverooo CaptureStimulus** — bundled for offline use, with the standard held-out validation segments.
- **Custom** — a mono 48 kHz WAV from your computer, with the standard initial/final validation regions.

The separate validation signal is the bundled `validation.wav`. Gradient training excludes the initial 10 and final 9 seconds. Custom WAV import checks the sample rate, channel count and length; NAM's preceding-silence check is bypassed for custom inputs only.

For parametric models, **+ Add control** adds knobs or switches. Knobs support ranges, steps, defaults and optional linear-volume behavior; switches support named positions, defaults and Simple or Complex planning. One switch per project can use **Complex switch from different audio inputs** to assign distinct physical return channels to its positions. The assigned inputs share sampled physical controls and are captured together, with one row per physical take.

The capture plan supports Standard, Maximin, Orthogonal and Near-orthogonal LHS, **Sobol** (default for new projects) and Optimized LHS. Training and validation counts are editable, with recommendations based on the control space and a default validation count of one quarter of training. Validation selection offers independent sampling or farthest-from-train (maximin). Optional corners and an additional default-setting capture improve coverage; a saved seed makes the design reproducible. **Rules** can exclude unwanted combinations (Avoid) or define silent settings (Mute), including combinations of multiple controls. Synthetic Mute captures provide zero-valued targets without requiring physical recordings.

Capture planning normally uses the Normal workflow. In Static mode, parametric planning and controls are hidden; add named captures and select the desired inputs on the next page.

![Plan — v0.9.0 Gain/Tone controls and Source switch mapped to simultaneous DI/Mic inputs](docs/screenshots/plan.png)

<details>
<summary>Faverooo CaptureStimulus and reproducible Sobol capture plan</summary>

![Plan — bundled Faverooo CaptureStimulus, Sobol sampling, validation and seed 42](docs/screenshots/plan-sampling.png)

</details>

### Capture — set the gear and record

For a parametric project, the diagram shows the knob and switch positions for the selected capture. Set the real gear to match, confirm the checkbox, then choose **Record this setting**. **Capture order** can minimize control changes or alternate high/low gain and volume settings (a scheduling heuristic, not a guarantee of reduced valve wear).

Simultaneous-input selectors record all assigned inputs in one duplex stream for each physical setting. The app preserves independent raw recordings, targets and quality checks. Static projects show named captures with one or more selected inputs; each input produces a separate model. Recording a new static Train take also records fresh Validation audio. If validation is interrupted, the previous take is excluded. Individual static captures can be deleted with optional WAV removal; shared and external files are protected.

The table reports latency, peak level and tags/warnings. **Mark as mute** creates a synthetic silent target; **Mark as unstable** excludes an unsuitable setting. Columns remain resizable and the list can be scrolled during recording.

Each recording is aligned independently. Recording integrity checks detect malformed, incomplete or non-finite audio, stream stalls, overflow/underflow and confirmed timing discontinuities. Clean loopback PCM is checked throughout the program, including quiet/periodic passages, and clipped loopback recordings are rejected. Mixed capture routes are detected before parametric training; changing buffer size or measured per-take latency is allowed. Actual digital send and loopback references are archived with each recording. Existing captures are not silently rewritten.

Once every required capture is accepted, continue to **Train**.
See [capture timing](docs/capture_timing_margin.md) and [ASIO capture timing](docs/asio_capture_timing.md).

![Capture — v0.9.0 paired DI/Mic inputs in each physical take, with independent latency and peak columns](docs/screenshots/capture.png)

*The synthetic demo contains 22 logical captures grouped into 11 simultaneous DI/Mic takes; its zero latency is fixture data, not a hardware measurement.*

### Train — metadata and training setup

Set the epochs and training device, then enter the model metadata: **Name**,
**Author**, **Manufacturer**, **Gear model**, **Gear type**, **Tone type** and notes.
For a static batch, each model's name comes from **Capture**, so the Name field is
hidden here. Exported filenames follow the model Name, with filesystem-safe
characters.

**Advanced training settings** is collapsed by default. It includes batch size, optimizer, audio and hypernetwork learning rates, independent decay schedules, NY, MRSTFT, weight decay, waveform objective and architecture-specific controls. Decay cadence can be per epoch, per 62 optimizer updates (A2 cadence), or per 1,000 optimizer updates (Faverooo).

Parametric **Submodel architecture** choices are:

| Architecture | Description |
| --- | --- |
| **HyperWavenet A2** (formerly HyperA2) | Default parametric architecture; configurable hypernetwork hidden size/layers, full or low-rank weight generation and optional dilated convolution conditioning. |
| **FiLMA2 Neural** (experimental) | Shared Full/Lite audio weights with a neural affine conditioner (16 hidden units). |
| **FiLMA2 Linear** (experimental) | Shared Full/Lite audio weights with a linear affine conditioner. |

FiLMA2 jointly trains nested Full (8-channel) and Lite (3-channel) networks, with packed computation and vectorized weight folding. Compatible engines can play the models and bake exact static Full/Lite models at fixed controls without retraining. The legacy HyperWaveNet (Phillip Self) training option has been removed; saved legacy values migrate while retaining unrelated settings.

**Waveform loss** offers MSE, ESR per segment, **Dual File-normalized ESR (Faverooo)** and Dual File-normalized ESR + RMS level (dB). Segment ESR normalizes each real window by its target energy. Dual File-normalized ESR combines pre-emphasized and raw waveform errors normalized by capture energies, with a configurable energy floor. The optional RMS-level term uses a robust Huber penalty on the predicted/target RMS difference in dB. Synthetic Mute captures retain separate zero-target loss; MRSTFT remains optional. These objectives change training weighting, not the definition of reported ESR.

| Default recipe | HyperWavenet A2 | FiLMA2 Neural / Linear | Static A2 |
| --- | --- | --- | --- |
| Optimizer | Adam | Adam | Adam |
| Audio LR | 0.004 | 0.002 | Official NAM A2 recipe |
| Hypernetwork/conditioner LR | 0.001 | 0.002 | — |
| Audio / conditioner decay | 0.994 / 0.998496613 per 62 updates | 0.95 / 0.95 per 1,000 updates | Official NAM A2 recipe |
| Batch size | 16 | 12 | 16 |
| NY | 8192 | 48000 | 8192 |
| Waveform loss | Dual File-normalized ESR | Dual File-normalized ESR | Official NAM A2 recipe |
| Pre-emphasis / raw weight / relative floor | 0 / 1 / 40 dB | 0.85 / 1 / 30 dB | — |

New HyperWavenet A2 projects use 100 epochs, rank 2, a 16-neuron single-hidden-layer hypernetwork, unconditioned dilated convolution kernels and no weight decay. Both FiLMA2 presets use the Faverooo Colab-inspired recipe, including MRSTFT weight 0.0005, gradient clipping 1.0, cuDNN benchmarking on, no weight decay and traditional RMS/SNR weighting off.

Static training follows the official packed NAM A2 recipe: 100 epochs, seed 0, cuDNN benchmarking off and a common −18 dBFS target normalization derived from each member's training recording, applied to both splits and compensated on export to preserve the original recorded output level.

**Reset to default** restores the selected architecture's current recipe and batch size. Existing saved configurations and frozen jobs retain their settings; incompatible recipe/architecture changes require a new training run.

**Train · add to queue** creates a new independent training instance. It does not
replace an earlier run. See the [0.9.0 release notes](https://github.com/DLC86/ParaNAM-Trainer/releases/tag/v0.9.0) for the current recipes and architecture details.

![Train — v0.9.0 model metadata, CPU training and independent queue submission](docs/screenshots/train.png)

<details>
<summary>HyperWavenet A2 / Faverooo loss and experimental FiLMA2 recipe</summary>

![Train — default HyperWavenet A2 recipe with Dual File-normalized ESR (Faverooo) and independent LR schedules](docs/screenshots/train-loss.png)

![Train — experimental FiLMA2 Neural preset with Faverooo loss and per-1000-update schedules](docs/screenshots/train-film.png)

</details>

### Queue — manage jobs, progress and exports

The **Device** column shows where a training job runs. A local job and a Kaggle
job can run at the same time. Remote training supports static `.nam` and
parametric `.pnam` exports.

- **Kaggle.** The desktop installer includes the official [Kaggle CLI](https://github.com/Kaggle/kaggle-cli).
  Select **Kaggle — remote GPU**, click **Kaggle account…** and sign in in your browser.
  ParaNAM obtains the username from the authenticated account. Starting the queue creates a private dataset
  for the selected captures and a private GPU notebook. ParaNAM tracks the
  notebook and imports its completed models. To stop it, use **Open Kaggle
  notebook** from the queue row and stop it on Kaggle. The remote notebook and
  dataset remain in your Kaggle account.
- **Colab (automatic).** Select **Colab — automatic remote GPU**, authorize the Google
  Colab CLI client in **Colab account and GPU…**, paste Google's consent code and
  select a GPU. Start the queue to allocate, upload, train, monitor and import
  automatically. Use Stop to release the runtime. An interrupted connection may
  require Retry or disconnecting the runtime in Colab Manage sessions. Compute
  units may be consumed; free access is not guaranteed. A working system keyring
  is required.
- **Colab (Manual).** Select **Colab (Manual) — run in a notebook** and start the queue to create
  the two input files. Right-click its row and select **Open Colab package…**.
  Sign in to Google in your browser, upload `ParaNAM-Colab.ipynb`, choose a GPU
  runtime and run the cell. Select `paranam-input.zip` at the upload prompt.
  When Colab downloads the result ZIP, select **Import Colab results…** on the
  same row. The Colab run continues independently of training on your computer.

Remote runs use the frozen ParaNAM PyTorch recipe. Live pause and resume from
remote checkpoints are unavailable. Kaggle **Retry** reconnects to an existing
notebook. Use **Retrain** to start a new notebook after a terminal training error.

The queue accepts static batches and parametric jobs and retains completed jobs.
Every instance keeps its own snapshot of recordings, settings and calibration.
You can edit the open project, open another project, or make new captures while
the training queue is processed.

Use **Start queue**, **Pause selected training**, **Cancel selected training** and **Resume** here. Multi-select jobs to pause/resume eligible instances, remove jobs or edit total epochs in bulk. **Move up/down** moves contiguous selections as a block, keeping their internal order. Details are hidden for multiple jobs while the queue layout stays in place.

Inactive jobs can be removed either from the queue only or together with their unused training data (snapshots, checkpoints and intermediate files). Original recordings and exported models are preserved. **Retrain** opens an independent editable copy of the selected job, including queued/running jobs, reusing frozen recording references until a new job snapshots the dataset. The original instance is unaffected. The **Name** column uses the model metadata name (the first member's name for a static batch).

The queue shows the epoch, best Validation ESR, best Train ESR, elapsed
time and ETA. Both best scores refer to Full. Remaining time updates from measured
batch throughput, with measured validation overhead once available. The log includes
iterations per second (it/s). **Full ESR chart**, **Lite ESR chart** and **Training log** show both
sizes separately. Checkpoint selection uses **Validation Full ESR**; both sizes'
scores are retained in exported metadata. Train ESR uses held-out audio from
training captures, while Validation ESR uses the separate validation captures.
While processing, **Start queue** becomes **Pause queue**. It pauses the current
job and leaves the remaining jobs waiting. **Start queue** resumes that job first.
Hover over either chart to inspect the nearest completed epoch: a vertical cursor
and the legend show that epoch's Validation and Train ESR values.

**Export best PNAM/NAM** is available once a suitable checkpoint exists, including
paused or stopped jobs. The button caption follows the selected job's model type.

![Queue — v0.9.0 independent HyperWavenet/FiLMA2 jobs, Full/Lite ESR tabs and Retrain; illustrative history](docs/screenshots/queue.png)

<details>
<summary>Multiple-job selection and bulk controls</summary>

![Queue — two selected jobs, bulk pause/resume/removal and block reordering; details hidden by the app](docs/screenshots/queue-bulk.png)

</details>

Pause takes effect at the next train/validation batch boundary. Resume restores
the last complete checkpoint and restarts the incomplete epoch; it is tied to the
queue instance, not whichever project is open. Recovery is also available after
an interrupted or failed run when a valid checkpoint exists. You can lower batch
size or change the execution device before resuming, but changing optimizer
requires a new training run.

Capture-count recommendations are starting guidelines, not accuracy guarantees. Checkpoint selection and resume behavior depend on the architecture and frozen job settings; FiLMA2 uses a shared selected checkpoint for Full and Lite.

### Compare — play the model and the real gear

The **Compare** sidebar page opens **Play & Compare**. Load a `.nam` or `.pnam`,
select **Full** or **Lite** where supported, then press the **guitar button** for
live instrument input or the **play triangle** for a recorded audition signal.
Only one input source plays at a time; press its button again to stop. The selector
beside the triangle offers eight bundled TONE3000 preview inputs: Brit, Mayer,
Power, Jazz Hop, Fast Thrash, Hammer Lead, Downtown Bass and Garden Bass.
The same source feeds the model and the real reamp send. **Gear** and
**Model** switch the monitored source using the routing from Settings.

Input and Output both span **−20 to +20 dB**, with **0 dB** at the center. Parametric
controls appear on the black amp-style panel. Switches use discrete sliders,
with names aligned to knob labels and position labels aligned to knob values. Click a value to type it; double-click
a knob to restore its default. Typed values apply only after Enter or focus loss.
The model controls appear above **Input → Model size → Output mode → Output**.
The Instrument meter measures input before gain; stereo Monitor meters measure
outputs after gain and IR. Peak dBFS readings sit below the meters.

**Monitor IR** offers the six official Tone3000 preview IRs (Ampeg, Celestion,
Eminence, Mesa, Plate and Spring), plus custom mono/stereo WAV loading. IR defaults
to Off. Loading and resampling run in the background; changes crossfade during
playback. IR processing adds 256 samples (5.33 ms at 48 kHz), affects both Gear
and Model monitoring, and leaves the reamp send unchanged.
Custom IRs have no fixed duration limit and retain their complete tail; memory and
CPU requirements grow with the IR length.

You can change the model, model size and playback buffer while playback is active.
The playback buffer is independent of the capture buffer. Channel routing and
buffer choices are remembered per interface and driver API, including after
disconnecting/reconnecting the device or restarting the app. **Output mode** offers
**Raw**, **Calibrated** and **Normalized**; Calibrated is the default. Calibrated
and Normalized fall back to Raw when the required calibration or loudness data
is unavailable.

![Compare — v0.9.0 native-loaded Full/Lite demo, Gear/Model switching, calibrated output and matching Gain/Tone/Source controls](docs/screenshots/compare.png)

*The same demonstration PNAM is loaded in Compare and Editor. Audio playback is stopped.*

### Editor — edit existing NAM and PNAM models

Open or drag and drop a `.nam` or `.pnam` into **Editor** to edit gear metadata, input/output calibration and supported parametric control names, display order and defaults without retraining. Save in place or save a separate copy. Legacy HyperA2 models migrate to ParametricSlimmableContainer when saved; unsupported legacy fields remain read-only. Exports and Editor saves use compact JSON.

![Editor — v0.9.0 metadata, calibration, control display order and DI/Mic switch defaults without retraining](docs/screenshots/editor.png)

## Use exported models

Parametric `.pnam` files require a PNAM-compatible player, such as the
[NAM Parametric Plugin](https://github.com/DLC86/NamParametricPlugin/releases).
Static `.nam` files use the nested A2 Full/Lite format and need a player that
supports that format. Developers integrating PNAM into hardware can use the
[NeuralAudio PNAM fork](https://github.com/DLC86/NeuralAudio).

Models retain gear metadata, available level calibration and Full/Lite ESR information. The training objectives can weight waveform errors by capture energy without erasing the model's physical level differences across control settings. Calibrated simultaneous inputs use the documented attenuation-only reference compensation. FiLMA2 requires a playback engine that explicitly supports its architecture.

## More information

- [0.9.0 release notes](https://github.com/DLC86/ParaNAM-Trainer/releases/tag/v0.9.0) — current features and training recipes
- [All published releases](https://github.com/DLC86/ParaNAM-Trainer/releases)
- [External capture dataset format](docs/capture-dataset.md)
- [Level calibration](docs/level_calibration.md)
- [Capture timing and safety margin](docs/capture_timing_margin.md)
- [ASIO capture timing](docs/asio_capture_timing.md)
- [State recovery](docs/state-recovery.md)
- [Historical training controls and presets](docs/training-controls.md) and [A2 architecture audit](docs/a2-training-comparison.md) — some settings describe earlier versions
- [Training performance measurements](docs/paranam-performance.md)

## Development

These commands are for contributors; end users use the installer.

```sh
python -m pip install -e '.[test]'
python -m paranam
python -m pytest tests/paranam -q
python -m pip install PySide6==6.12.1 pyinstaller Pillow
python packaging/build.py --flavor CPU
```

Build on the target OS. Windows packaging uses Inno Setup, macOS uses `hdiutil`,
and Linux uses `dpkg-deb`; the native installer workflow provisions these tools.
Windows/Linux bundles use CPU PyTorch with an optional managed NVIDIA engine.
macOS builds use `--flavor Metal`; Intel uses the last official Intel-compatible
PyTorch 2.2.2. The optional Fast CPU backend uses Mike Oliphant's native A2
training kernels. The Windows Fast CPU engine requires AVX2.

ParaNAM is based on DLC86's `Knobs+Switch` trainer branch. The original
documentation is retained in [README_UPSTREAM.md](README_UPSTREAM.md).
See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for
credits and bundled components. The interface uses the TTS logo and title font
from NAM On Steroids; the logo links to [The Tone Scientist](https://shop.thetonescientist.com).

Advanced settings also offer cuDNN benchmark and strict deterministic training for reproducible comparisons. See [reproducible comparisons](docs/training-controls.md#reproducible-comparisons) for scope and limitations.


Unexpected-shutdown recovery preserves damaged files, restores valid state backups,
and rebuilds training progress from complete checkpoints. A recovery notice explains
what was recovered; **Review recovery** offers backup restoration and queue rebuilding
when automatic repair is insufficient. See [recovery details](docs/state-recovery.md).

### Updates

The app checks the published Latest release on GitHub in the background at launch.
A newer version offers **Download and install**, **Release notes**, and **Dismiss**.
Dismiss is remembered for that release, with a clickable blinking LED beside VERSION;
a subsequent release can notify again. Downloads are checked against GitHub's SHA-256
and size. Installation waits for a safe app shutdown, pausing active training first.
Native installers update the installed application and reopen it; system authorization
may be requested on macOS or Debian. Linux portable updates retain the previous app
folder. No update replaces project recordings, queue data or checkpoints.
Every audio routing selector also offers **None**; required capture/playback routes
must be assigned before starting those operations. Unassigned Settings meter channels
read silence and do not receive the test tone.

Headless Linux installer builds also require `xvfb` and `xauth` for the frozen application's native XCB GUI smoke test. These are build/test tools, not end-user package dependencies.
