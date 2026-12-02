# ParaNAM Trainer 0.9.0

> **Major improvement in model accuracy:** ParaNAM Trainer 0.9.0 introduces the new **Dual File-normalized ESR loss (Faverooo)** and a completely revised default training recipe for **HyperWavenet A2**. Together, these improvements can substantially reduce ESR, including on unseen validation captures, compared with the previous training recipe in 0.8.5, resulting in more accurate parametric models. The new recipe is enabled by default for new projects and can be applied to existing projects using **Reset to default** in Advanced training settings. The magnitude of the improvement depends on the rig and dataset.

## What's new since 0.8.5

This release includes all changes developed since 0.8.5, including the features and fixes previously prepared for the unreleased 0.8.6.

### Simultaneous capture and multi-channel routing

- Added simultaneous recording from multiple audio inputs for both parametric and static captures. All selected inputs are recorded in a single duplex stream, with independent raw recordings, targets and recording-quality checks.
- Added **Complex switch from different audio inputs** to parametric switch planning. Assign distinct inputs to positions in the existing Positions list; all positions share the sampled physical control settings. Only one switch per project can use this mode; the option is disabled and marked as already in use for other switches.
- The Capture page displays one row per physical take, and capture counts round up to complete input batches. Planning rules operate on physical controls; changing virtual positions does not require moving a physical switch. Exported models retain the existing switch format.
- Static captures can select multiple named inputs. Each input produces an independent static Full/Lite model, with the input name appended to the capture name. Train and validation signals are each recorded once across all selected inputs.
- Added **Add input** and **Add output** in Settings. Return 1 (Main) and Send 1 (Main) are followed by Return 2, Send 2, etc., with independent routing and optional calibration. Input assignments must be distinct and separate from the clean timing loopback.
- Existing single-input projects retain their routing and model format.
- Added capture ordering options to minimize control changes or alternate high/low Gain/Drive and Volume/Master settings. Required calibration ordering is preserved. Alternating levels is a scheduling heuristic, not a guarantee of reduced valve wear.

### Audio engine, connection test and calibration

- Reworked audio handling around a persistent duplex stream shared by Settings meters, Test connection, calibration and captures. This reduces repeated driver initialization and keeps the stream available across pages and projects where possible.
- Moved audio transfers and timing collection to a preallocated native C++ PortAudio callback, with a Python fallback. Progress, metering and timing analysis run outside the real-time callback.
- Calibration sine generation now uses the shared stream instead of opening a second device stream, avoiding conflicting-stream ASIO device-unavailable errors. Real-time frequency/level changes, start/stop ramp, clipping/purity checks and calibration math are preserved.
- **Test connection now uses a 1 kHz sine wave instead of white noise**, routed to the configured sends and Loopback Send. Live sample-peak dBFS meters cover the configured sends, returns and timing loopback on native and Python audio paths.
- Improved meter stability for steady tones and brief telemetry gaps, with smooth release on falling levels and immediate clearing when stopping the Settings test. The Test connection / Stop test button retains its size.
- Output level is now a three-decimal dBFS spin box with 1 dB increments and support for −inf (mute). Loopback capture playback follows the configured output attenuation. Changing the output level scales the Send calibration references and the remembered RMS voltage.
- Calibration is remembered per interface (device name and driver), including Send, Return, Instrument, output level and measured-voltage references. Selecting an interface restores its saved calibration; an interface without saved values leaves the displayed fields unchanged.
- All returns and Instrument share a guided calibration dialog with one Apply action for the selected input. Each additional return supports optional dedicated calibration in dBu at 0 dBFS.
- Additional sends support guided calibration on a selected physical output. Calibrated secondary Sends compensate their levels relative to Send 1 during capture and Test connection; unchecked or missing calibration applies no offset.
- Output level scales all enabled Send references together and is automatically limited so compensated outputs stay within digital full scale, including during calibration. Unsafe existing levels are reduced along with their references; relaxing the limit never raises the level automatically. Send calibration labels identify the reference dBFS level and show the playback correction separately.
- Parametric input selectors inherit the primary Return calibration when a secondary reference is blank. The highest captured calibration becomes the shared output reference; attenuation-only compensation is applied during dataset loading, without changing original WAVs. Clipping is checked before compensation and captured calibration references survive subsequent Settings edits.
- Static models apply no calibration level offset. Each model retains its input's own calibration; an uncalibrated secondary input leaves output calibration metadata absent, including in Full/Lite submodels.
- Remember the explicit **None** interface selection and per-device channel routes, avoiding unintended reopening of a disabled interface.
- Return monitoring and capture timing verification are now global audio preferences, applied immediately to relevant sessions where safe.

### Recording integrity and alignment

- Reject non-finite samples, malformed or incomplete buffers and invalid recording shapes before saving or alignment.
- Monitor callback timestamps on ASIO and other audio APIs when valid hardware timestamps are available. Track sample positions across missing timestamps, confirm discontinuities instead of rejecting isolated outliers and verify actual clean-loopback PCM around suspicious timestamp jumps.
- Preserve overflow/underflow rejection; improve stream-stall/watchdog diagnostics and capture failure messages.
- Strengthen clean-loopback checks throughout the recorded program, not just at timing blips, including quiet/periodic material and paths without ASIO program verification. Account for marker noise and distinguish timing changes from level changes.
- Reject clipped clean-loopback recordings, flag clipped parametric returns and detect mixed capture devices, drivers or channel routes before parametric training. Buffer and latency differences remain allowed when timing is measured per take.
- Archive the actual digital Send and loopback playback references with each recording. Replacing an input WAV with another of the same length no longer changes the reference for earlier captures.
- Existing recordings are not silently rewritten or realigned by these checks.

### Model architectures and hypernetwork controls

- Added experimental **FiLMA2 Neural** and **FiLMA2 Linear** submodel architectures. Linear uses a linear control-to-affine conditioner; Neural uses an MLP with 16 hidden units.
- Both jointly train nested Full (8 channels) and Lite (3 channels) A2 networks with shared audio weights and conditioner, exporting both widths as FiLMA2 submodels in the existing `ParametricSlimmableContainer` PNAM format.
- Added native loading/playback, control changes, model-size selection and exact static Full/Lite or packed slimmable baking without retraining, preserving output scaling. At fixed controls, affine conditioning folds into standard WaveNet weights. Compatible playback engines are required.
- Optimized FiLMA2 training with packed Full/Lite forward passes and vectorized weight folding. Added shared checkpoint selection/export, pause/resume and separate Full/Lite ESR reporting from the same selected checkpoint. Hypernetwork LR and decay control the FiLM conditioner; unrelated hypernetwork controls, including weight mode, are hidden or disabled.
- Renamed the former HyperA2 architecture to **HyperWavenet A2** in the Submodel architecture selector. Removed the legacy HyperWaveNet (Phillip Self) training option; saved legacy values migrate without resetting unrelated settings.
- Added explicit **Hypernetwork hidden size** and **Hypernetwork hidden layers** controls for HyperWavenet A2. Defaults retain 16 neurons and one hidden layer; zero hidden layers selects a linear map. Settings persist per project/preset, and changing the architecture shape prevents incompatible checkpoint resume. FiLM retains its fixed conditioner.
- New HyperWavenet A2 projects and preset resets default to **Rank 2**. Existing explicit ranks remain unchanged. Rank is only shown in Low rank mode.

### Training losses, defaults and recipes

- Added a parametric **Waveform loss** selector: MSE, ESR per segment, Dual File-normalized ESR (Faverooo), and Dual File-normalized ESR + RMS level (dB).
- ESR per segment normalizes squared error per real target window by target energy, with an editable minimum target RMS to exclude near-silent windows from the waveform term.
- Dual File-normalized ESR combines pre-emphasized and raw waveform MSE, normalized by their respective capture training-region energies. A relative energy floor is derived from the median raw energy of non-mute training captures; pre-emphasis, raw weight and relative floor are editable.
- Optional RMS level loss uses a robust Huber penalty on predicted-versus-target raw RMS difference in dB (3 dB knee), with adjustable weight (default 0.01) and minimum target RMS (default −58 dBFS).
- The new ESR objectives replace traditional capture-level RMS weighting of the waveform term. Synthetic Mute captures retain a separate zero-target loss and are excluded from dual-energy statistics. MRSTFT remains an optional separate term; reported ESR retains its evaluation definition.
- **New HyperWavenet A2 defaults:** Dual File-normalized ESR with pre-emphasis 0, raw weight 1, relative floor 40 dB, no weight decay, audio LR 0.004/decay 0.994, hypernetwork LR 0.001/decay 0.998496613, A2 cadence for both, batch 16, NY 8192, 100 epochs and Adam. Dilated convolution kernels remain unconditioned by default.
- **FiLMA2 presets:** Faverooo Colab-inspired recipe using Adam, audio and conditioner LR 0.002, decay 0.95 per 1,000 optimizer updates, batch 12, NY 48,000, Dual File-normalized ESR (pre-emphasis 0.85, raw weight 1, floor 30 dB), MRSTFT weight 0.0005, no weight decay, gradient clipping 1.0, cuDNN benchmarking on and traditional RMS/SNR normalization off.
- Added exact **per 1,000 optimizer updates** decay cadence, independently selectable for the audio network and conditioner.
- Added **Reset to default** for advanced training settings, restoring the appropriate new-project defaults and batch size. Existing saved configurations and frozen jobs retain their settings unless explicitly changed. Job specs and resume checks preserve loss and schedule options.

### Static A2 training and capture management

- Aligned static training with the official NAM packed A2 recipe: default 100 epochs, batch 16, NY 8192, seed 0 and cuDNN benchmarking off.
- Static training uses a joint −18 dBFS target normalization derived from each static member's training recording, consistently applied to both splits. Export preserves the original recorded output level, including best-checkpoint export; Train ESR accounts for the same target scale.
- Recording a new static Train take also records a fresh Validation take. If the validation pass is interrupted, the previous validation is excluded from training.
- Added **Delete selected capture…** for individual named static captures, with confirmation and optional WAV deletion. Dataset metadata and lists update even after removing the final capture; shared and external files are protected.

### Training inputs and external capture datasets

- Added **Faverooo CaptureStimulus** as a bundled offline input signal, including the standard initial 10-second and final 9-second regions for the training/held-out-audio protocol. The pinned upstream source/hash and MIT license are included.
- Custom WAV import validates sample rate, channel count and length from file metadata.
- Added import of external JSON capture datasets, preserving original WAV recordings, controls and parameter values. The portable manifest format, schema, examples and command-line importer are documented in [docs/capture-dataset.md](https://github.com/DLC86/ParaNAM-Trainer/blob/main/docs/capture-dataset.md).

### Training queue, storage and project management

- Added multi-selection in the Queue, with bulk pause/resume for eligible jobs, removal and total-epoch editing. Single-job-only actions are disabled when multiple jobs are selected.
- Multi-selection hides the details below Move up, Move down, Remove from queue and Open model folder while retaining their allocated layout space, so the queue and its controls stay in place.
- Move up and Move down now support contiguous multi-job selections, moving the entire block by one row while retaining its internal order and selection. Non-contiguous selections and moves beyond the queue boundaries are disabled.
- Retrain can open an independent editable copy of Running and Queued jobs, preserving the original instance and recordings.
- Removing jobs offers **Remove from queue only** or **Remove from queue and delete training data**. The latter removes obsolete snapshots, checkpoints and intermediate files while preserving original captures and exported models.
- Added **Clear cache** for recent projects, cleaning unused training instances and unreferenced audio cache files while protecting queued jobs and required references.
- Retrain editors reuse frozen recording references instead of immediately duplicating WAVs. New jobs still freeze their own immutable dataset.
- Increased the recent-project list limit to 100 and improved project-folder deletion validation and error messages for missing files, invalid paths and access failures.

### Model files and interface refinements

- Exported NAM/PNAM files now use compact, minified JSON, including completed jobs, Export best and Model Editor saves.
- Refined Settings with aligned, equally sized selectors and calibration fields, compact Settings/Refresh/Remove buttons and two-column routing and calibration panels. Additional Send/Return rows remain editable and removable after restoring interface preferences.
- Switch positions use native list selection and double-click renaming in all planning modes, with optional input selectors on the right. Simultaneous-input position names use plain editable text.
- Capture order is right-aligned above the capture list; Custom training input is last. Hypernetwork numeric fields have more display space on macOS, and Train/Compare icons have a darker optical tint.
- Improved capture-table refresh performance for simultaneous takes, Qt selector/popup stability and native interface lifecycle handling.

### Packaging and verification

- Updated native playback and capture runtimes and improved macOS DMG verification and draft-asset publishing safeguards.
- Expanded regression coverage for capture integrity/timing, simultaneous captures and calibration, static normalization and removal, FiLMA2 waveform/gradient parity and baking, loss objectives, scheduler cadence, audio settings, queue storage, bulk actions and layout. Isolated relevant Qt/audio UI tests in release builds.
- Installers are available for Windows x64, Linux x86_64 (DEB and tar.gz), macOS Apple Silicon and Intel.

**Full Changelog**: https://github.com/DLC86/ParaNAM-Trainer/compare/v0.8.5...8d2a1564039c9d1592cea955aea7f87fa2b21769
