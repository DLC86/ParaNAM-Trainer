# ParaNAM Trainer 0.9.0

Based on the complete 0.8.6 draft, including FiLMA2 Full/Lite and its capture timing fixes.

- Capture order can minimize control changes or alternate high/low Gain/Drive and Volume/Master settings. Calibration prerequisites retain their required order. Alternating levels is a scheduling heuristic, not a guarantee of lower valve wear.
- Settings shows Return 1 (Main) followed by named additional returns. Add input appends Return 2, Return 3, and so on directly, with matching optional level calibration fields. All returns and Instrument share the guided calibration dialog and one Apply button for the selected input.
- Level calibration is remembered per interface (device name and driver), including send/return/instrument references, output level and the measured-voltage reference. Selecting an interface restores its saved calibration; an interface without saved values leaves the displayed fields unchanged.
- Additional returns accept an optional dedicated calibration in dBu at 0 dBFS, with guided measurement. For parametric selectors, empty fields inherit the primary Return calibration. These models use the highest captured calibration as their shared output reference and apply only attenuation while loading the dataset. Original WAVs stay unchanged, captured calibration references survive subsequent Settings edits, and clipping is checked before compensation. Static captures apply no calibration level offset: each model receives its own input's calibration, and a blank secondary field leaves that model's output calibration metadata absent, including Full/Lite submodels.
- Test connection shows live meters for the configured return inputs and timing loopback on both native and Python audio paths. The Test connection / Stop test button keeps the same size.
- One switch per project can use Planning → **Complex switch from different audio inputs**, with distinct input assignments in the existing Positions list. In other switches this planning option is disabled and marked (already in use). All positions share sampled physical settings. Capture shows one row per take, records every assigned input in one duplex stream, and saves independent raw audio, targets and QA. The exported model uses the existing switch format.
- Static captures can select multiple named inputs. Each selected input produces its own recordings and static Full/Lite model, with the input name appended to the capture name. Train and validation signals are recorded once per take across all selected inputs.

- Faverooo CaptureStimulus is bundled for offline use, with the standard held-out validation segments. The upstream MIT license and pinned source/hash are included.

- Advanced training settings uses the Submodel architecture selector: HyperWavenet (previously HyperA2), FiLMA2 Neural and FiLMA2 Linear. The old HyperWaveNet (Phillip Self) option is removed; saved legacy recipes remain readable. Explicit Hypernetwork hidden size and hidden layers controls configure the HyperWavenet architecture. Defaults preserve the existing 16-neuron, one-hidden-layer architecture; zero hidden layers selects a linear map. These settings persist per project/preset and changing them prevents resuming an incompatible checkpoint. FiLM keeps its existing fixed conditioner.

Input channels must be distinct and separate from the clean timing loopback. Capture counts for simultaneous selectors round up to complete input batches. Use physical controls in planning rules; input assignments and additional virtual positions do not require moving a physical switch. Existing single-input projects keep their routing and model format.

Draft for hardware validation. Includes Windows x64, Linux x86_64 (DEB and tar.gz), macOS Apple Silicon and Intel installers.
