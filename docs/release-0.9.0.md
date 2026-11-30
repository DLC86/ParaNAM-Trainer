# ParaNAM Trainer 0.9.0

Based on the complete 0.8.6 draft, including FiLMA2 Full/Lite and its capture timing fixes.

- Capture order can minimize control changes or alternate high/low Gain/Drive and Volume/Master settings. Calibration prerequisites retain their required order. Alternating levels is a scheduling heuristic, not a guarantee of lower valve wear.
- Settings can name multiple return inputs on the same audio interface.
- Level calibration is remembered per interface (device name and driver), including send/return/instrument references, output level and the measured-voltage reference. Selecting an interface restores its saved calibration; an interface without saved values leaves the displayed fields unchanged. Calibration remains shared across a simultaneous-input model.
- One Complex Switch per project can use **Simultaneous inputs**, with an explicit input assignment for every position. All positions share sampled physical settings. Capture shows one row per take, records every assigned input in one duplex stream, and saves independent raw audio, targets and QA. The exported model uses the existing switch format.
- Static captures can select multiple named inputs. Each selected input produces its own recordings and static Full/Lite model, with the input name appended to the capture name. Train and validation signals are recorded once per take across all selected inputs.

Input channels must be distinct and separate from the clean timing loopback. Capture counts for simultaneous selectors round up to complete input batches. Use physical controls in planning rules; input assignments and additional virtual positions do not require moving a physical switch. Existing single-input projects keep their routing and model format.

Draft for hardware validation. Includes Windows x64, Linux x86_64 (DEB and tar.gz), macOS Apple Silicon and Intel installers.
