# ParaNAM Trainer 0.9.3

## What's new since 0.9.2

This release focuses on making training and capture more flexible: move compatible training jobs between local and cloud devices without starting over, train on CPU and GPU concurrently, reduce recording noise with multi-pass captures, and use more robust audio integrity checks.

### Training devices and checkpoint migration

- Train one local CPU or Fast CPU job and one local GPU job simultaneously. Local CPU, GPU and cloud workers retain independent progress, logs, checkpoints and exports.
- Use **Switch training device** in the Queue context menu to move a compatible frozen training instance between Automatic, CPU, GPU, Fast CPU, automatic Colab and Kaggle. Active jobs finish the current epoch and save a durable checkpoint before switching. Inactive jobs can change device when compatible checkpoint state is available; paused jobs stay paused and completed jobs retain their completion state and timestamp.
- Bidirectional PyTorch ↔ Fast CPU checkpoint conversion for supported packed A2 jobs, including model parameters, optimizer state, scheduler progress, epoch/step and checkpoint selection history. Conversion is guarded against incompatible layouts; single-width native migrations and unsupported training modes are not forced.
- Automatic prefers an available GPU, falls back to Fast CPU for compatible fresh jobs, and uses PyTorch CPU when the native backend or recipe is unsupported or an existing PyTorch checkpoint must be resumed without conversion. Existing native checkpoints retain their compatible backend. GPU startup failures can requeue Automatic jobs on CPU.
- Portable checkpoint archives preserve the frozen captures and training settings and rebase paths when restoring between cloud and local environments. Completed interactive Kaggle and automatic Colab jobs also save portable training state when available.
- Manual Colab notebooks and previously submitted legacy Kaggle batch sessions do not expose the same cooperative controls. Device switching is offered only where the current training state can be preserved.

### Kaggle and Colab

- New interactive Kaggle backend using the Kaggle SDK and a Jupyter control session, with a separate training worker, private capture datasets, live progress and log retrieval.
- Pause, Stop and Switch training device requests for interactive Kaggle jobs wait for a complete epoch checkpoint. Download and verify the portable checkpoint before releasing the remote GPU; resume or migrate the saved state without repeating the completed epochs.
- Improved session allocation, response parsing, reconnection, and credential-free error messages. Failed allocations before training starts can be reset using **Reset failed Kaggle allocation** after confirming that the previous session is no longer active. Existing private data and local checkpoints are preserved.
- Checkpoint transfer accepts Jupyter's line-wrapped Base64 responses, verifies individual download parts and the complete archive with SHA-256, retries transient part failures and retains the remote session if the transfer fails. The previous valid local checkpoint is never replaced by an incomplete download.
- Improved automatic Colab checkpoint and device-switch handling, including portable checkpoints at completion where available.
- Existing legacy Kaggle jobs retain their previous monitoring workflow rather than being silently relaunched.

### Training presets — #8

- Save, recall, overwrite and delete named personal **Training preset** entries from Advanced. Presets are shared between projects and listed separately for static and parametric training.
- Presets store batch size and advanced training parameters, including model size, architecture, optimizer, loss and learning-rate schedules. Epoch count and training device remain separate.
- **Default** restores the current default advanced recipe. Modified settings that do not match a saved preset are displayed as **(not saved)**.
- Enable cuDNN Benchmark by default in new static and parametric default recipes, including HyperA2 and both FiLMA2 variants. Deterministic training still forces Benchmark off; existing saved settings and frozen jobs retain their settings.
- Replace the Train action with a compact **Add to queue** button in the right-hand footer.

### Model size — #10

- Select **Packed — Full + Lite**, **Only Full**, or **Only Lite** for static A2, HyperA2 and FiLMA2 training.
- Single-width training evaluates and exports only the chosen width instead of carrying an untrained sibling model. The selected width is frozen into the queued job and incompatible resumes are prevented.
- Packed remains the default. Single-width PNAM exports use standalone HyperWaveNet or FiLMA2 formats; corresponding import, evaluation, metadata and Model Editor support has been updated.
- Native Fast CPU training and export support the new size choices; cross-backend checkpoint migration remains limited to supported packed models.

### Fixed anchor + rotating chunks — #9

- Select **Full length** or **Fixed anchor + rotating chunks** for parametric training inputs. Both the anchor and chunks are derived from the same selected input WAV; a separate anchor or chunk file is no longer needed.
- Bundled inputs preserve their initial 10-second anchor and final 9-second Train ESR region; rotating chunks are drawn from the intermediate training region.
- Custom inputs expose **Fixed anchor duration**, bounded by the input length and the remaining chunk region. Equal-length chunks are distributed across physical training takes, with sample-exact source ranges retained for each capture.
- Queue snapshots and remote bundles retain the corresponding dry WAVs. Replacement captures inherit the omitted take's chunk. Existing recordings are not rewritten; regenerate plans created by older draft implementations if needed.

### Capture order and tube drift/wear — #13

- Add **Fewer knob moves (knobs ×10)** and **Knobs low → high (reset from below)** alongside the existing fewer-control-changes and alternating high/low gain and volume modes.
- Capture order does not change capture identities, recorded files, training/validation membership or the chronological order of completed captures. Volume calibration remains before neural captures.
- Optional **Tube drift/wear check** repeats the first training setting with the identical input at the end of the run. The reference stays visible for comparison and is excluded from training and validation.
- Drift references and their exact dry-input associations are preserved in capture routing and export handling.

### Multi-pass capture

- Choose **Single pass**, **2 passes** or **4 passes** without regenerating the capture plan.
- Re-record the same setting, independently verify and align each take, then average the aligned recordings at unchanged nominal output level. Two-pass and four-pass averages can reduce uncorrelated recording noise by approximately 3 dB and 6 dB respectively under ideal conditions.
- Each pass must pass capture quality and timing checks; a failed pass prevents publication of the averaged result and preserves any previous valid capture.
- Multi-pass applies to real neural/diagnostic captures rather than synthetic mutes or volume-calibration recordings.

### Audio reliability and diagnostics

- Distinguish unreliable driver callback timestamps from actual audio dropouts. Complete the recording after metadata-only timestamp anomalies, then verify the captured signal.
- On framed clean loopback recordings, use all four synchronization markers and a separately estimated broadband response to verify fixed sample positions in short, overlapping 128-sample windows. Exclude suspect callback regions when estimating the reference. Intentional framing silence is not automatically classified as a dropout.
- Accept timestamp-only anomalies when loopback checks pass, recording a warning. Reject failed integrity checks, genuine timing changes, overflow/underflow and incomplete callback blocks.
- Check return channels for exact duplicated nonconstant blocks and unexpected digital-zero blocks, including when a loopback is unavailable. Without a clean reference, sample continuity cannot be proven from a nonlinear return alone.
- Preserve unvalidated raw send/return and loopback WAVs plus timestamp-event diagnostics in the project's history directory when a timestamp review fails; these files are not treated as valid training captures.
- Improved timing and alignment handling for Core Audio/non-ASIO captures, including mid-program timing checks and regression coverage.
- No timing algorithm can guarantee detection of an insertion/deletion fully compensated within silent audio, or every fault confined to an independent nonlinear return channel.

### Queue and training logs

- Expand static batches to inspect individual captures/models, progress, epoch counts, ESR, status and completion details.
- Selecting a batch member shows its own training log. New logs carry member markers; identifiable historical epoch lines remain viewable without attributing ambiguous older lines to a member.
- Use consistent status colors for individual batch members and standalone jobs: Running green, Queued white, Paused gray, Stopped orange, Failed red and Completed cyan.
- **Created** and **Completed** are the final columns; incomplete jobs show a dash for completion time.
- Improved independent worker routing, queue recovery, checkpoint recovery and training status synchronization.

### Packaging and compatibility

- Intel macOS builds target **macOS 12 Monterey** using PySide6/Qt 6.8.3, a compatible Python/PyTorch/dependency stack and a Mach-O minimum-version audit. Other platforms retain Qt 6.12.1.
- Windows x64, Linux x86_64 (DEB and portable tar.gz), macOS Apple Silicon and macOS Intel installers.
- Improved native Fast CPU build/runtime checks and automated regression tests for single-width models, portable checkpoint conversion, remote transfers, capture integrity, presets, chunk strategies, multi-pass capture and queue behavior.

### Notes for existing users

- Existing projects and queued training instances retain their recorded data and frozen training settings. Choose Default in Training preset to adopt the current advanced recipe for new jobs.
- Keep an interactive remote session available if checkpoint transfer fails; use Retry to reconnect and retrieve the checkpoint rather than manually terminating the session.
- Device migration requires a supported checkpoint and training configuration. Exported model weights alone are not a complete resumable training checkpoint.
- Cloud training requires an eligible account, Internet access and provider capacity.

**Full comparison:** [v0.9.2…0.9.3](https://github.com/DLC86/ParaNAM-Trainer/compare/v0.9.2...feature/0.9.3-training-capture)
