# ParaNAM Trainer 0.9.3

## Training presets — #8

Save named personal training presets and recall them in any project. Presets
retain the capture type, epochs, batch size and all advanced training settings,
including optimizer, loss, learning-rate schedules, architecture and A2 flavor.
Static and parametric presets are listed separately. Saving an existing name
updates that preset; deleting it leaves the current project's settings intact.

## Fixed anchor + rotating chunks — #9

The separate capture signal strategy is available for every parametric training
input. Bundled inputs preserve their original first 10 seconds as the fixed
anchor/lead and their final 9 seconds for Train ESR; rotating chunks are
drawn exclusively from the intermediate training region. Custom inputs expose
Fixed anchor duration: the initial part of the selected WAV is the anchor and
chunks are drawn from the remaining audio. Custom captures retain the standard
timing pre-roll and final held-out reference. Chunk duration is limited to the
remaining source; at least one second is reserved for each custom section.

Equal-length chunks are evenly distributed across physical training takes.
Every capture saves its exact source sample range and dry WAV association;
local/remote queue snapshots retain the exact dry files. Unstable replacements
inherit the omitted take's chunk. No separate WAV for the anchor or chunks is
required. Previously generated recordings remain untouched; regenerate plans
created with older draft implementations to use the new strategy.

## A2 training flavor — #10

Choose Packed (Full + Lite), Only Full or Only Lite for static A2, HyperA2 and
FiLMA2 training. Single-width jobs evaluate the selected width and export that
width only. The choice is frozen into queued jobs and prevents incompatible
checkpoint resumes. Single-width PNAMs use the existing standalone HyperWaveNet
or FiLMA2 branch formats, compatible with the current plugin. Packed remains the
default for existing projects.

## Capture ordering — #13

Additional ordering choices prioritize knob moves at ten times the cost of a
switch flip, sweep knobs low to high, follow serpentine knob/switch sweeps, or
randomize settings. Low-to-high nested sweeps require resetting inner knobs from
below; serpentine sweeps alternate direction. Existing fewer-control-changes and
alternating high/low gain and volume choices remain available.

Ordering preserves capture identities, recordings, train/validation membership,
and the chronology of completed captures. Output-volume calibration is still
completed before neural captures.

An optional drift check repeats the first training setting with exactly the same
input at the end of the run. The reference stays visible in the capture list and
is excluded from the training and validation datasets.

## Installers

Windows x64, Linux x86_64 (DEB and tar.gz), macOS Apple Silicon and macOS Intel.
This release is prepared as a draft for review.

### Local parallel training and Intel Mac compatibility

- Run one local CPU (including Fast CPU) job and one local GPU job simultaneously. The queue keeps independent progress, pause/resume, checkpoints and exports for each slot; cloud jobs remain independent. Automatic uses the CPU slot if no GPU is available.
- Intel macOS installers use Qt/PySide6 6.8.3, Monterey-compatible dependency wheels and a macOS 12 deployment target. All bundled Intel Mach-O binaries must pass the minimum-version audit before packaging. Other platforms retain Qt 6.12.1.
- Training page: compact **Add to queue** button in the right-hand footer, on the same row as Back.

## Training device switching and queue details

- Switch training device from a single job's context menu: Automatic, CPU, GPU or automatic Colab. Running PyTorch jobs finish the current epoch and save its durable checkpoint before migrating; paused jobs retain their paused state. The same instance, frozen dataset, optimizer, schedulers and best checkpoints are retained. Fast CPU and already launched Kaggle/manual Colab jobs cannot migrate because their checkpoint/control protocols differ.
- Static batches expand into individual model rows with epoch, ESR, status and completion information. Created and Completed are the last two columns; incomplete jobs show a dash.

- Enable cuDNN Benchmark by default for static and parametric Default presets and every Submodel architecture recipe (HyperA2, FiLMA2 Linear and FiLMA2 Neural). Deterministic training still forces Benchmark off; existing saved settings are preserved.

Device switching also supports Fast CPU before the first training step and Kaggle before submission (including sending an existing PyTorch checkpoint to Kaggle). Compatible completed jobs retain their completion status and timestamp. Newly completed Kaggle and automatic Colab runs also download a portable PyTorch checkpoint, allowing migration after completion. Native/PyTorch checkpoint conversion and cooperative pause of an already submitted Kaggle version are not supported; no training state is discarded to force a switch.

Automatic now prefers a usable GPU and otherwise selects Fast CPU for compatible fresh jobs, using the CPU slot. If the native engine or recipe is unsupported, or an existing PyTorch checkpoint must be resumed, Automatic uses ordinary PyTorch CPU instead. Native checkpoint instances retain the native backend until a safe cross-backend converter is available.
