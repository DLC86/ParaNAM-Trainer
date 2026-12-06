# ParaNAM Trainer 0.9.3

## Training presets — #8

Save named personal training presets and recall them in any project. Presets
retain the capture type, epochs, batch size and all advanced training settings,
including optimizer, loss, learning-rate schedules, architecture and A2 flavor.
Static and parametric presets are listed separately. Saving an existing name
updates that preset; deleting it leaves the current project's settings intact.

## Fixed anchor + rotating chunks — #9

The separate capture signal strategy is available for every parametric training
input. The fixed anchor is always the entire usable training region of the selected
input; rotating chunks come from that same WAV. Only Chunk duration is adjustable,
limited to the available training region. Equal-length sections are spaced
uniformly across the source and automatically distributed across physical
training takes, including sparse plans. The exact sample range and dry WAV
association are saved per capture, retained when reordering, and carried into
local and remote training snapshots. Unstable replacements inherit the omitted
take's chunk. No separate anchor or chunk WAV is selected by the user. Older generated dry WAVs are retained; changing to the new strategy requires
regenerating the capture plan.

The normal initial and final reference segments are added automatically. Training
uses the anchor and chunk; held-out evaluation uses the final reference segment.
A project-local manifest records the source sample ranges. Each dry chunk WAV is
shared across captures, and queue snapshots freeze the exact input for every row.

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
