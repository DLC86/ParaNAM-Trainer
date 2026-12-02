# README screenshots — ParaNAM Trainer 0.9.0

These images were acquired from the real, unmodified Qt widgets in ParaNAM Trainer.
The application source on main at 05d04741119b501f7e77b29f3480445aab2b1b6b
matches the public v0.9.0 tag (8d2a1564039c9d1592cea955aea7f87fa2b21769)
for paranam/, nam/ and pyproject.toml.

## Capture setup

- Windows, PySide6 / Qt 6.8.3 (the version pinned by the installer workflow).
- Qt Fusion style, the app's bundled dark theme, Inter and Michroma fonts.
- 1800 × 1440 pixels, scale factor 1, English numeric locale, PNG.
- Captured with QWidget.grab() after processing layout and paint events.
- Plan and Train detail images use the real page scroll positions; table columns use the app's normal resizable headers.
- No UI was redrawn, composited, generated or modified in application source.

A screenshot-generation script was sought in the current repository, local workspace,
and historical scripts/ trees associated with the previous screenshot commits
(1a63c86 and dd8e554). None was found there. A temporary capture harness loaded
the existing WizardWindow and real project/queue APIs, with isolated INI preferences
and queue storage. It was kept outside the repository to keep this change limited
to images and documentation.

## Consistent demonstration data

All pages use **Studio Amp Demo**, with Gain and Tone knobs and a Source switch.
DI maps to input 1 and Mic to input 3. Two sends use outputs 1 and 3;
a separate timing loopback uses input/output 2, the guitar uses input 4,
and monitors use outputs 5/6. Capture buffer: 2048 samples; playback buffer: 128.
The example interface enumeration and capabilities are supplied by the harness;
it does not open or play through audio hardware.

The Plan uses bundled Faverooo CaptureStimulus, Sobol sampling, seed 42,
16 training and 4 validation captures, plus the default setting. The two return
positions produce 22 logical captures grouped into 11 physical takes.
Targets are synthetic attenuated/tanh-transformed bundled signals. The displayed
peaks come from those WAVs; zero delay and example calibration values are fixture
data, not measured hardware performance. No recording-integrity or timing claim
is inferred from the screenshots.

The Train details show the shipped default HyperWavenet A2 recipe and the
FiLMA2 Neural preset. Queue entries were created with the real snapshot/store API
for HyperWavenet A2, FiLMA2 Neural and FiLMA2 Linear. The paused job's 50-epoch
ESR history, times and scores are illustrative; no training was run.
Multiple selection deliberately hides job details, as the application does.

Compare and Editor load the same seeded (42), untrained HyperA2 export with
ParametricSlimmableContainer Full/Lite and matching Gain/Tone/DI/Mic controls.
The existing installed native playback library loaded both sizes and processed
finite output from a silent block. Playback remained stopped; no audio hardware
test or model-quality benchmark was performed.

## Verification

All twelve PNGs were visually inspected, including routing/calibration, source
mapping, Faverooo stimulus/loss, architecture recipes, queue selection, native
model controls and Editor fields. Their dimensions and README references were
checked. Only README.md, this capture note and PNG images are included in the
commit. No release notes, installer, application source or build configuration
was changed. The documentation commit uses [skip ci] to avoid triggering a
native-engine rebuild in the general test workflow.
