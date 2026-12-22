# External parametric capture datasets, version 1

This is the public interchange format for tools such as circuit simulators.
A producer supplies the control definitions and a list of WAVs with their exact
knob/switch settings. It can generate its own sample points and filenames;
reproducing ParaNAM's Sobol/LHS sampler or internal project files is unnecessary.

The contract is independent of `capture_project.json` and trainer release numbers:

- `format` is `paranam.capture-dataset` and `version` is `1`.
- [JSON Schema](schemas/capture-dataset-v1.schema.json)
- [Complete example](examples/capture-dataset-v1.json)
- [Original integration discussion](https://github.com/DLC86/ParaNAM-Trainer/discussions/6)

## Import

In **Projects**, choose **Import dataset JSON…**, select the manifest, and choose
the parent folder for a new project. All audio is copied into that project;
source WAVs stay unchanged. Existing destination folders are not replaced.
The imported project opens on **Train**, with its captures already available.

For source/package installations, automation can use the headless command:

```sh
python -m paranam.dataset_exchange path/to/dataset.json path/to/new-project
```

Or call the same importer from Python:

```python
from paranam.dataset_exchange import import_dataset
workspace = import_dataset("dataset.json", "new-project")
```

The destination must not exist. Invalid manifests, missing/invalid WAVs and
interrupted copies leave no partially imported destination. The importer keeps
a portable `dataset_manifest.json` inside the new project, with paths rewritten
to the copied files. Control descriptions and producer metadata are retained.

## Manifest

```json
{
  "format": "paranam.capture-dataset",
  "version": 1,
  "name": "Simulated amplifier",
  "input_signal": "standard",
  "controls": [
    {"type": "knob", "name": "Gain", "min": 0, "max": 10, "step": 0.1, "default": 5,
     "description": "Drive before the tone stack"},
    {"type": "switch", "name": "Bright", "positions": ["Off", "On"], "default": "Off",
     "description": "Bright capacitor"}
  ],
  "captures": [
    {"split": "train", "params": {"Gain": 2.5, "Bright": "Off"}, "path": "audio/gain-2.5-off.wav"},
    {"split": "train", "params": {"Gain": 7.5, "Bright": "On"}, "path": "audio/gain-7.5-on.wav"},
    {"split": "validation", "params": {"Gain": 5, "Bright": "Off"}, "path": "audio/validation-gain-5-off.wav"}
  ]
}
```

The three captures illustrate the format, not a recommended training-set size.
Provide enough independent settings to cover the circuit and reserve validation
settings that were not used for fitting.

### Controls and values

Every control has a unique, case-sensitive `name` and a `type`:

- A `knob` has finite `min < max`, an optional positive `step` (default 1% of its range), and an optional
  `default` within its range. `is_gain` optionally marks a Gain/Drive control.
  Values in captures are numbers in the declared units, **not normalized**. The
  importer preserves them exactly, without snapping them to the planning step.
- A `switch` has two or more unique `positions`, in physical/display order.
  `default` can be a position name or its zero-based integer index (default `0`).
  Capture values can also use names or zero-based indices; imported values are
  stored as position names. `planning_mode` can be `simple` or `complex`
  (default `complex`) for subsequent trainer planning.

Every capture's `params` must contain exactly the declared control names, with
values in range. Control `description` strings and optional `metadata` objects
are preserved separately from the neural control definition. Version 1 covers
ordinary parametric knobs and switches; hardware routing and linear-volume
calibration captures are not part of this interchange contract.

### Input signals and WAVs

Choose exactly one training-input definition:

| Field | Meaning |
| --- | --- |
| `input_signal` | One of the bundled signal names below |
| `train_input` | A path to a custom training stimulus WAV |

| `input_signal` | Bundled stimulus file | Duration |
| --- | --- | --- |
| `standard` | [`standard.wav`](../paranam/assets/standard.wav) | 190 s |
| `trunc` | [`input-trunc-with-validation.wav`](../paranam/assets/input-trunc-with-validation.wav) | 57 s |
| `tts` | [`tts-input-v11.wav`](../paranam/assets/tts-input-v11.wav) | 300 s |
| `faverooo` | [`faverooo-input-with-validation.wav`](../paranam/assets/faverooo-input-with-validation.wav) | 109 s |

For **train** captures, render the complete chosen training stimulus through the
circuit at each capture's settings. For **validation** captures, render the
separate bundled [`validation.wav`](../paranam/assets/validation.wav), which is
7 seconds long. A minimum of one capture in each split is required.

All inputs and outputs must be **mono WAV at 48,000 Hz**. A capture must contain
the same number of samples as the stimulus for its split. Do not truncate the
bundled files or remove their head/tail. Output samples must be finite and below
digital clipping; the importer copies WAV bytes without resampling, changing
levels or converting bit depth.
Use the same output scale across captures so knob-dependent level differences
remain in the data.

For custom training signals, the trainer holds out the first 10 and final 9
seconds from fitting. The signal must exceed 19 seconds, with enough remaining
audio for the chosen training window and batch size. `validation_input` is
optional; if supplied, it must reference the exact bundled `validation.wav`.
Arbitrary validation stimuli are not supported by this version.

Paths are resolved relative to the manifest; absolute paths are accepted for
local automation. Relative paths with forward slashes are recommended for
portable datasets. Filenames have no control-value naming convention.

### Optional fields

Each capture can specify:

- `delay`: signed integer sample alignment offset, default `0`. It must be shorter
  than the recording. A sample-synchronous circuit render normally uses `0`.
  Set `"delay": "auto"` to detect the offset from isolated input timing impulses or
  consistent program correlation (up to ±0.2 s). Ambiguous alignment requires an
  explicit integer; the saved portable manifest stores the resolved offset, not
  a new detection request. Original WAV files remain unchanged.
- `metadata`: an arbitrary JSON object, retained under the imported capture's
  `dataset_metadata` namespace and in the portable manifest.

The header accepts:

- `sample_rate`: `48000` (the default).
- `metadata`: model/gear metadata, such as `modeled_by`.
- `input_level_dbu` and `output_level_dbu`: optional model calibration references.
  Omit them when the simulator has no calibrated physical voltage convention.
  These references do not apply gain offsets to the supplied audio.

Unknown structural fields, unsupported versions, non-finite numbers, missing
controls, invalid switch positions and mismatched audio lengths are rejected.
Duplicate JSON object keys and numbers outside the supported finite range are
also rejected instead of silently changing the settings.
Use the `metadata` objects for producer-specific extensions.
