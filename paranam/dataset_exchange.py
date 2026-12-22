"""Versioned interchange for captures rendered outside the trainer.

The public manifest is deliberately independent of capture_project.json and
does not require producers to reproduce the trainer's sampling or filenames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StringConstraints, model_validator

from nam.capture.params import KnobSpec, SwitchSpec, validate_knobs
from nam.capture.project import CaptureEntryModel, KnobModel
from .signals import asset_path, install_signals
from .workspace import Workspace

_Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Number = StrictInt | StrictFloat
FORMAT = "paranam.capture-dataset"
VERSION = 1
SIGNALS = {
    "standard": ("standard.wav", "input_standard.wav"),
    "trunc": ("input-trunc-with-validation.wav", "input_trunc.wav"),
    "tts": ("tts-input-v11.wav", "input_tts_v11.wav"),
    "faverooo": ("faverooo-input-with-validation.wav", "input_faverooo.wav"),
}


class _Definition(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class KnobDefinition(_Definition):
    type: Literal["knob"]
    name: _Name
    min: float
    max: float
    step: float | None = None
    default: float | None = None
    is_gain: bool = False
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_spec(self):
        step = self.step if self.step is not None else (self.max - self.min) / 100
        return KnobSpec(self.name, self.min, self.max, step, self.default, is_gain=self.is_gain)


class SwitchDefinition(_Definition):
    type: Literal["switch"]
    name: _Name
    positions: list[_Name] = Field(min_length=2, json_schema_extra={"uniqueItems": True})
    default: StrictInt | str = 0
    planning_mode: Literal["simple", "complex"] = "complex"
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_spec(self):
        if isinstance(self.default, str):
            if self.default not in self.positions:
                raise ValueError(f"Switch {self.name}: default must name a position")
            default = self.positions.index(self.default)
        else:
            default = self.default
        return SwitchSpec(self.name, tuple(self.positions), default, self.planning_mode)


class CaptureDefinition(_Definition):
    split: Literal["train", "validation"]
    params: dict[str, _Number | str]
    path: _Name
    delay: StrictInt | Literal["auto"] = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetManifest(_Definition):
    model_config = ConfigDict(json_schema_extra={"oneOf": [
        {"required": ["input_signal"], "properties": {
            "input_signal": {"enum": list(SIGNALS)}, "train_input": {"type": "null"},
        }},
        {"required": ["train_input"], "properties": {
            "train_input": {"type": "string", "minLength": 1}, "input_signal": {"type": "null"},
        }},
    ]})
    format: Literal["paranam.capture-dataset"]
    version: Literal[1]
    name: _Name
    sample_rate: Literal[48000] = 48000
    input_signal: Literal["standard", "trunc", "tts", "faverooo"] | None = None
    train_input: _Name | None = None
    validation_input: _Name | None = None
    controls: list[Annotated[KnobDefinition | SwitchDefinition, Field(discriminator="type")]] = Field(min_length=1)
    captures: list[CaptureDefinition] = Field(min_length=2, json_schema_extra={"allOf": [
        {"contains": {"type": "object", "required": ["split"], "properties": {"split": {"const": "train"}}}},
        {"contains": {"type": "object", "required": ["split"], "properties": {"split": {"const": "validation"}}}},
    ]})
    metadata: dict[str, Any] = Field(default_factory=dict)
    input_level_dbu: float | None = Field(default=None, ge=-200, le=200)
    output_level_dbu: float | None = Field(default=None, ge=-200, le=200)

    @model_validator(mode="after")
    def validate_manifest(self):
        if (self.input_signal is None) == (self.train_input is None):
            raise ValueError("Provide exactly one of input_signal or train_input")
        specs = [control.to_spec() for control in self.controls]
        validate_knobs(specs)
        if {capture.split for capture in self.captures} != {"train", "validation"}:
            raise ValueError("Provide at least one train and one validation capture")
        for index, capture in enumerate(self.captures):
            _capture_params(capture, specs, index)
        return self


def _capture_params(capture, controls, index):
    names = {control.name for control in controls}
    if set(capture.params) != names:
        raise ValueError(f"Capture {index}: params must contain exactly the declared control names")
    params = {}
    for control in controls:
        value = capture.params[control.name]
        if isinstance(control, SwitchSpec):
            if isinstance(value, str) and value in control.enum_names:
                params[control.name] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < len(control.enum_names) and float(value).is_integer():
                params[control.name] = control.enum_names[int(value)]
            else:
                raise ValueError(f"Capture {index}: invalid position for switch {control.name}")
        else:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not control.min <= value <= control.max or not np.isfinite(float(value)):
                raise ValueError(f"Capture {index}: {control.name} must be a finite number in [{control.min}, {control.max}]")
            # Imported settings are exact; the planning grid must not snap them.
            params[control.name] = float(value)
    return params


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _finite_json_float(value):
    number = float(value)
    if not np.isfinite(number):
        _reject_constant(value)
    return number


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_manifest(path):
    """Validate structure and control values without creating a project."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=_reject_constant,
                      parse_float=_finite_json_float, object_pairs_hook=_unique_json_object)
    return DatasetManifest.model_validate(data)


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(root, value):
    path = (root / value).resolve()
    if not path.is_file():
        raise ValueError(f"Audio file not found: {value}")
    return path


def _validate_wav(path, *, frames=None, target=False):
    try:
        info = sf.info(path)
        if info.format not in ("WAV", "WAVEX", "RF64") or info.channels != 1 or info.samplerate != 48000:
            raise ValueError(f"{path.name}: audio must be a mono WAV at 48 kHz")
        if frames is not None and info.frames != frames:
            raise ValueError(f"{path.name}: expected {frames} samples, found {info.frames}")
        if info.frames == 0:
            raise ValueError(f"{path.name}: empty audio")
        for block in sf.blocks(path, blocksize=65536, dtype="float64"):
            if not np.isfinite(block).all():
                raise ValueError(f"{path.name}: non-finite audio samples")
            if target and np.any(np.abs(block) >= 1.0):
                raise ValueError(f"{path.name}: digital clipping; render with consistent output headroom")
        return info, _digest(path)
    except (RuntimeError, sf.LibsndfileError) as error:
        raise ValueError(f"Cannot read WAV {path}: {error}") from error


def import_dataset(manifest_path, destination):
    """Create a self-contained workspace atomically, preserving source WAV bytes.

    Validation completes before creating the destination. Existing directories
    are never replaced, including another trainer project or the source dataset.
    """
    source = Path(manifest_path).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Choose a new project folder; the destination already exists")
    manifest = read_manifest(source)
    if manifest.input_signal is not None:
        train_asset, train_name = SIGNALS[manifest.input_signal]
        train_source = asset_path(train_asset)
        mode = manifest.input_signal
    else:
        train_source = _resolve(source.parent, manifest.train_input)
        train_name, mode = "input_custom.wav", "custom"
    train_info, train_hash = _validate_wav(train_source)
    if train_info.frames <= 19 * 48000:
        raise ValueError("Training input must exceed 19 seconds: the first 10 and final 9 seconds are held out")
    validation_source = asset_path("validation.wav")
    validation_info, validation_hash = _validate_wav(validation_source)
    if manifest.validation_input is not None:
        supplied = _resolve(source.parent, manifest.validation_input)
        _, supplied_hash = _validate_wav(supplied, frames=validation_info.frames)
        if supplied_hash != validation_hash:
            raise ValueError("validation_input must be the trainer's bundled validation.wav")
    controls = [control.to_spec() for control in manifest.controls]
    captures, checked = [], {}
    for index, capture in enumerate(manifest.captures):
        path = _resolve(source.parent, capture.path)
        expected = train_info.frames if capture.split == "train" else validation_info.frames
        if path not in checked:
            checked[path] = _validate_wav(path, target=True)
        info, digest = checked[path]
        if info.frames != expected:
            raise ValueError(f"Capture {index} ({path.name}): expected {expected} samples, found {info.frames}")
        if capture.delay == "auto":
            from nam.capture.import_alignment import detect_import_delay
            dry = sf.read(train_source if capture.split == "train" else validation_source,
                          dtype="float32")[0]
            wet = sf.read(path, dtype="float32")[0]
            detected = detect_import_delay(dry, wet, manifest.sample_rate)
            if detected is None:
                raise ValueError(f"Capture {index} ({path.name}): automatic alignment inconclusive; specify delay explicitly")
            capture = capture.model_copy(update={"delay": detected[0]})
        if abs(capture.delay) >= expected:
            raise ValueError(f"Capture {index}: delay must be shorter than its audio")
        captures.append((capture, path, digest, _capture_params(capture, controls, index)))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paranam-dataset-", dir=destination.parent) as temporary:
        stage = Path(temporary).resolve()
        workspace = Workspace.create(stage, manifest.name)
        install_signals(stage, include_tts=mode == "tts", include_trunc=mode == "trunc", include_faverooo=mode == "faverooo")
        if mode == "custom":
            shutil.copyfile(train_source, stage / train_name)
        if _digest(stage / train_name) != train_hash:
            raise ValueError("Training input changed while importing; try again")
        project = workspace.project
        project.knobs = [KnobModel.from_knob_spec(control) for control in controls]
        project.train_input = train_name
        project.validation_input = "input_validation.wav"
        project.user_metadata = dict(manifest.metadata)
        project.input_level_dbu = manifest.input_level_dbu
        project.output_level_dbu = manifest.output_level_dbu
        project.include_initial_corners = False
        project.include_default_as_additional_capture = False
        project.entries = []
        (stage / "captures").mkdir(exist_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat()
        portable = manifest.model_dump(mode="json", exclude_none=True)
        portable["captures"] = []
        for index, (capture, path, digest, params) in enumerate(captures):
            relative = f"captures/import_{index:05d}.wav"
            shutil.copyfile(path, stage / relative)
            if _digest(stage / relative) != digest:
                raise ValueError(f"{path.name} changed while importing; try again")
            project.entries.append(CaptureEntryModel(
                index=index, split=capture.split, params=params, y_path=relative,
                status="captured", delay=capture.delay, captured_at=timestamp,
                is_corner=False, user_metadata={"dataset_metadata": dict(capture.metadata)},
                return_calibration=({"output_level_dbu": manifest.output_level_dbu}
                                    if manifest.output_level_dbu is not None else {}),
            ))
            portable["captures"].append(dict(capture.model_dump(mode="json"), params=params, path=relative))
        train_count = sum(entry.split == "train" for entry in project.entries)
        validation_count = len(project.entries) - train_count
        project.n_train_lhs = train_count
        project.seed = 0
        project.lhs_method = "sobol"
        project.validation_method = "independent"
        workspace.draft_controls = [control.to_dict() for control in controls]
        workspace.preferences.update(
            capture_type="parametric", input_mode=mode, parametric_input_mode=mode,
            custom_input=train_name if mode == "custom" else "",
            n_train=train_count, n_validation=validation_count, seed=0,
            corners=False, lhs_method="sobol", validation_method="independent",
            include_default_as_additional_capture=False,
            dataset_control_metadata={control.name: {"description": control.description, "metadata": control.metadata}
                                      for control in manifest.controls},
            external_dataset={"format": FORMAT, "version": VERSION, "source": source.name},
        )
        if mode == "custom":
            portable["train_input"] = train_name
        if "validation_input" in portable:
            portable["validation_input"] = "input_validation.wav"
        (stage / "dataset_manifest.json").write_text(json.dumps(portable, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        workspace.save()
        from nam.capture.export import update_data_json
        update_data_json(project, stage)
        # A directory rename keeps readers from observing a half-imported project.
        if destination.exists():
            raise ValueError("The destination was created while importing; choose another folder")
        stage.rename(destination)
    return Workspace(destination)


def main():
    parser = argparse.ArgumentParser(description="Import a ParaNAM capture-dataset v1 JSON into a new project")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        workspace = import_dataset(args.manifest, args.destination)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Import failed: {error}\n")
    print(workspace.directory)


if __name__ == "__main__":
    main()
