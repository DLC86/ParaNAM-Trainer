"""
The capture project: the app's resumable source of truth.

``capture_project.json`` lives in the project folder next to the training-facing
``data.json`` and records the knob specs, the full capture plan (with per-entry
status and measured delay), and the audio-routing settings. It is saved atomically
after every state change so closing the app mid-session never loses work.
"""

from __future__ import annotations

import json as _json
import os as _os
import tempfile as _tempfile
import time as _time
import shutil as _shutil
import zipfile as _zipfile
from datetime import datetime as _datetime
from datetime import timezone as _timezone
from pathlib import Path as _Path
from typing import Any as _Any
from typing import Literal
from typing import Optional as _Optional
from typing import Sequence as _Sequence
from typing import Union as _Union

import numpy as _np
from pydantic import BaseModel as _BaseModel
from pydantic import AliasChoices as _AliasChoices
from pydantic import Field as _Field
from pydantic import PrivateAttr as _PrivateAttr
from pydantic import model_validator as _model_validator

from . import CAPTURE_APP_VERSION as _CAPTURE_APP_VERSION
from .params import DEFAULT_KNOB_STEP
from .params import ControlSpec
from .params import KnobSpec
from .params import SwitchSpec
from .plan_rules import PlanRule
from .planner import CAPTURES_DIRNAME
from .planner import plan_captures as _plan_captures
from .planner import plan_corner_captures as _plan_corner_captures

PROJECT_FILENAME = "capture_project.json"
CAPTURE_AUDIO_OPTION_FIELDS = {"monitor_return_enabled", "verify_asio_timing"}
DATA_FILENAME = "data.json"
MODEL_CONFIG_FILENAME = "model.json"
LEARNING_CONFIG_FILENAME = "learning.json"
# The two parametric architectures are exported side by side, so each gets its own pair.
CONCAT_MODEL_CONFIG_FILENAME = "model_concat.json"
CONCAT_LEARNING_CONFIG_FILENAME = "learning_concat.json"
HYPER_MODEL_CONFIG_FILENAME = "model_hyper.json"
HYPER_LEARNING_CONFIG_FILENAME = "learning_hyper.json"
HYPER_A2_MODEL_CONFIG_FILENAME = "model_hyper_a2.json"
HYPER_A2_LEARNING_CONFIG_FILENAME = "learning_hyper_a2.json"

_PROJECT_VERSION = 1
# Keep every window below one ConcatLSTM processing block (65535 samples) and above the
# active-learning loss mask_first (8192) if using for active learning; else, use
# 8192 for ConcatWavenet or HyperWavenet trainng. see scripts/make_starter_settings.py.
_DEFAULT_NY = 8192


def _backup_checkpoint(path):
    if not path.is_file():
        return
    try:
        with _zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            # Recognize the new non-pickle checkpoint envelope as well as
            # historical PyTorch ZIP files. Inspection never deserializes data.
            safe_format = sorted(names) == [
                "paranam-checkpoint-v1.json", "tensors.safetensors",
            ]
            legacy_format = any(name.endswith("/data.pkl") for name in names)
            if not (safe_format or legacy_format) or archive.testzip() is not None:
                return
    except Exception:
        return  # Keep an existing good backup when the current file is damaged.
    descriptor, temporary = _tempfile.mkstemp(
        prefix=f".{path.name}.backup.", suffix=".tmp", dir=path.parent
    )
    try:
        with _os.fdopen(descriptor, "wb") as dst, path.open("rb") as src:
            _shutil.copyfileobj(src, dst)
            dst.flush()
            _os.fsync(dst.fileno())
        replace_file(temporary, path.with_name(path.name + ".bak"))
    finally:
        if _os.path.exists(temporary):
            _os.unlink(temporary)


def replace_file(source, target, *, keep_checkpoint_backup=True) -> None:
    """Retry brief Windows sharing violations without replacing a good file early."""
    for attempt in range(10):
        try:
            if _Path(target).suffix == ".ckpt":
                with _Path(source).open("r+b") as checkpoint:
                    _os.fsync(checkpoint.fileno())
                if keep_checkpoint_backup:
                    _backup_checkpoint(_Path(target))
            _os.replace(source, target)
            if _Path(target).suffix == ".ckpt" and _os.name != "nt":
                _sync_directory(_Path(target).parent)
            return
        except PermissionError:
            if attempt == 9:
                raise
            _time.sleep(0.01)


def _sync_directory(path):
    try:
        descriptor = _os.open(path, _os.O_RDONLY)
        try:
            _os.fsync(descriptor)
        finally:
            _os.close(descriptor)
    except OSError:
        pass  # Some filesystems do not support flushing directory metadata.


def atomic_write_json(path: _Path, payload: _Any) -> None:
    """
    Flush a complete temporary file before replacement. Mutable JSON state also
    retains the previous valid document as .bak for unexpected-shutdown recovery.
    """
    path = _Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous, previous_data = None, None
    if path.suffix.lower() == ".json":
        for attempt in range(10):
            try:
                previous = path.read_bytes()
                previous_data = _json.loads(previous.decode("utf-8"))
                break
            except (FileNotFoundError, ValueError, UnicodeError):
                previous = None  # Never replace a good backup with corrupt state.
                break
            except PermissionError:
                if attempt == 9:
                    raise
                _time.sleep(0.01)
    # Live fractions can be reconstructed from the epoch checkpoint. Avoid two
    # disk-cache flushes every half second; persist boundaries/status changes.
    live_progress = (
        path.name == "progress.json"
        and isinstance(payload, dict)
        and isinstance(previous_data, dict)
        and payload.get("status") == previous_data.get("status") == "running"
        and "completed_epoch" in payload
        and "completed_epoch" in previous_data
        and "member" in payload
        and "member" in previous_data
        and payload["completed_epoch"] == previous_data["completed_epoch"]
        and payload["member"] == previous_data["member"]
    )
    fd, tmp_path = _tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    backup_tmp = None
    try:
        with _os.fdopen(fd, "w", encoding="utf-8") as fp:
            if path.suffix.lower() in (".nam", ".pnam"):
                _json.dump(payload, fp, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            else:
                _json.dump(payload, fp, indent=4)
                fp.write("\n")
            fp.flush()
            if not live_progress:
                _os.fsync(fp.fileno())
        if path.suffix.lower() == ".json" and not live_progress:
            if previous is not None:
                backup_fd, backup_tmp = _tempfile.mkstemp(
                    prefix=f".{path.name}.backup.", suffix=".tmp", dir=path.parent
                )
                with _os.fdopen(backup_fd, "wb") as backup:
                    backup.write(previous)
                    backup.flush()
                    _os.fsync(backup.fileno())
                replace_file(backup_tmp, path.with_name(path.name + ".bak"))
                backup_tmp = None
        replace_file(tmp_path, path)
        if _os.name != "nt" and not live_progress:
            _sync_directory(path.parent)
    except BaseException:
        try:
            _os.unlink(tmp_path)
        except OSError:
            pass
        raise
    finally:
        if backup_tmp is not None:
            try:
                _os.unlink(backup_tmp)
            except OSError:
                pass


class KnobModel(_BaseModel):
    type: Literal["knob"] = "knob"
    name: str
    min: float
    max: float
    step: float = DEFAULT_KNOB_STEP
    default: _Optional[float] = None
    avoid_zero: bool = False
    is_gain: bool = False
    avoid_max: bool = False
    sampling_bias: str = "linear"
    clean_volume: bool = False
    mute_at_min: bool = False
    mute_at_max: bool = False
    avoid_below: _Optional[float] = None
    avoid_above: _Optional[float] = None

    def to_knob_spec(self) -> KnobSpec:
        return KnobSpec(
            name=self.name,
            min=self.min,
            max=self.max,
            step=self.step,
            default=self.default,
            avoid_zero=self.avoid_zero,
            is_gain=self.is_gain,
            avoid_max=self.avoid_max,
            avoid_below=self.avoid_below,
            avoid_above=self.avoid_above,
            sampling_bias=self.sampling_bias,
            clean_volume=self.clean_volume,
            mute_at_min=self.mute_at_min,
            mute_at_max=self.mute_at_max,
        )

    @classmethod
    def from_knob_spec(cls, knob: ControlSpec) -> "KnobModel | SwitchModel":
        if isinstance(knob, SwitchSpec):
            return SwitchModel(**knob.to_dict())
        return cls(**knob.to_dict())


class SwitchModel(_BaseModel):
    type: Literal["switch"] = "switch"
    name: str
    enum_names: list[str]
    default: int = 0
    planning_mode: str = "complex"
    option_indices: _Optional[list[int]] = None
    input_channels: _Optional[list[int]] = None

    def to_knob_spec(self) -> SwitchSpec:
        return SwitchSpec(
            self.name, tuple(self.enum_names), self.default, self.planning_mode,
            None if self.option_indices is None else tuple(self.option_indices),
            None if self.input_channels is None else tuple(self.input_channels),
        )


class WindowModel(_BaseModel):
    """
    Per-split data.json windowing defaults. The app assumes dedicated train and
    validation input files, so both splits default to the whole file sliced into
    fixed-length windows.
    """

    start_seconds: float = 0.0
    stop_seconds: _Optional[float] = None
    ny: _Optional[int] = _DEFAULT_NY


class CaptureInputModel(_BaseModel):
    channel: _Optional[int] = _Field(default=None, ge=1, strict=True)
    name: str = _Field(min_length=1)
    output_level_dbu: _Optional[float] = _Field(default=None, ge=-200, le=200, allow_inf_nan=False)
    calibration_value_dbu: _Optional[float] = _Field(default=None, ge=-200, le=200, allow_inf_nan=False)

    @_model_validator(mode="after")
    def clean_name(self):
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Use a non-empty capture input name")
        return self


class SendOutputModel(_BaseModel):
    channel: _Optional[int] = _Field(default=None, ge=1, strict=True)
    name: str = _Field(min_length=1)
    input_level_dbu: _Optional[float] = _Field(default=None, ge=-200, le=200, allow_inf_nan=False)
    calibration_value_dbu: _Optional[float] = _Field(default=None, ge=-200, le=200, allow_inf_nan=False)
    dbu_reference: _Optional[tuple[float, float]] = None
    voltage_reference: _Optional[tuple[float, float]] = None
    level_offset_db: float = _Field(default=0.0, ge=-400, le=400, allow_inf_nan=False)


class AudioSettingsModel(_BaseModel):
    """
    Devices are stored by name (not index): indices shift as devices come and go, so
    they are resolved by name each session. Channels are 1-based, matching how
    interfaces label their jacks.
    """

    host_api: _Optional[str] = None
    output_device: _Optional[str] = None
    input_device: _Optional[str] = None
    output_channel: _Optional[int] = 1
    input_channel: _Optional[int] = 1
    capture_inputs: list[CaptureInputModel] = _Field(default_factory=list)
    send_outputs: list[SendOutputModel] = _Field(default_factory=list)
    instrument_input_channel: _Optional[int] = None
    monitor_output_left: _Optional[int] = None
    monitor_output_right: _Optional[int] = None
    monitor_return_enabled: bool = True
    verify_asio_timing: bool = _Field(
        default=False,
        validation_alias=_AliasChoices("verify_asio_timing", "prewarm_enabled"),
    )
    # Optional second I/O pair (on the same devices) wired as a direct loopback: a timing
    # reference (the original timing blips and a broadband pilot) goes out
    # ``loopback_output_channel`` and is patched straight back into
    # ``loopback_input_channel``. It stays undistorted no
    # matter how hard the amp is driven, so the delay is measured from it instead of the
    # (increasingly smeared) amp return. It also sees none of the amp's own knob-dependent
    # tone-stack group delay, which is real behaviour the model must learn rather than
    # have corrected away -- that is why it, and not the amp return, drives the
    # sub-sample correction in nam.capture.session.
    #
    # It only stands in for the amp path where it shares that path's conversion chain: it
    # tracks latency on the route it actually travels, so anything the capture route
    # crosses that the loopback does not -- an ADAT/optical link to a second interface
    # above all -- is invisible here, and can move the capture by several samples whenever
    # that link re-locks while this measurement does not budge. A mispatched loopback has
    # exactly this signature, and once cost a whole project: the loopback read one
    # constant across 93 captures while the amp path moved over 4.6 samples. Both delays
    # are now recorded per capture (QAModel.loopback_delay / amp_return_delay) and
    # compared at LOOPBACK_CROSSCHECK_SAMPLES, which is what makes that visible while it
    # is happening. Both must be set to enable the loopback.
    # Defaults to channel 2 (on both directions) so a fresh setup starts with the
    # loopback enabled without colliding with the channel-1 default of the main path.
    loopback_output_channel: _Optional[int] = 2
    loopback_input_channel: _Optional[int] = 2
    # Device buffer/block size in frames passed to the audio stream. 0 lets
    # PortAudio pick an optimal block size.
    blocksize: int = 0
    # Suggested stream latency, in seconds, or one of PortAudio's per-device presets
    # ("low"/"high"). This is the single biggest lever on the round trip: sounddevice
    # defaults to "high", which on an iD44 asks for a 0.1 s input buffer and lands the
    # measured delay near 8400 samples, where "low" or an explicit few milliseconds
    # reaches DAW territory. Small values raise the risk of a dropout mid-capture, which
    # is why SounddeviceRecorder fails the capture outright on an over/underflow rather
    # than saving corrupted audio.
    #
    # Changing it mid-project is fine: ``delay`` is measured and stored per capture, and
    # a buffer change moves the round trip by a whole number of samples, so it shifts the
    # blip response and its energy peak together and leaves the sub-sample timebase in
    # nam.capture.session untouched.
    latency: _Union[float, Literal["low", "high"]] = "low"

    @_model_validator(mode="after")
    def unique_capture_inputs(self):
        if (len({s.channel for s in self.capture_inputs if s.channel is not None}) != sum(s.channel is not None for s in self.capture_inputs)
                or len({s.name.casefold() for s in self.capture_inputs}) != len(self.capture_inputs)):
            raise ValueError("Use distinct capture input channels and names")
        channels = [s.channel for s in self.send_outputs if s.channel is not None]
        if len(set(channels)) != len(channels) or len({s.name.casefold() for s in self.send_outputs}) != len(self.send_outputs):
            raise ValueError("Use distinct send output channels and names")
        return self

    def stream_fingerprint(self) -> str:
        """
        Identifies the stream configuration a capture was recorded through. Captures
        made through different configurations have legitimately different round-trip
        delays, so QA compares each capture's delay only against others that share this.
        """
        return (
            f"{self.input_device}|{self.output_device}|{self.host_api}"
            f"|in{self.input_channel}|out{self.output_channel}"
            f"|lb{self.loopback_input_channel}>{self.loopback_output_channel}"
            f"|bs{self.blocksize}|lat{self.latency}"
            + ("|sends" + ",".join(f"{s.channel}@{s.level_offset_db:.6g}" for s in self.send_outputs if s.channel is not None)
               if any(s.channel is not None for s in self.send_outputs) else "")
        )

    @property
    def loopback_enabled(self) -> bool:
        return (
            self.loopback_output_channel is not None
            and self.loopback_input_channel is not None
        )


class QAModel(_BaseModel):
    # dBFS (0 = full scale, negative below). Projects saved before this was tracked in
    # dB store a linear 0-1 amplitude here instead; see migrate_legacy_peak_values.
    peak: _Optional[float] = None
    # Compare repeated dry stimulus segments; None means no valid reference.
    replicate_esr: _Optional[float] = _Field(default=None, ge=0, allow_inf_nan=False)
    # Offline WAV alignment, distinct from live interface latency.
    imported_delay: _Optional[int] = None
    clipping: _Optional[bool] = None
    impulse_detected: _Optional[bool] = None
    delay_disagreement: _Optional[bool] = None
    # The clean loopback and the amp return disagreed about the delay by more than the
    # cross-check tolerance (a mispatched loopback or a routing change). ``None`` when
    # no loopback was used for this capture.
    loopback_disagreement: _Optional[bool] = None
    end_delay: _Optional[float] = None
    clock_drift_samples: _Optional[float] = None
    end_timing_detected: _Optional[bool] = None
    # The two measured delays themselves, not just the boolean above. A mispatched
    # loopback once went undetected across a whole project because the tolerance was
    # wider than the drift; a per-capture record of both numbers is what makes that
    # visible after the fact instead of only in aggregate.
    loopback_delay: _Optional[int] = None
    amp_return_delay: _Optional[int] = None
    # Shift, in samples, applied to the target before it was written, to put it on the
    # project's timebase (see CaptureSession._alignment). Always within half a sample --
    # it is the rounding residue of the delay label. ``None`` when no correction was
    # applied.
    subsample_shift: _Optional[float] = None
    # Sub-sample position of the loopback blip response's energy peak: what the delay
    # label and the shift are both derived from. A timing fault is only diagnosable after
    # the fact if the number the timebase was built from was written down at the time.
    peak_delay: _Optional[float] = None
    # What each timing blip read on its own. Two that disagree mean a dropout during the
    # count-in, and such a capture is untrustworthy however ordinary its other fields look.
    blip_delays: list[int] = _Field(default_factory=list)
    messages: list[str] = _Field(default_factory=list)
    recheck_messages: list[str] = _Field(default_factory=list)
    recheck_unavailable: list[str] = _Field(default_factory=list)


class CaptureEntryModel(_BaseModel):
    index: int
    input_path: _Optional[str] = None  # Shared dry signal for anchor/chunk captures.
    capture_id: _Optional[str] = None
    capture_name: _Optional[str] = None
    input_channel: _Optional[int] = _Field(default=None, ge=1)
    input_name: _Optional[str] = None
    take_group: _Optional[str] = None
    # Physical ADC reference at capture time. An empty mapping records an
    # explicitly uncalibrated take; None identifies a legacy recording.
    return_calibration: _Optional[dict[str, float]] = None
    validation_from_tail: bool = False  # Static WAV import reserves the last 9 seconds.
    capture_passes: _Optional[Literal[1, 2, 4]] = None  # Actual physical recording count, if known.
    user_metadata: dict[str, _Any] = _Field(default_factory=dict)
    split: Literal["train", "validation", "gain"]
    params: dict[str, float | str]
    y_path: str
    status: Literal["pending", "captured"] = "pending"
    delay: _Optional[int] = None
    captured_at: _Optional[str] = None
    is_corner: _Optional[bool] = None
    qa: _Optional[QAModel] = None
    # ``AudioSettingsModel.stream_fingerprint()`` at the time this was captured. Buffer
    # size and stream latency are the user's to change mid-project -- a session that
    # has to run at a bigger buffer to stay glitch-free should not be a broken project --
    # and each capture carries its own measured ``delay``, so a change is harmless. What
    # it would otherwise break is the delay-consistency check, which flags a capture whose
    # delay departs from the project's typical value; recording the configuration lets
    # that check compare like with like instead of firing on every capture after a
    # deliberate change. ``None`` for captures made before this was recorded.
    stream_config: _Optional[str] = None
    # Generated zero-target WAV, not a physical recording. Shown as Captured / Mute.
    synthetic_mute: bool = False
    # Populated ONLY for an Avoid/Unstable replacement. Persist its source
    # capture's path so unmarking the source removes the correct extra row.
    replaces_avoided_capture: _Optional[str] = None


class CaptureProject(_BaseModel):
    # Trainer workspaces use the user's profile for these two switches.
    _global_capture_audio_options: bool = _PrivateAttr(default=False)
    version: int = _PROJECT_VERSION
    name: str = ""
    capture_type: Literal["parametric", "static"] = "parametric"
    # Preserve the evaluation split of older frozen jobs. Editable Trainer
    # workspaces use the first 9 seconds for static validation from 0.9.4.
    static_validation_from_head: bool = False
    capture_level_dbfs: _Optional[float] = _Field(
        default=0.0, le=0, allow_inf_nan=False
    )
    user_metadata: dict[str, _Any] = _Field(default_factory=dict)
    knobs: list[KnobModel | SwitchModel]
    seed: int = 0
    plan_rules: list[PlanRule] = _Field(default_factory=list)
    # Exact settings classified during capture. These are not generalized
    # across the knob space unless the user explicitly defines a separate rule.
    muted_settings: list[dict[str, float | str]] = _Field(default_factory=list)
    avoided_settings: list[dict[str, float | str]] = _Field(default_factory=list)
    # Legacy undo history, used only to restore marked rows from older projects.
    capture_mark_history: list[dict[str, _Any]] = _Field(default_factory=list)
    dynamic_capture_counter: int = 0
    train_input: str = "input_train.wav"
    validation_input: str = "input_validation.wav"
    sample_rate: _Optional[int] = None
    input_level_dbu: _Optional[float] = _Field(default=None, allow_inf_nan=False)
    output_level_dbu: _Optional[float] = _Field(default=None, allow_inf_nan=False)
    train_window: WindowModel = _Field(default_factory=WindowModel)
    validation_window: WindowModel = _Field(
        default_factory=lambda: WindowModel(ny=317270)
    )
    audio: AudioSettingsModel = _Field(default_factory=AudioSettingsModel)
    entries: list[CaptureEntryModel] = _Field(default_factory=list)
    unused_recordings: dict[str, dict[str, _Any]] = _Field(default_factory=dict)
    # The number of LHS training points requested at plan-generation time. Recorded
    # explicitly rather than derived from ``entries_for_split("train")`` because that
    # count grows when corner captures are added, which would otherwise make the
    # planned LHS size drift every time the project is reopened.
    n_train_lhs: int = 0
    lhs_method: Literal["standard", "maximin", "orthogonal", "near_orthogonal", "sobol", "optimized"] = "standard"
    validation_method: Literal["independent", "farthest"] = "independent"
    include_initial_corners: bool = False
    # None identifies legacy plans, whose LHS draws included the default.
    # New plans explicitly record whether default is an additional capture.
    include_default_as_additional_capture: _Optional[bool] = None
    # The lead this project's captures are labelled against, when it is not the current
    # constant. Absent for anything captured under the stateless timebase, which is the
    # normal case; present for a project captured before it.
    #
    # It used to be seeded from whichever capture was recorded first, and every later one
    # shifted to match -- so a single bad measurement silently became the whole project's
    # timebase, unchecked. Captures now derive theirs from their own loopback blip peak
    # (see CaptureSession._alignment) and share nothing. But a project part-captured under
    # the old scheme has captures written against this offset, and resuming it with a
    # different one would leave the two groups a fraction of a sample (or worse) apart, so
    # it is read back as the alignment lead and finished without recapturing anything.
    #
    # No capture ever measures a value in here; it survives only by being carried forward
    # when the plan is regenerated. Once present it applies unconditionally and is released
    # only by clear_captures -- see session.alignment_lead for why that must not depend on
    # whether the project currently has captures, and CaptureSession._alignment_lead for
    # the rejection of a value too large to be a converter's offset.
    alignment_reference: _Optional[float] = None
    # Hardware-specific pre-peak margin, calibrated from a clean loopback. Increasing
    # it rebases ALL existing delay labels by the same integer; WAVs and fractional
    # shifts stay unchanged. Separate from the legacy, potentially corrupt reference.
    alignment_lead_samples: _Optional[float] = _Field(
        default=None, gt=0, allow_inf_nan=False
    )
    # The capture app version this project was created under, stamped once at creation and
    # carried forward unchanged (including when the plan is regenerated) -- it dates the
    # project, not the last thing to touch it. ``None`` means the project was created
    # before the version was recorded at all, which is the only comparison anything needs
    # to make: such a project predates captures_raw/, so captures made before it was
    # reopened here have no raw recordings behind them.
    #
    # Deliberately not tied to ``version`` above. That gates loading on an exact match, so
    # bumping it would refuse every project made by an earlier release; this field is
    # additive, which is what lets those projects open and carry on untouched.
    created_with_version: _Optional[str] = None
    output_gain: _Optional[dict[str, _Any]] = None
    output_gain_state: dict[str, _Any] = _Field(default_factory=dict)
    control_name_history: list[dict[str, str]] = _Field(default_factory=list)

    def knob_specs(self) -> tuple[ControlSpec, ...]:
        return tuple(knob.to_knob_spec() for knob in self.knobs)

    def control_specs(self) -> tuple[ControlSpec, ...]:
        return self.knob_specs()

    def entries_for_split(
        self, split: Literal["train", "validation"]
    ) -> list[CaptureEntryModel]:
        return [entry for entry in self.entries if entry.split == split]

    def classification_for_entry(self, entry: CaptureEntryModel) -> _Optional[str]:
        """An exact setting may be shown in Capture while excluded from training."""
        if entry.split not in ("train", "validation"):
            return None
        if entry.params in self.avoided_settings:
            return "avoid"
        if entry.synthetic_mute or entry.params in self.muted_settings:
            return "mute"
        return None

    def remove_avoid_replacements(self, entry: CaptureEntryModel) -> list[CaptureEntryModel]:
        """Retire only rows created to replace this exact Unstable capture.

        Never delete WAVs: if a replacement was already recorded, keep its
        entry metadata in the unused-recordings archive for possible recovery.
        Legacy rows without provenance are deliberately left untouched.
        """
        removed = []
        for candidate in tuple(self.entries):
            if candidate.replaces_avoided_capture != entry.y_path:
                continue
            if candidate.status == "captured":
                self.unused_recordings.setdefault(candidate.y_path, {
                    "entry": candidate.model_dump(mode="json"), "context": None,
                })
            self.entries.remove(candidate)
            removed.append(candidate)
        return removed

    def clear_capture_classification(self, entry: CaptureEntryModel) -> None:
        """A successfully re-recorded setting becomes an ordinary data capture."""
        kind = self.classification_for_entry(entry)
        if kind is not None:
            marked = self.muted_settings if kind == "mute" else self.avoided_settings
            if entry.params in marked:
                marked.remove(entry.params)
            if kind == "avoid":
                self.remove_avoid_replacements(entry)
        self.unused_recordings.pop(entry.y_path, None)

    def pending_entries(self) -> list[CaptureEntryModel]:
        return [
            entry for entry in self.entries
            if entry.status == "pending" and self.classification_for_entry(entry) is None
        ]

    def captured_entries(self, *, include_synthetic=False) -> list[CaptureEntryModel]:
        return [
            entry for entry in self.entries
            if entry.status == "captured" and (
                (include_synthetic and entry.synthetic_mute)
                or self.classification_for_entry(entry) is None
            )
        ]

    def input_for_split(self, split: Literal["train", "validation", "gain"]) -> str:
        return self.train_input if split == "train" else self.validation_input

    def input_for_entry(self, entry: CaptureEntryModel) -> str:
        return entry.input_path or self.input_for_split(entry.split)

    def window_for_split(
        self, split: Literal["train", "validation", "gain"]
    ) -> WindowModel:
        return self.train_window if split == "train" else self.validation_window


def new_project(
    knobs: _Sequence[ControlSpec],
    *,
    n_train: int,
    n_validation: int,
    seed: int = 0,
    lhs_method: str = "standard",
    validation_method: str = "independent",
    name: str = "",
    train_input: str = "input_train.wav",
    validation_input: str = "input_validation.wav",
    plan_rules: _Sequence[PlanRule] = (),
    include_default_as_additional_capture: _Optional[bool] = None,
) -> CaptureProject:
    """
    Plan every capture up front and return a project ready to save. Nothing is
    recorded yet: all entries start pending.
    """
    train, validation = _plan_captures(
        knobs, n_train=n_train, n_validation=n_validation, seed=seed,
        lhs_method=lhs_method,
        validation_method=validation_method,
        rules=tuple(r for r in plan_rules if r.kind == "avoid"),
        include_default_as_additional_capture=include_default_as_additional_capture,
    )
    entries = [
        CaptureEntryModel(
            index=planned.index,
            split=planned.split,
            params=planned.params,
            y_path=planned.y_path,
        )
        for planned in train + validation
    ]
    return CaptureProject(
        name=name,
        knobs=[KnobModel.from_knob_spec(knob) for knob in knobs],
        plan_rules=list(plan_rules),
        seed=seed,
        train_input=train_input,
        validation_input=validation_input,
        entries=entries,
        n_train_lhs=n_train,
        include_default_as_additional_capture=include_default_as_additional_capture,
        lhs_method=lhs_method,
        validation_method=validation_method,
        created_with_version=_CAPTURE_APP_VERSION,
        output_gain_state=(
            {"linear_volume_context_version": 2}
            if any(getattr(control, "clean_volume", False) for control in knobs)
            else {}
        ),
    )


CORNER_Y_PATH_PREFIX = "corner_"


def _is_corner_entry(entry: CaptureEntryModel) -> bool:
    if entry.is_corner is not None:
        return entry.is_corner
    return _Path(entry.y_path).name.startswith(CORNER_Y_PATH_PREFIX)


def add_corner_captures(project: CaptureProject) -> tuple[list[CaptureEntryModel], int]:
    """
    Add the initial "corner" captures (knob-range extremes) to ``project`` as pending
    ``train`` entries, in addition to whatever is already planned. Corners whose setting
    already appears in the plan (an LHS point or an earlier corner) are skipped, so calling
    this again after adding LHS points -- or twice -- never duplicates a capture.

    They go in after the last train entry rather than at the end of the plan: they are
    training captures, so the user records them alongside the rest of the training set and
    reaches the validation section only once training is done.

    Uses each knob's Gain/Drive marking (see :class:`~nam.capture.params.KnobSpec`) to shape
    the corner set. Mutates ``project.entries`` in place but does not save; the caller saves.
    Returns the added entries and the count of distinct corners skipped as duplicates.
    """
    knobs = project.knob_specs()
    specs = tuple(knob.to_param_spec() for knob in knobs)
    existing_keys = {
        tuple(entry.params[spec.name] for spec in specs) for entry in project.entries
    }
    existing_keys.update(
        tuple(point[spec.name] for spec in specs)
        for point in project.avoided_settings
    )
    train_indices = [entry.index for entry in project.entries if entry.split == "train"]
    next_index = max(train_indices) + 1 if train_indices else 0
    corner_count = sum(1 for entry in project.entries if _is_corner_entry(entry))

    planned, skipped = _plan_corner_captures(
        knobs,
        exclude=existing_keys,
        index_offset=next_index,
        filename_start=corner_count,
        rules=tuple(r for r in project.plan_rules if r.kind == "avoid"),
    )
    added = [
        CaptureEntryModel(
            index=capture.index,
            split=capture.split,
            params=capture.params,
            y_path=capture.y_path,
            is_corner=True,
        )
        for capture in planned
    ]
    insert_at = next(
        (
            position
            for position, entry in enumerate(project.entries)
            if entry.split == "validation"
        ),
        len(project.entries),
    )
    project.entries[insert_at:insert_at] = added
    return added, skipped



def classify_capture(
    project: CaptureProject,
    entry: CaptureEntryModel,
    classification: Literal["mute", "avoid"],
) -> tuple[CaptureProject, list[CaptureEntryModel]]:
    """Mark one existing capture and extend the plan without hiding its row.

    The marked setting remains selectable for a later recording but contributes
    neither WAV data nor a required capture until successfully re-recorded.
    A mute mark creates an exact virtual zero-output target, never a generalized
    mute rule for other settings or switch states.
    """
    from .planner import (
        _capture_grid_values, _decode_named_params,
        _quantize_to_capture_grid, _settings_key,
        _planned_from_params, sample_raw_settings,
    )
    from .plan_rules import allows

    if classification not in ("mute", "avoid"):
        raise ValueError("Classification must be mute or avoid")
    if project.capture_type != "parametric" or entry.split not in ("train", "validation"):
        raise ValueError("Only parametric training/validation settings can be classified")
    if classification == "mute":
        # Mute marks do not replace Sobol/Corner/Validation slots.
        draft = project.model_copy(deep=True)
        row = next((
            item for item in draft.entries
            if item.split == entry.split and item.params == entry.params
        ), None)
        if row is None:
            raise ValueError("Selected Mute setting no longer exists")
        previous_kind = draft.classification_for_entry(row)
        if previous_kind not in (None, "avoid"):
            raise ValueError("Setting already classified")
        if previous_kind == "avoid":
            # An Avoid point becomes a normal zero-target dataset capture.
            # Its added replacement is no longer needed, but preserve any
            # original WAV archived when the point first became Unstable.
            draft.avoided_settings.remove(row.params)
            draft.remove_avoid_replacements(row)
        draft.muted_settings.append(dict(row.params))
        if row.status == "captured":
            draft.unused_recordings[row.y_path] = {
                "entry": row.model_dump(mode="json"), "context": None
            }
        return draft, []
    if all(isinstance(knob, SwitchSpec) for knob in project.knob_specs()):
        raise ValueError("Switch-only states cannot be dynamically replaced with another distinct setting")
    draft = project.model_copy(deep=True)
    matches = [
        row for row in draft.entries
        if row.y_path == entry.y_path and row.split == entry.split
    ]
    if len(matches) != 1:
        raise ValueError("The selected capture is no longer part of this plan")
    old = matches[0]
    if any(row is not old and row.params == old.params for row in draft.entries):
        raise ValueError("A setting shared by multiple capture splits cannot be classified separately")
    specs = tuple(knob.to_param_spec() for knob in draft.knob_specs())
    knobs = draft.knob_specs()
    key = _settings_key(old.params, specs)
    blocked = [
        _settings_key(row, specs)
        for row in draft.muted_settings + draft.avoided_settings
    ]
    if key in blocked:
        raise ValueError("This combination has already been classified")
    attr = "muted_settings" if classification == "mute" else "avoided_settings"
    getattr(draft, attr).append(dict(old.params))
    # Keep the original row and its WAV on disk. captured_entries() excludes
    # classified points, so a prior recording cannot silently enter training.
    # Retain its original take for safe handling during later Plan regeneration.
    if old.status == "captured":
        draft.unused_recordings[old.y_path] = {
            "entry": old.model_dump(mode="json"), "context": None,
        }
    occupied = {_settings_key(row.params, specs) for row in draft.entries}
    occupied.update(blocked)
    occupied.add(key)
    added = []

    def acceptable(params):
        identity = _settings_key(params, specs)
        if identity in occupied or not allows(draft.plan_rules, params):
            return False
        for spec in specs:
            if spec.type == "switch":
                if params[spec.name] not in spec.enum_names:
                    return False
                continue
            v = float(params[spec.name])
            if ((spec.avoid_zero and v == spec.min)
                or (spec.avoid_max and v == spec.max)
                or (spec.avoid_below is not None and v < spec.avoid_below)
                or (spec.avoid_above is not None and v > spec.avoid_above)):
                return False
        return True

    def append_point(params, *, split, prefix, corner=False):
        for _ in range(100000):
            number = draft.dynamic_capture_counter
            draft.dynamic_capture_counter += 1
            start = max((r.index for r in draft.entries if r.split == split), default=-1) + 1
            planned = _planned_from_params(
                prefix, split, specs, [params],
                index_offset=start, filename_start=number,
            )[0]
            if (planned.y_path not in {r.y_path for r in draft.entries}
                    and planned.y_path not in draft.unused_recordings):
                break
        else:
            raise ValueError("Unable to reserve a unique name for an additional capture")
        row = CaptureEntryModel(
            index=planned.index, split=split, params=planned.params,
            y_path=planned.y_path, is_corner=corner,
            replaces_avoided_capture=old.y_path if classification == "avoid" else None,
            # Replace the omitted training take using its exact dry stimulus.
            # This keeps the original chunk quota and never falls back to the
            # project's first/default chunk for a dynamically added setting.
            input_path=old.input_path if split == old.split else None,
            user_metadata=({"input_chunk": dict(old.user_metadata["input_chunk"])}
                           if split == old.split and "input_chunk" in old.user_metadata else {}),
        )
        before = next(
            (i for i, existing in enumerate(draft.entries)
             if existing.split == "validation" and split == "train"),
            len(draft.entries),
        )
        draft.entries.insert(before, row)
        occupied.add(_settings_key(params, specs))
        added.append(row)

    # Unstable captures provide no useful training signal, so replace them
    # with a fresh point in the same split. Mute captures instead provide an
    # exact virtual silence target and never need a generic replacement.
    # Keep Complex Switch states fixed when drawing Unstable replacements.
    is_corner = bool(old.is_corner) or _Path(old.y_path).name.startswith("corner_")
    special = _Path(old.y_path).name.startswith("mute_edge_")
    if classification == "avoid" and not special:
        fixed = {
            knob.name: old.params[knob.name]
            for knob in knobs
            if isinstance(knob, SwitchSpec) and knob.planning_mode == "complex"
        }
        fixed.update(
            {knob.name: knob.max for knob in knobs
             if isinstance(knob, KnobSpec) and knob.clean_volume}
        )
        replacement = None
        for attempt in range(16):
            candidate_seed = (
                draft.seed + 2654435761 * (draft.dynamic_capture_counter + attempt + 1)
            ) % (2**32)
            try:
                points = sample_raw_settings(
                    specs, 64, seed=candidate_seed, lhs_method=draft.lhs_method
                )
            except ValueError:
                # Orthogonal LHS only accepts n=p², p prime.
                points = sample_raw_settings(
                    specs, 49, seed=candidate_seed, lhs_method=draft.lhs_method
                )
            for raw in points:
                values = _decode_named_params(
                    _quantize_to_capture_grid(
                        raw, specs, default_step=DEFAULT_KNOB_STEP
                    ), specs
                )
                values.update(fixed)
                if acceptable(values):
                    replacement = values
                    break
            if replacement is not None:
                break
        if replacement is None:
            raise ValueError(
                "No unused valid setting was found to replace this capture. "
                "Broaden the allowed range or reduce the requested captures."
            )
        append_point(
            replacement, split=old.split,
            prefix="dynamic_train" if old.split == "train" else "dynamic_val",
        )

    # A marked muted CORNER is an exact virtual anchor. If LHS/Sobol has not
    # already sampled the nearest adjacent grid step on an axis at its minimum,
    # add the corresponding corner-adjacent training capture. Move one control
    # at a time: for a two-gain mute at (0,0), both (step,0) and (0,step)
    # may be non-muted, and moving both together would lose this information.
    if classification == "mute" and is_corner:
        for knob, spec in zip(knobs, specs):
            if not isinstance(knob, KnobSpec) or knob.clean_volume:
                continue
            endpoint = old.params[knob.name]
            if endpoint not in (knob.min, knob.max):
                continue
            grid = _capture_grid_values(spec, DEFAULT_KNOB_STEP)
            if not grid:
                continue
            if endpoint == knob.min:
                values = [v for v in grid if v > endpoint]
                step = values[0] if values else None
            else:
                values = [v for v in grid if v < endpoint]
                step = values[-1] if values else None
            if step is None:
                continue
            # Only training samples count; held-out validation must remain held out.
            if any(
                row.params[knob.name] == step
                and draft.classification_for_entry(row) is None
                for row in draft.entries if row.split == "train"
            ):
                continue
            params = dict(old.params)
            params[knob.name] = step
            if acceptable(params):
                append_point(params, split="train", prefix="mute_edge", corner=False)
    return draft, added


def save_project(project: CaptureProject, project_dir: _Path) -> _Path:
    path = _Path(project_dir) / PROJECT_FILENAME
    exclude = (
        {"audio": CAPTURE_AUDIO_OPTION_FIELDS} if project._global_capture_audio_options else None
    )
    atomic_write_json(path, project.model_dump(mode="json", exclude=exclude))
    return path


def load_project(project_dir: _Path) -> CaptureProject:
    path = _Path(project_dir) / PROJECT_FILENAME
    with path.open() as fp:
        payload = _json.load(fp)
    version = payload.get("version")
    if version != _PROJECT_VERSION:
        raise ValueError(
            f"Unsupported capture project version {version!r}; expected {_PROJECT_VERSION}"
        )
    project = CaptureProject.model_validate(payload)
    # Older versions removed marked rows, retaining only their Undo snapshots.
    # Reconstitute them once, leaving their classification and original WAV intact.
    for item in project.capture_mark_history:
        if "entry" not in item:
            continue
        original = CaptureEntryModel.model_validate(item["entry"])
        if project.classification_for_entry(original) is None:
            continue
        if any(
            row.y_path == original.y_path
            or (row.split == original.split and row.params == original.params)
            for row in project.entries
        ):
            continue
        position = min(max(0, int(item.get("position", len(project.entries)))), len(project.entries))
        project.entries.insert(position, original)
    project.capture_mark_history.clear()
    # Surface bad knob definitions at load time rather than when planning/recapturing.
    project.knob_specs()
    return project


def reconcile_with_disk(project: CaptureProject, project_dir: _Path) -> list[str]:
    """
    Bring entry statuses back in line with the files actually on disk and return
    human-readable notes about anything that changed or looks off.

    A captured entry whose WAV has disappeared goes back to pending (its delay and QA
    are stale evidence about a file that no longer exists). A pending entry whose WAV
    already exists is left pending — the file's provenance is unknown, so the note
    warns that capturing will overwrite it.
    """
    project_dir = _Path(project_dir)
    notes: list[str] = []
    for entry in project.entries:
        wav_path = project_dir / entry.y_path
        exists = wav_path.is_file()
        if entry.status == "captured" and not exists:
            entry.status = "pending"
            entry.delay = None
            entry.captured_at = None
            entry.qa = None
            notes.append(
                f"{entry.y_path}: recorded as captured but the file is missing; "
                "reset to pending."
            )
        elif entry.status == "pending" and exists:
            notes.append(
                f"{entry.y_path}: file exists but is not recorded as captured; "
                "capturing this setting will overwrite it."
            )
    known = {str(_Path(entry.y_path)) for entry in project.entries}
    known.update(str(_Path(path)) for path in project.unused_recordings)
    # Automatic second max-volume pass is an auxiliary WAV, never a row
    # in the capture plan. Treat it as owned by its primary reference.
    known.update(
        str(_Path(repeat_path))
        for entry in project.entries
        for repeat_path in [
            entry.user_metadata.get("output_gain", {}).get("repeat_y_path")
        ]
        if repeat_path
    )
    captures_dir = project_dir / CAPTURES_DIRNAME
    if captures_dir.is_dir():
        for wav_path in sorted(captures_dir.glob("*.wav")):
            relative = str(wav_path.relative_to(project_dir))
            if relative not in known:
                notes.append(f"{relative}: not part of this project's plan.")
    return notes


def find_clearable_entries(
    project: CaptureProject, project_dir: _Path
) -> list[CaptureEntryModel]:
    """
    Entries :func:`clear_captures` would touch: every entry recorded as captured, plus
    any pending entry whose WAV is still on disk.

    That second group matters. Regenerating the plan resets a captured entry to pending
    but leaves its WAV, and until the user accepts or declines the offer to restore it
    (see :func:`find_recoverable_entries`) the file -- and the timebase it was written
    against -- is still live. Reporting only ``captured_entries()`` called such a project
    "nothing to clear" in exactly the state a caller comes here to get out of.
    """
    project_dir = _Path(project_dir)
    return [
        entry
        for entry in project.entries
        if entry.status == "captured" or (project_dir / entry.y_path).is_file()
    ]


def clear_captures(project: CaptureProject, project_dir: _Path) -> list[str]:
    """
    Put every capture in this project back to pending and delete its WAV, so the project
    starts its captures over. Does not save; the caller saves. Returns a note per entry.

    Covers everything :func:`find_clearable_entries` finds, not just entries recorded as
    captured: a pending entry whose WAV is still on disk is offered back to the user as
    recoverable (see :func:`find_recoverable_entries`) and would be marked captured again
    on the next open, undoing this, if its file were left behind.

    ``captures_raw/`` is left alone. Those recordings are the only record of what the rig
    actually did, which is what a timing fault has to be diagnosed from after the fact,
    and each is overwritten when its entry is captured again.

    Clears ``alignment_reference`` for the same reason the entries are cleared: it exists
    only to describe the timebase those captures were written against, and applying it to
    captures made after them would be applying it to captures that never used it.
    """
    project_dir = _Path(project_dir)
    notes: list[str] = []
    for entry in find_clearable_entries(project, project_dir):
        wav_path = project_dir / entry.y_path
        try:
            if wav_path.resolve().is_relative_to(project_dir.resolve()):
                wav_path.unlink(missing_ok=True)
        except OSError as exc:
            notes.append(f"{entry.y_path}: could not delete ({exc}); left as is.")
            continue
        repeat_path = entry.user_metadata.get("output_gain", {}).get("repeat_y_path")
        if repeat_path:
            auxiliary = (project_dir / repeat_path).resolve()
            root = (project_dir / CAPTURES_DIRNAME).resolve()
            if auxiliary.is_relative_to(root):
                try:
                    auxiliary.unlink(missing_ok=True)
                except OSError as exc:
                    notes.append(f"{repeat_path}: could not delete ({exc}).")
                else:
                    entry.user_metadata.get("output_gain", {}).pop("repeat_y_path", None)
        entry.status = "pending"
        entry.delay = None
        entry.captured_at = None
        entry.qa = None
        entry.stream_config = None
        notes.append(f"{entry.y_path}: cleared.")
    project.alignment_reference = None
    project.alignment_lead_samples = None
    return notes


def migrate_legacy_peak_values(
    project: CaptureProject, project_dir: _Path
) -> list[str]:
    """
    Recompute ``qa.peak`` in dBFS for captures saved back when it was a linear 0-1
    amplitude. dBFS is never positive, so a stored value greater than 0 is
    unambiguously the old format; those entries' capture WAVs are re-read from disk
    and the peak is recalculated (rather than just converting the stored number, in
    case the on-disk audio has since changed). Does not save; the caller saves.
    Returns a note per entry that was migrated.
    """
    from ..data import wav_to_np
    from .audio import peak_to_dbfs
    from .session import CLIPPING_THRESHOLD

    project_dir = _Path(project_dir)
    notes: list[str] = []
    for entry in project.entries:
        if entry.status != "captured" or entry.qa is None or entry.qa.peak is None:
            continue
        if entry.qa.peak <= 0:
            continue
        path = project_dir / entry.y_path
        try:
            y = _np.asarray(wav_to_np(path), dtype=_np.float32).squeeze()
        except Exception as exc:
            notes.append(f"{entry.y_path}: could not recompute peak from WAV ({exc}).")
            continue
        peak = float(_np.max(_np.abs(y))) if len(y) else 0.0
        entry.qa.peak = peak_to_dbfs(peak)
        entry.qa.clipping = peak >= CLIPPING_THRESHOLD
        notes.append(f"{entry.y_path}: peak migrated to {entry.qa.peak:.1f} dBFS.")
    return notes


def _data_json_delays(project_dir: _Path) -> dict[str, _Optional[int]]:
    """
    Map each capture's project-relative ``y_path`` to the ``delay`` recorded for it in
    an existing ``data.json``, if one is present and readable. Returns an empty mapping
    when there is no usable data.json.
    """
    path = _Path(project_dir) / DATA_FILENAME
    if not path.is_file():
        return {}
    try:
        with path.open() as fp:
            payload = _json.load(fp)
    except (OSError, ValueError):
        return {}
    delays: dict[str, _Optional[int]] = {}
    for split in ("train", "validation"):
        for item in payload.get(split) or []:
            y_path = item.get("y_path")
            if y_path is None:
                continue
            delays[str(_Path(y_path))] = item.get("delay")
    return delays


def find_recoverable_entries(
    project: CaptureProject, project_dir: _Path
) -> list[tuple[CaptureEntryModel, _Optional[int]]]:
    """
    Pending entries whose capture WAV already exists on disk *and* is recorded in an
    existing ``data.json``. Regenerating the plan (e.g. with the same seed) resets entry
    statuses to pending but leaves the WAV files and data.json in place, so these
    captures can be restored instead of recaptured.

    Returns ``(entry, delay)`` pairs, where ``delay`` is the value data.json recorded for
    that capture (``data.json`` does not record QA or ``captured_at``, so those are
    reconstructed when the entry is restored).
    """
    project_dir = _Path(project_dir)
    delays = _data_json_delays(project_dir)
    recoverable: list[tuple[CaptureEntryModel, _Optional[int]]] = []
    for entry in project.entries:
        if entry.status != "pending":
            continue
        key = str(_Path(entry.y_path))
        if key not in delays:
            continue
        if not (project_dir / entry.y_path).is_file():
            continue
        recoverable.append((entry, delays[key]))
    return recoverable


def mark_captured(
    entry: CaptureEntryModel,
    *,
    delay: _Optional[int],
    qa: QAModel,
    stream_config: _Optional[str] = None,
) -> None:
    entry.status = "captured"
    entry.delay = delay
    entry.qa = qa
    entry.stream_config = stream_config
    entry.captured_at = _datetime.now(_timezone.utc).isoformat(timespec="microseconds")

