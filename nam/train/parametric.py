import json as _json
from math import isfinite as _isfinite
from math import log10 as _log10
from dataclasses import dataclass as _dataclass
from dataclasses import fields as _fields
from pathlib import Path as _Path
from time import time as _time
from collections.abc import Sequence as _Sequence
from typing import Any as _Any
from typing import Optional as _Optional
from typing import Tuple as _Tuple
from warnings import warn as _warn

import librosa as _librosa
import matplotlib.pyplot as _plt
import pytorch_lightning as _pl
import torch as _torch
from lightning_fabric.utilities.warnings import (
    PossibleUserWarning as _PossibleUserWarning,
)
from pytorch_lightning.callbacks import ModelCheckpoint as _ModelCheckpoint
from torch.utils.data import DataLoader as _DataLoader
from torch.utils.data import Sampler as _Sampler

from nam._training_defaults import (waveform_loss_scale as _waveform_loss_scale,
    synthetic_mute_loss_weight as _synthetic_mute_loss_weight,
    synthetic_mute_loss_normalized as _synthetic_mute_loss_normalized)
from nam.capture.export import MUTE_ANCHOR_DEFAULTS as _MUTE_ANCHOR_DEFAULTS
from nam.capture.export import mute_anchor_settings as _mute_anchor_settings
from nam.data import ConcatDataset as _ConcatDataset
from nam.data import Dataset as _Dataset
from nam.data import Split as _Split
from nam.data import apply_joint_dataset_hooks as _apply_joint_dataset_hooks
from nam.data import get_joint_dataset_hooks as _get_joint_dataset_hooks
from nam.data import init_dataset as _init_dataset
from nam.models import _fast_conv1d
from nam.models.losses import segment_esr as _segment_esr
from nam.models.losses import dual_file_esr as _dual_file_esr, dual_file_energies as _dual_file_energies, dual_file_esr_settings as _dual_file_esr_settings
from nam.models.losses import DUAL_FILE_ESR_MODES as _DUAL_FILE_ESR_MODES
from nam.models.losses import RMS_LEVEL_LOSS_MODE as _RMS_LEVEL_LOSS_MODE
from nam.models.losses import rms_level_loss as _rms_level_loss, rms_level_loss_settings as _rms_level_loss_settings
from nam.models.losses import waveform_loss_settings as _waveform_loss_settings
from nam.models.exportable import Exportable as _Exportable
from nam.models.metadata import UserMetadata as _UserMetadata
from nam.models.parametric import HyperWaveNet as _HyperWaveNet
from nam.models.parametric import HyperA2 as _HyperA2
from nam.models.parametric import FiLMA2 as _FiLMA2
from nam.models.parametric import ParametricDataset as _ParametricDataset
from nam.models.parametric import ParametricNet as _ParametricNet
from nam.models.parametric._anchors import anchor_output as _anchor_output
from nam.models.parametric._anchors import AnchorWindow as _AnchorWindow
from nam.models.parametric._anchors import anchor_window as _anchor_window
from nam.models.parametric._anchors import (
    as_held_trajectory as _as_held_trajectory,
)
from nam.models.parametric._anchors import (
    sample_param_trajectories as _sample_param_trajectories,
)
from nam.models.parametric._anchors import sample_raw_params as _sample_raw_params
from nam.models.parametric import bake as _bake
from nam.models.parametric import data_config_from_model as _data_config_from_model
from nam.models.parametric import export_parametric as _export_parametric
from nam.models.parametric import (
    output_scale_from_datasets as _output_scale_from_datasets,
)
from nam.train.core import _ValidationStopping
from nam.train.full import _handshake_datasets
from nam.train.full import _rms as _rms
from nam.train.lightning_module import LightningModule as _LightningModule
from nam.train.lightning_module import LossConfig as _LossConfig
from nam.train.lightning_module import _LossItem
from nam.util import filter_warnings as _filter_warnings

# NB: the global RNG seed is set once by `nam.train.full` (imported above); no need to
# reseed here.


def _iter_inner_datasets(dataset) -> tuple[_Dataset, ...]:
    if isinstance(dataset, _Dataset):
        return (dataset,)
    if isinstance(dataset, _ParametricDataset):
        return _iter_inner_datasets(dataset.dataset)
    if isinstance(dataset, _ConcatDataset):
        inner = []
        for child in dataset.datasets:
            inner.extend(_iter_inner_datasets(child))
        return tuple(inner)
    raise TypeError(
        "Expected a Dataset, ParametricDataset, or ConcatDataset; "
        f"got {type(dataset).__name__}"
    )


# Default-on. Each capture pairs one control setting with many audio windows, and the train
# ConcatDataset lays the captures out in contiguous index ranges. HyperWaveNet._run_conditioned
# groups a batch by unique control setting and runs one functional_call per group, so a batch
# that mixes captures fans out into several tiny GPU passes. Keeping every batch inside one
# capture collapses that to a single full-batch functional_call per step.
_CAPTURE_GROUPED_KEY = "capture_grouped_batches"
# Metrics are tracked per data bucket: the training split is audio and control
# settings the model fit on; the validation split is held out on both axes.
_TRAIN_BUCKET = "seen_audio_seen_params"
_VALIDATION_BUCKET = "unseen_audio_unseen_params"
# Means reduced as sample-weighted averages across the epoch. ESR is handled
# separately because it is a ratio of energies, not a mean.
_BUCKET_MEAN_METRICS = ("MSE", "MRSTFT", "Silence Anchor", "Silence Anchor Ramp")


class _MelSpectrogram(_torch.nn.Module):
    """Pure-torch mel spectrogram equivalent to ``torchaudio.transforms.MelSpectrogram``
    with its default HTK, unnormalized filterbank and centered reflection-padded STFT.

    The PANAMA mel objectives previously depended on torchaudio, whose prebuilt wheel loads
    a compiled extension that must match the installed torch ABI exactly; a mismatched pair
    fails to ``dlopen`` at runtime. This reimplements the only piece those objectives use
    (an STFT magnitude raised to ``power`` and projected onto a mel filterbank) using
    ``torch.stft`` plus a librosa-built filterbank, so training needs no torchaudio.
    """

    def __init__(
        self,
        *,
        sample_rate: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        n_mels: int,
        power: float = 1.0,
    ):
        super().__init__()
        self._n_fft = int(n_fft)
        self._win_length = int(win_length)
        self._hop_length = int(hop_length)
        self._power = float(power)
        self.register_buffer("_window", _torch.hann_window(self._win_length))
        # (n_mels, n_freqs); htk + norm=None matches torchaudio's melscale_fbanks defaults.
        filterbank = _librosa.filters.mel(
            sr=sample_rate, n_fft=self._n_fft, n_mels=n_mels, htk=True, norm=None
        )
        self.register_buffer("_mel_fb", _torch.tensor(filterbank, dtype=_torch.float32))

    def forward(self, waveform: _torch.Tensor) -> _torch.Tensor:
        original = waveform.shape
        spec = _torch.stft(
            waveform.reshape(-1, original[-1]),
            n_fft=self._n_fft,
            hop_length=self._hop_length,
            win_length=self._win_length,
            window=self._window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            return_complex=True,
        )
        spectrogram = spec.abs().pow(self._power)  # (B, n_freqs, n_frames)
        mel = _torch.matmul(self._mel_fb, spectrogram)  # (B, n_mels, n_frames)
        return mel.reshape(*original[:-1], mel.shape[-2], mel.shape[-1])


class _CaptureBatchSampler(_Sampler):
    """
    Yield batches whose sample indices all fall inside one capture's contiguous range, so a
    HyperWaveNet step sees a single control setting and runs one functional_call over the
    whole batch instead of one per unique setting.

    Trade-off vs. global shuffling: rows are shuffled *within* a capture and the batch order
    is shuffled across captures, but a batch never mixes captures. By default it uses the
    global torch RNG. An optional seed isolates shuffling by epoch from model initialization
    and makes the order reproducible after an epoch-boundary resume.

    Since every batch is capture-pure, each ``__iter__`` call also records which capture
    every yielded batch belongs to (``last_batch_captures``), so a caller holding a reference
    to this sampler can recover a batch's capture from its ``batch_idx`` -- including across
    epochs, where ``shuffle=True`` reorders both the rows and the batch list on every call.
    This is how ``_EpochMetrics`` groups batches by capture without re-deriving the mapping
    itself (see ``_ParametricLightningModule._capture_index``).
    """

    def __init__(
        self,
        capture_lengths: _Sequence[int],
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        seed: int | None = None,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive; got {batch_size}")
        self._capture_lengths = tuple(int(length) for length in capture_lengths)
        self._batch_size = int(batch_size)
        self._shuffle = bool(shuffle)
        self._drop_last = bool(drop_last)
        self.seed = seed
        self.epoch = 0
        # Populated by __iter__; index i is the capture index of the i-th batch of the most
        # recently started iteration (epoch).
        self.last_batch_captures: tuple[int, ...] = ()

    @property
    def sampler(self):
        # Lightning calls set_epoch on batch_sampler.sampler before each epoch.
        return self

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _capture_offsets(self) -> tuple[int, ...]:
        offsets = []
        offset = 0
        for length in self._capture_lengths:
            offsets.append(offset)
            offset += length
        return tuple(offsets)

    def __iter__(self):
        generator = (
            None
            if self.seed is None
            else _torch.Generator().manual_seed(self.seed + self.epoch)
        )
        batches: list[list[int]] = []
        batch_captures: list[int] = []
        for capture_idx, (offset, length) in enumerate(
            zip(self._capture_offsets(), self._capture_lengths)
        ):
            if length == 0:
                continue
            if self._shuffle:
                order = [
                    offset + i
                    for i in _torch.randperm(length, generator=generator).tolist()
                ]
            else:
                order = list(range(offset, offset + length))
            for start in range(0, length, self._batch_size):
                batch = order[start : start + self._batch_size]
                if self._drop_last and len(batch) < self._batch_size:
                    continue
                batches.append(batch)
                batch_captures.append(capture_idx)
        if self._shuffle:
            permutation = _torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[i] for i in permutation]
            batch_captures = [batch_captures[i] for i in permutation]
        # Set before yielding the first batch: everything above runs eagerly on the first
        # `next()` call, since it all precedes the `yield from` below.
        self.last_batch_captures = tuple(batch_captures)
        yield from batches

    def __len__(self) -> int:
        total = 0
        for length in self._capture_lengths:
            if self._drop_last:
                total += length // self._batch_size
            else:
                total += (length + self._batch_size - 1) // self._batch_size
        return total

    def capture_for_batch(self, batch_idx: int) -> int:
        """Which capture the ``batch_idx``-th batch of the current iteration came from."""
        return self.last_batch_captures[batch_idx]


def _capture_lengths(dataset) -> tuple[int, ...]:
    if isinstance(dataset, _ConcatDataset):
        return tuple(len(child) for child in dataset.datasets)
    return (len(dataset),)


def _make_parametric_dataloader(dataset, loader_config: dict) -> _DataLoader:
    loader_config = dict(loader_config)
    seed = loader_config.pop("sampler_seed", None)
    capture_grouped = loader_config.pop(_CAPTURE_GROUPED_KEY, True)
    if seed is not None:
        loader_config["generator"] = _torch.Generator().manual_seed(seed)
    if not capture_grouped:
        if seed is not None and loader_config.pop("shuffle", False):
            from ._samplers import EpochShuffleSampler

            loader_config["sampler"] = EpochShuffleSampler(dataset, seed)
        return _DataLoader(dataset, **loader_config)

    # batch_sampler is mutually exclusive with these DataLoader args, so the sampler owns them.
    batch_size = loader_config.pop("batch_size", 1)
    shuffle = loader_config.pop("shuffle", False)
    drop_last = loader_config.pop("drop_last", False)
    loader_config.pop("sampler", None)
    batch_sampler = _CaptureBatchSampler(
        _capture_lengths(dataset),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
    )
    return _DataLoader(dataset, batch_sampler=batch_sampler, **loader_config)


def _enable_training_fast_paths(
    net: _ParametricNet,
    dataloaders: _Sequence[_DataLoader],
    compile_config: dict,
) -> None:
    """
    Turn on the HyperWaveNet step optimizations that are only valid during `fit`.

    `torch_compile` applies to any net that supports a compiled step (HyperWaveNet,
    ConcatWaveNet); nets that do not just warn and stay eager.

    The uniform-params promise is HyperWaveNet-only -- it is the one net that has to *find*
    the batch's grouping, and capture-grouped batching makes every batch one control setting
    so it can skip that search and the host syncs it costs. The promise only holds for these
    dataloaders, so `_release_training_fast_paths` takes it back once fitting is over and
    later calls (bake, export checks) go through the general path.
    """
    if isinstance(net, (_HyperWaveNet, _HyperA2, _FiLMA2)):
        net.set_uniform_batch_params(
            all(
                isinstance(dataloader.batch_sampler, _CaptureBatchSampler)
                for dataloader in dataloaders
            )
        )
    compile_config = dict(compile_config)
    compile_enabled = bool(compile_config.pop("enabled", False))
    net.set_compiled(compile_enabled, **compile_config)
    net.set_validate_params(False)


def _release_training_fast_paths(net: _ParametricNet) -> None:
    if isinstance(net, (_HyperWaveNet, _HyperA2, _FiLMA2)):
        net.set_uniform_batch_params(False)
    net.set_compiled(False)
    net.set_validate_params(True)


def _get_parametric_net(model: _LightningModule) -> _ParametricNet:
    net = model.net
    if not isinstance(net, _ParametricNet):
        raise TypeError(
            "Parametric training expects model_config['net']['name'] to initialize "
            f"a ParametricNet, got {type(net).__name__}"
        )
    return net


class _EnergyAccumulator:
    """Pool metrics over a set of batches by summing energies, exactly as
    ``_EpochMetrics`` used to do over an entire split.

    ESR is summed as energies -- the squared error and squared target are summed
    separately and divided only at the end -- so a near-silent batch cannot divide
    by ~zero and poison the pool the way a per-batch ESR average does. MSE and
    MRSTFT/Mel are reduced as sample-weighted means over the same batches. This is
    the correct reduction *within* one capture (every window shares one control
    setting, so there is no cross-capture level mismatch to worry about); see
    ``_EpochMetrics`` for why pooling energies *across* captures is a defect.
    """

    def __init__(self) -> None:
        self._err_sq: _Optional[_torch.Tensor] = None
        self._tgt_sq: _Optional[_torch.Tensor] = None
        self._weighted: dict[str, _torch.Tensor] = {}
        self.rows = 0

    def update(
        self,
        preds: _torch.Tensor,
        targets: _torch.Tensor,
        means: dict[str, _torch.Tensor],
    ) -> None:
        preds = preds.detach()
        targets = targets.detach()
        err_sq = _torch.sum(_torch.square(preds - targets))
        tgt_sq = _torch.sum(_torch.square(targets))
        self._err_sq = err_sq if self._err_sq is None else self._err_sq + err_sq
        self._tgt_sq = tgt_sq if self._tgt_sq is None else self._tgt_sq + tgt_sq
        rows = targets.shape[0]
        self.rows += rows
        for key, value in means.items():
            # Equal-length windows make a row-count weighting exact for per-element
            # means like MSE and consistent for MRSTFT/Mel.
            contrib = value.detach() * rows
            self._weighted[key] = (
                contrib if key not in self._weighted else self._weighted[key] + contrib
            )

    def compute(self) -> dict[str, float]:
        if self.rows == 0:
            return {}
        tgt_sq = float(self._tgt_sq)
        out: dict[str, float] = {
            "ESR": float(self._err_sq) / tgt_sq if tgt_sq > 0.0 else float("inf")
        }
        for key, total in self._weighted.items():
            out[key] = float(total) / self.rows
        return out


class _EpochMetrics:
    """Accumulate per-batch metrics across an epoch and reduce them once at the end,
    using a two-level reduction across captures.

    A parametric split lays out several captures (one control setting each) back to
    back, and their output levels can differ by many dB. Pooling energies (or taking a
    sample-weighted mean) directly across ALL windows of ALL captures -- what this class
    used to do -- lets the loud captures swamp the denominator, so a quiet capture's own
    ESR barely moves the reported number even though it can be terrible. The fix keeps
    the original pooling *within* a capture (see ``_EnergyAccumulator``) -- that part was
    never wrong, a near-silent capture still can't divide by ~zero -- and then takes an
    equal-weight mean of the per-capture results, so every capture counts the same
    regardless of how loud it is.

    This requires knowing which capture each batch belongs to. Callers that can supply a
    ``capture_index`` to ``update`` get the two-level treatment. Callers that cannot (no
    ``_CaptureBatchSampler`` behind the dataloader -- see
    ``_ParametricLightningModule._capture_index``) fall back to the single-level pooling
    over the whole epoch, matching the old behavior exactly rather than silently mixing
    the two reductions.
    """

    def __init__(self) -> None:
        self._captures: dict[int, _EnergyAccumulator] = {}
        # Fallback accumulator, used only when capture identity is unavailable.
        self._ungrouped = _EnergyAccumulator()
        self._capture_grouped: _Optional[bool] = None

    def update(
        self,
        preds: _torch.Tensor,
        targets: _torch.Tensor,
        means: dict[str, _torch.Tensor],
        capture_index: _Optional[int] = None,
    ) -> None:
        grouped = capture_index is not None
        if self._capture_grouped is None:
            self._capture_grouped = grouped
        elif self._capture_grouped != grouped:
            raise RuntimeError(
                "_EpochMetrics received a capture_index on some updates but not others "
                "within the same epoch; capture identity must be available for either "
                "every batch or none of them"
            )
        if grouped:
            accumulator = self._captures.setdefault(capture_index, _EnergyAccumulator())
        else:
            accumulator = self._ungrouped
        accumulator.update(preds, targets, means)

    def compute(self, *, include_worst=False) -> dict[str, float]:
        if not self._capture_grouped:
            return self._ungrouped.compute()
        per_capture = [
            accumulator.compute()
            for accumulator in self._captures.values()
            if accumulator.rows > 0
        ]
        if not per_capture:
            return {}
        keys: dict[str, None] = {}
        for metrics in per_capture:
            keys.update(dict.fromkeys(metrics))
        out: dict[str, float] = {}
        for key in keys:
            values = [metrics[key] for metrics in per_capture if key in metrics]
            out[key] = sum(values) / len(values)
        if include_worst:
            values = [metrics["ESR"] for metrics in per_capture]
            out["ESR_worst"] = (
                max(values)
                if all(_isfinite(value) for value in values)
                else float("inf")
            )
        return out

    def worst_esr(self) -> _Optional[float]:
        """Worst complete setting; unavailable when capture identity is missing."""
        return self.compute(include_worst=True).get("ESR_worst")


def _bucket_means(loss_dict: dict) -> dict[str, _torch.Tensor]:
    return {
        key: loss_dict[key].value
        for key in _BUCKET_MEAN_METRICS
        if key in loss_dict and loss_dict[key].value is not None
    }


def _silence_anchor_norm(y: _torch.Tensor) -> _torch.Tensor:
    """Score an anchor's output against zero with mean absolute error.

    A squared term goes quieter the closer the model gets, which is the opposite of what
    an anchor needs: the offset being driven out is small in absolute terms (a trained
    SD1 capture sits around 2.6e-3), and there a squared term's gradient is orders of
    magnitude weaker than L1's constant pull. Raising the weight is no substitute, since
    it also scales the term early in training where the offset is still large and the
    anchor would then distort the fit it is supposed to leave alone.
    """
    return y.abs().mean()


@_dataclass
class _SilenceAnchorConfig:
    """
    Settings for the silence-in / silence-out anchor term.

    ``ny`` is the number of scored output samples per anchor row. The net runs on a
    longer window than that: ``receptive_field - 1`` samples of history, plus any
    ``training_warmup`` the net detaches before it starts scoring (``ConcatLSTM``'s
    burn-in, 8192 in the shipping config). Only the last ``ny`` samples are scored.

    For the shipping ConcatWaveNet the receptive field is 6347, so history dominates the
    cost at any sane ``ny`` -- widening the window is nearly free while widening the
    batch is not. That trade reverses on a net that requires uniform batch params
    (HyperWaveNet), where each row is a separate forward with its own generated weights,
    so ``batch_size`` multiplies the whole cost.

    ``silence_anchor_ramp`` covers everything this term does and more on a net that
    accepts a param trajectory, so this one is what remains for the nets that cannot take
    one (HyperWaveNet).
    """

    weight: float
    batch_size: int = 8
    ny: int = 512
    rail_probability: float = 0.25

    def __post_init__(self):
        # Validated here rather than in `from_config` so a config built in code gets the
        # same guarantees as one read from JSON.
        if self.weight < 0.0:
            raise ValueError(f"Silence anchor weight must be >= 0; got {self.weight}")
        if self.batch_size < 1:
            raise ValueError(
                f"Silence anchor batch_size must be >= 1; got {self.batch_size}"
            )
        if self.ny < 1:
            raise ValueError(f"Silence anchor ny must be >= 1; got {self.ny}")
        if not 0.0 <= self.rail_probability <= 1.0:
            raise ValueError(
                "Silence anchor rail_probability must be within [0, 1]; got "
                f"{self.rail_probability}"
            )

    def sample_params(
        self, net: _ParametricNet, window: _AnchorWindow
    ) -> _torch.Tensor:
        """The control settings to run one anchor batch at, as ``(batch_size, P)``."""
        return _sample_raw_params(
            net.param_specs,
            self.batch_size,
            rail_probability=self.rail_probability,
            device=next(net.parameters()).device,
        )

    def as_trajectory(
        self, net: _ParametricNet, window: _AnchorWindow
    ) -> _torch.Tensor:
        """This anchor's batch as ``(batch_size, window length, P)``.

        The shape anchors have in common, which is what lets two of them share one
        forward. A held setting is a trajectory whose value never changes.
        """
        return _as_held_trajectory(self.sample_params(net, window), window.length)

    def check_net(self, net: _ParametricNet) -> None:
        """Raise if this anchor cannot be run against ``net``, called at construction."""

    @classmethod
    def from_config(cls, config: _Optional[dict]) -> "_Optional[_SilenceAnchorConfig]":
        if config is None:
            return None
        if not isinstance(config, dict):
            raise ValueError(
                f"Silence anchor config must be a mapping; got {type(config).__name__}"
            )
        # Both the accepted keys and their coercion come off the dataclass, so adding or
        # dropping a field is a one-line edit with nothing else to keep in step. This
        # holds only while every field is annotated with a plain callable type: an
        # `Optional[...]` annotation, or deferred annotations (`from __future__ import
        # annotations`), leave `field.type` a non-callable and break every parse.
        coerce = {field.name: field.type for field in _fields(cls)}
        unknown = sorted(set(config) - set(coerce))
        if unknown:
            raise ValueError(
                "Silence anchor config has unknown field(s): " + ", ".join(unknown)
            )
        if "weight" not in config:
            raise ValueError("Silence anchor config must define weight")
        return cls(**{name: coerce[name](value) for name, value in config.items()})


@_dataclass
class _SilenceAnchorRampConfig(_SilenceAnchorConfig):
    """
    Settings for the moving-control silence anchor.

    Gesture speed is drawn as window travel rather than in seconds; see
    :func:`sample_param_trajectories` for why the scored tail rather than the wall clock
    is the right yardstick. Travel above 1 is a gesture that resolves inside the tail, so
    its settling tail is scored.

    The default range brackets the runtime's own 200 ms smoothing ramp, which at the
    shipping ``ny`` of 512 is a travel of about 0.05 -- the range's log-midpoint. It
    reaches an order of magnitude either side of that: a slow two-second sweep, and a
    move faster than the smoothing can produce, which is what an automation jump or a
    preset recall looks like.

    ``hold_probability`` of the rows hold still, which is what the static anchor does. A
    net that accepts a trajectory therefore needs only this term; ``silence_anchor`` is
    for the nets that cannot take one.
    """

    min_window_travel: float = 0.005
    max_window_travel: float = 0.5
    hold_probability: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 < self.min_window_travel <= self.max_window_travel:
            raise ValueError(
                "Silence anchor window travel must satisfy "
                "0 < min_window_travel <= max_window_travel; got "
                f"{self.min_window_travel} and {self.max_window_travel}"
            )
        if not 0.0 <= self.hold_probability <= 1.0:
            raise ValueError(
                "Silence anchor hold_probability must be within [0, 1]; got "
                f"{self.hold_probability}"
            )

    def sample_params(
        self, net: _ParametricNet, window: _AnchorWindow
    ) -> _torch.Tensor:
        """One control gesture per row, as ``(batch_size, window length, P)``."""
        return _sample_param_trajectories(
            net.param_specs,
            self.batch_size,
            window,
            min_window_travel=self.min_window_travel,
            max_window_travel=self.max_window_travel,
            rail_probability=self.rail_probability,
            hold_probability=self.hold_probability,
            device=next(net.parameters()).device,
        )

    def as_trajectory(
        self, net: _ParametricNet, window: _AnchorWindow
    ) -> _torch.Tensor:
        return self.sample_params(net, window)

    def check_net(self, net: _ParametricNet) -> None:
        if not (isinstance(net, _ParametricNet) and net.supports_param_trajectory):
            raise ValueError(
                "loss.silence_anchor_ramp requires a net that accepts a param "
                f"trajectory; {type(net).__name__} does not"
            )


@_dataclass(frozen=True)
class _MuteAnchorConfig:
    """Training-only audio-in / knob-muted / silence-out constraint."""

    targets: tuple[_Tuple[str, str], ...]
    corner_targets: tuple[dict[str, _Any], ...] = ()
    point_targets: tuple[dict[str, _Any], ...] = ()
    rule_targets: tuple[dict[str, _Any], ...] = ()
    weight: float = 0.25
    mode: str = "anchor"
    batch_size: int = _MUTE_ANCHOR_DEFAULTS["batch_size"]
    ny: int = _MUTE_ANCHOR_DEFAULTS["ny"]
    interval: int = _MUTE_ANCHOR_DEFAULTS["interval"]

    def __post_init__(self):
        if not (self.targets or self.corner_targets or self.point_targets or self.rule_targets) or any(
            not isinstance(name, str) or not name or edge not in ("min", "max")
            for name, edge in self.targets
        ):
            raise ValueError("Mute Anchor requires named min/max control targets")
        if self.mode not in ("anchor", "virtual", "weight"):
            raise ValueError(f"Unknown mute training method: {self.mode!r}")
        if not _isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Mute Anchor weight must be positive and finite")
        if any(not isinstance(row, dict) or not row for row in self.corner_targets + self.point_targets):
            raise ValueError("Mute Anchor fixed targets must be non-empty parameter mappings")
        from ..capture.plan_rules import PlanRule
        for rule in self.rule_targets:
            if PlanRule.model_validate(rule).kind != "mute":
                raise ValueError("Mute Anchor rule targets must be Mute rules")
        _mute_anchor_settings(self.settings())

    def settings(self):
        return {key: getattr(self, key) for key in _MUTE_ANCHOR_DEFAULTS}

    @classmethod
    def from_config(cls, raw):
        if raw is None:
            return None
        return cls(
            targets=tuple((item["name"], item["edge"]) for item in raw.get("targets", ())),
            corner_targets=tuple(dict(item) for item in raw.get("corner_targets", ())),
            point_targets=tuple(dict(item) for item in raw.get("point_targets", ())),
            rule_targets=tuple(dict(item) for item in raw.get("rule_targets", ())),
            weight=float(raw.get("weight", 0.25)),
            mode=raw.get("mode", "anchor"),
            **_mute_anchor_settings(raw),
        )


@_dataclass
class _ParametricLossConfig(_LossConfig):
    training_recipe: str = "legacy"
    mel_weight: _Optional[float] = None
    silence_anchor: _Optional[_SilenceAnchorConfig] = None
    silence_anchor_ramp: _Optional[_SilenceAnchorRampConfig] = None
    mute_anchor: _Optional[_MuteAnchorConfig] = None
    synthetic_mute: bool = False

    @classmethod
    def parse_config(cls, config):
        parsed = super().parse_config(config)
        parsed["training_recipe"] = config.get("training_recipe", "legacy")
        parsed["synthetic_mute"] = config.get("synthetic_mute", False)
        if type(parsed["synthetic_mute"]) is not bool:
            raise ValueError("synthetic_mute must be boolean")
        if parsed["training_recipe"] not in ("legacy", "a2"):
            raise ValueError("training_recipe must be legacy or a2")
        parsed["mel_weight"] = config.get("mel_weight")
        parsed["silence_anchor"] = _SilenceAnchorConfig.from_config(
            config.get("silence_anchor")
        )
        parsed["silence_anchor_ramp"] = _SilenceAnchorRampConfig.from_config(
            config.get("silence_anchor_ramp")
        )
        parsed["mute_anchor"] = _MuteAnchorConfig.from_config(config.get("mute_anchor"))
        return parsed


class _ParametricLightningModule(_LightningModule):
    DEFAULT_OPTIMIZER_CLASS = "AdamW"

    def __init__(
        self,
        net,
        optimizer_config=None,
        scheduler_config=None,
        loss_config=None,
        hypernet_lr_scale=1.0,
        check_nonfinite_gradients=True,
        output_gain=None,
    ):
        super().__init__(
            net,
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
            check_nonfinite_gradients=check_nonfinite_gradients,
            loss_config=(
                _ParametricLossConfig() if loss_config is None else loss_config
            ),
        )
        if not _isfinite(hypernet_lr_scale) or hypernet_lr_scale <= 0:
            raise ValueError("hypernet_lr_scale must be finite and positive")
        if hypernet_lr_scale != 1.0 and not isinstance(net, (_HyperA2, _FiLMA2)):
            raise ValueError("hypernet_lr_scale requires a slimmable A2 model")
        if output_gain is not None:
            from ..capture.output_gain import OutputGainExportHook

            net.export_model_dict_post_hooks.append(OutputGainExportHook(output_gain))
        self._hypernet_lr_scale = float(hypernet_lr_scale)
        mute = self._loss_config.mute_anchor
        if mute is not None:
            specs = {spec.name: spec for spec in net.param_specs}
            for name, edge in mute.targets:
                if name not in specs or specs[name].type != "continuous":
                    raise ValueError(f"Mute Anchor requires a continuous control: {name!r}")
            from ..capture.plan_rules import PlanRule, validate_plan_rules
            for raw_rule in mute.rule_targets:
                validate_plan_rules(tuple(specs.values()), (PlanRule.model_validate(raw_rule),))
            for row in mute.corner_targets + mute.point_targets:
                if set(row) != set(specs):
                    raise ValueError("Mute Anchor corner requires every model parameter")
                for name, value in row.items():
                    spec = specs[name]
                    if spec.type == "switch":
                        if value not in spec.enum_names:
                            raise ValueError(f"Mute Anchor corner has invalid switch state: {name}")
                    elif not _isfinite(value) or not spec.min <= float(value) <= spec.max:
                        raise ValueError(f"Mute Anchor corner has invalid knob value: {name}")
            for row in mute.corner_targets:
                if not any(
                    row[name] == (specs[name].min if edge == "min" else specs[name].max)
                    for name, edge in mute.targets
                ):
                    raise ValueError("Mute Anchor corner is not muted by any configured endpoint")
        if mute is not None and mute.mode == "weight":
            branches = (
                [net.branch(size) for size in net.sizes]
                if isinstance(net, _HyperA2) else [net]
            )
            if not all(isinstance(branch, _HyperWaveNet) for branch in branches):
                raise ValueError("Hypernetwork weight mute requires HyperWaveNet/HyperA2")
            for branch in branches:
                names = [name for name in branch._template_parameters
                         if name.startswith("_layer_arrays.0._head_rechannel.")]
                if (branch._template._head is not None
                        or len(branch._template._layer_arrays) != 1
                        or not names
                        or not all(name in branch._hypernet.target_names for name in names)):
                    raise ValueError(
                        "Weight mute requires a fully conditioned final output stage"
                    )
        self._mel_mrstft = None
        # Fail here rather than on the first training step: a net that conditions on the
        # control vector as a whole has no meaning to give a control that moves within
        # one forward, so the setting cannot be honoured at all.
        for _, anchor in self._silence_anchors():
            anchor.check_net(net)
        # Set via `set_capture_batch_samplers` once the dataloaders exist (see `main`).
        # `None` means "capture identity unavailable" -- `_EpochMetrics` then falls back
        # to single-level pooling over the whole split instead of a wrong two-level split.
        self._train_capture_sampler: _Optional[_CaptureBatchSampler] = None
        self._val_capture_sampler: _Optional[_CaptureBatchSampler] = None
        self._capture_mse_scales: tuple[float, ...] = ()
        self._segment_esr_min_power: _Optional[float] = None
        self._rms_level_settings: _Optional[tuple[float, float]] = None
        self._dual_settings = None
        self._waveform_loss_scale = 1.0
        self._dual_energies = ()
        self._capture_mrstft_scales: tuple[float, ...] = ()
        self._synthetic_train_indices: frozenset[int] = frozenset()
        self._synthetic_val_indices: frozenset[int] = frozenset()
        self._synthetic_reference_rms = True
        self._synthetic_loss_weight = 1.
        self._synthetic_loss_normalized = False
        self._synthetic_loss_energy = None
        self._train_mute_powers: dict[str, list[float]] = {}
        self._val_mute_powers: dict[str, list[float]] = {}

    @classmethod
    def parse_config(cls, config):
        parsed = super().parse_config(config)
        parsed["loss_config"] = _ParametricLossConfig.init_from_config(
            config.get("loss", {})
        )
        parsed["hypernet_lr_scale"] = config.get("hypernet_lr_scale", 1.0)
        parsed["output_gain"] = config.get("output_gain")
        parsed["check_nonfinite_gradients"] = config.get(
            "check_nonfinite_gradients", True
        )
        return parsed

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["hypernet_lr_scale"] = self._hypernet_lr_scale
        if isinstance(self.net, _FiLMA2):
            checkpoint["output_scale"] = getattr(self, "_output_scale", None)
        mute = self._loss_config.mute_anchor
        checkpoint["mute_anchor_settings"] = mute.settings() if mute is not None else None
        checkpoint["mute_training_mode"] = (
            "synthetic" if self._loss_config.synthetic_mute else
            mute.mode if mute is not None else "anchor"
        )
        checkpoint["mute_anchor_corner_targets"] = (
            mute.corner_targets if mute is not None else None
        )
        checkpoint["mute_anchor_point_targets"] = (
            mute.point_targets if mute is not None else None
        )

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("hypernet_lr_scale", 1.0) != self._hypernet_lr_scale:
            raise ValueError(
                "Checkpoint uses a different hypernetwork learning rate scale. "
                "Start a new training run to use the stabilized HyperA2 recipe."
            )
        mute = self._loss_config.mute_anchor
        mode = (
            "synthetic" if self._loss_config.synthetic_mute else
            mute.mode if mute is not None else "anchor"
        )
        if checkpoint.get("mute_training_mode", "anchor") != mode:
            raise ValueError("Checkpoint uses a different mute training method.")
        settings = mute.settings() if mute is not None else None
        # Earlier checkpoints supported batch_size and ny, but did not record
        # either value. They always applied the anchor on every training step.
        legacy = {**settings, "interval": 1} if settings is not None else None
        if checkpoint.get("mute_anchor_settings", legacy) != settings:
            raise ValueError("Checkpoint uses different Mute Anchor settings.")
        old_corners = checkpoint.get("mute_anchor_corner_targets", ())
        current_corners = mute.corner_targets if mute is not None else ()
        if old_corners not in (current_corners, None if not current_corners else ()): 
            raise ValueError("Checkpoint uses different Mute Anchor corner constraints.")
        old_points = checkpoint.get("mute_anchor_point_targets", ())
        current_points = mute.point_targets if mute is not None else ()
        if old_points not in (current_points, None if not current_points else ()):
            raise ValueError("Checkpoint uses different Mute Anchor point constraints.")
        super().on_load_checkpoint(checkpoint)

    def set_capture_batch_samplers(
        self,
        train_sampler: _Optional[_Sampler] = None,
        val_sampler: _Optional[_Sampler] = None,
    ) -> None:
        """Give the module a reference to the (possibly capture-grouped) batch
        samplers backing its dataloaders, so `_EpochMetrics` can pool ESR/MSE/MRSTFT
        per capture rather than over the whole split. Only a `_CaptureBatchSampler`
        (`capture_grouped_batches` not disabled) actually enables the two-level
        reduction; anything else is treated the same as passing `None`.
        """
        self._train_capture_sampler = train_sampler
        self._val_capture_sampler = val_sampler

    def set_synthetic_mute_indices(
        self, train_indices=(), validation_indices=(), *, reference_rms=False
    ):
        if not isinstance(reference_rms, bool):
            raise ValueError("synthetic_mute_reference_rms must be boolean")
        self._synthetic_train_indices = frozenset(train_indices)
        self._synthetic_val_indices = frozenset(validation_indices)
        self._synthetic_reference_rms = reference_rms

    def set_capture_mse_normalization(
        self, dataset, snr_weighted: bool = False, snr_noise_powers=None,
        rms_exponent: float = 2.0, rms_enabled: bool = True,
    ) -> None:
        """RMS-normalize MSE and independently attenuate low-SNR spectral losses."""
        from ..capture.session import pre_blip_noise_power

        if not isinstance(rms_enabled, bool):
            raise ValueError("rms_enabled must be a boolean")
        if not isinstance(snr_weighted, bool):
            raise ValueError("snr_weighted must be a boolean")
        if (isinstance(rms_exponent, bool) or not isinstance(rms_exponent, (float, int))
                or not _isfinite(rms_exponent) or not 0.01 <= rms_exponent <= 2.0):
            raise ValueError("RMS loss normalization exponent must be between 0.01 and 2")
        target_power = 10.0 ** (-18.0 / 10.0)
        floor_power = 10.0 ** (-58.0 / 10.0)
        scales = []
        spectral_scales = []
        for capture_index, capture in enumerate(_iter_inner_datasets(dataset)):
            y = capture.y
            is_synthetic = capture_index in self._synthetic_train_indices
            total_power = _torch.mean(y.double().square()).item()
            if is_synthetic and self._synthetic_reference_rms:
                # The WAV stays exactly zero; only the RMS normalization reference
                # uses -18 dBFS (the unity-weight reference).
                total_power = target_power
            if not _isfinite(total_power):
                raise ValueError("Cannot normalize capture with non-finite power")

            noise_power = 0.0
            if snr_weighted and not is_synthetic:
                if capture._y_path is None or capture.sample_rate is None:
                    raise ValueError(
                        "SNR weighting requires the capture WAV path and sample rate"
                    )
                path = _Path(capture._y_path)
                if snr_noise_powers is None:
                    try:
                        raw_noise = pre_blip_noise_power(path, capture.sample_rate)
                    except ValueError as exc:
                        # Legacy/imported WAVs can have no raw recording; keep
                        # their loss unchanged rather than blocking a default-on
                        # SNR training job. Corrupt existing manifests still fail.
                        from warnings import warn
                        if any((parent / "captures_raw" / "manifest.json").exists()
                               for parent in path.parents):
                            raise
                        warn(f"SNR unavailable for {path.name}: {exc}. Using unity SNR weights.")
                        raw_noise = None
                else:
                    if path.as_posix() not in snr_noise_powers:
                        raise ValueError(f"Missing frozen noise record for {path}")
                    raw_noise = snr_noise_powers[path.as_posix()]
                    # None explicitly denotes a legacy WAV with no raw
                    # preamble. It must not be mistaken for measured zero noise.
                    if raw_noise is not None and (
                        type(raw_noise) not in (int, float)
                        or not _isfinite(raw_noise)
                        or raw_noise < 0
                    ):
                        raise ValueError(f"Invalid frozen noise power for {path}")
                if raw_noise is not None:
                    noise_power = raw_noise * capture.output_gain**2
                    if not _isfinite(noise_power):
                        raise ValueError(f"Invalid scaled noise power for {capture._y_path}")
            # Keep RMS normalization based on total measured capture power.
            # Noise-subtracted RMS can become unstable when signal approaches
            # zero; reliability instead limits the training contribution.
            scale = (
                (target_power / max(total_power, floor_power)) ** (rms_exponent / 2.0)
                if rms_enabled else 1.0
            )
            reliability = (
                max(0.0, 1.0 - noise_power / total_power)
                if total_power > 0.0 else (0.0 if noise_power > 0.0 else 1.0)
            ) if snr_weighted else 1.0
            # Compared with old reliability**2, a linear factor protects
            # low-level captures from being effectively discarded.
            # A 10% MSE floor still lets quiet, imperfect recordings teach
            # gain/volume, while limiting highly unreliable data.
            scales.append(scale * max(0.1, reliability))
            # STFT convergence/log-magnitude are already relative in level;
            # they need only a gentle reliability factor, never RMS scaling.
            spectral_scales.append(max(0.2, reliability**0.5))
        self._capture_mse_scales = tuple(scales)
        self._capture_mrstft_scales = tuple(spectral_scales)

    def set_waveform_loss(self, learning_config):
        mode, min_rms_dbfs = _waveform_loss_settings(learning_config)
        self._synthetic_loss_weight = (_synthetic_mute_loss_weight(learning_config)
                                       if "synthetic_mute_loss_normalized" in learning_config else 1.)
        # Old Torch jobs always used MSE; only explicit new jobs opt into
        # normalized mute loss. Native frozen jobs retain their own policy.
        self._synthetic_loss_normalized = ("synthetic_mute_loss_normalized" in learning_config
                                           and _synthetic_mute_loss_normalized(learning_config))
        self._dual_settings = _dual_file_esr_settings(learning_config) if mode in _DUAL_FILE_ESR_MODES else None
        self._waveform_loss_scale = (
            _waveform_loss_scale(learning_config) if self._dual_settings is not None else 1.0
        )
        self._rms_level_settings = None
        if mode == _RMS_LEVEL_LOSS_MODE:
            weight, threshold = _rms_level_loss_settings(learning_config)
            if weight > 0.0:
                self._rms_level_settings = weight, 10.0 ** (threshold / 10.0)
        self._segment_esr_min_power = (
            10.0 ** (min_rms_dbfs / 10.0) if mode == "segment_esr" else None
        )

    @staticmethod
    def _capture_index(sampler: _Optional[_Sampler], batch_idx: int) -> _Optional[int]:
        if isinstance(sampler, _CaptureBatchSampler):
            return sampler.capture_for_batch(batch_idx)
        return None

    def _get_loss_dict(self, preds, targets):
        loss_dict = super()._get_loss_dict(preds, targets)
        if self._loss_config.mel_weight is not None:
            loss_dict["Mel"] = _LossItem(
                self._loss_config.mel_weight,
                self._mel_mrstft_loss(preds, targets),
            )
        # Training-only: the anchors are regularizers on the model, not measurements of
        # held-out data, and computing them under validation would cost a forward per
        # batch for a number that says nothing about the split.
        if self.training:
            loss_dict.update(self._silence_anchor_items())
        return loss_dict

    def _silence_anchor_items(self) -> dict[str, _LossItem]:
        """The enabled anchors, in as few forwards as the net allows.

        Anchors differ only in the control tensor they feed the same silent window, so
        when their windows agree they are one forward over a stacked batch rather than
        one each. Worth doing because these models are launch-bound rather than
        compute-bound: two forwards of B rows cost close to twice one forward of 2B
        however small the rows are, so halving the launches is worth more than the
        arithmetic the stack adds.
        """
        anchors = [
            (name, anchor)
            for name, anchor in self._silence_anchors()
            # A zero weight contributes nothing to the total, so its forward is skipped
            # rather than run and multiplied away.
            if anchor.weight > 0.0
        ]
        if not anchors:
            return {}
        net = _get_parametric_net(self)
        if (
            len(anchors) > 1
            # Equal ny keeps the shared window identical to what each anchor would have
            # run alone, so stacking cannot change either term's value.
            and len({anchor.ny for _, anchor in anchors}) == 1
            and net.supports_param_trajectory
            # This net evaluates a batch row by row, so a stacked batch would buy
            # nothing.
            and not net.requires_uniform_batch_params
        ):
            return self._merged_silence_anchor_items(net, anchors)
        return {
            name: _LossItem(anchor.weight, self._silence_anchor_loss(anchor))
            for name, anchor in anchors
        }

    def _merged_silence_anchor_items(
        self,
        net: _ParametricNet,
        anchors: _Sequence[_Tuple[str, _SilenceAnchorConfig]],
    ) -> dict[str, _LossItem]:
        """Every anchor in one forward, each still scored over its own rows."""
        window = _anchor_window(net, anchors[0][1].ny)
        y = _anchor_output(
            net,
            _torch.cat(
                [anchor.as_trajectory(net, window) for _, anchor in anchors], dim=0
            ),
            window.ny,
        )
        items = {}
        start = 0
        for name, anchor in anchors:
            rows = y[start : start + anchor.batch_size]
            items[name] = _LossItem(anchor.weight, _silence_anchor_norm(rows))
            start += anchor.batch_size
        return items

    def _silence_anchors(self) -> _Sequence[_Tuple[str, _SilenceAnchorConfig]]:
        """The configured anchors, each with the name it reports under."""
        return [
            (name, anchor)
            for name, anchor in (
                ("Silence Anchor", self._loss_config.silence_anchor),
                ("Silence Anchor Ramp", self._loss_config.silence_anchor_ramp),
            )
            if anchor is not None
        ]

    def _silence_anchor_loss(self, config: _SilenceAnchorConfig) -> _torch.Tensor:
        """Silence in, the controls wherever the anchor puts them, silence out."""
        net = _get_parametric_net(self)
        window = _anchor_window(net, config.ny)
        return _silence_anchor_norm(
            _anchor_output(net, config.sample_params(net, window), window.ny)
        )

    def _mel_mrstft_loss(
        self, preds: _torch.Tensor, targets: _torch.Tensor
    ) -> _torch.Tensor:
        """PANAMA's seven-resolution log-mel L1 loss."""
        if self._mel_mrstft is None:
            sample_rate = self.net.sample_rate
            if sample_rate is None:
                raise RuntimeError("mel_weight requires the model sample rate")
            self._mel_mrstft = [
                _MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=window_length,
                    hop_length=window_length // 4,
                    win_length=window_length,
                    n_mels=n_mels,
                    power=1.0,
                ).to(preds.device)
                for window_length, n_mels in zip(
                    (32, 64, 128, 256, 512, 1024, 2048),
                    (5, 10, 20, 40, 80, 160, 320),
                )
            ]
        return sum(
            _torch.nn.functional.l1_loss(
                _torch.log10(transform(preds) + 1e-5),
                _torch.log10(transform(targets) + 1e-5),
            )
            for transform in self._mel_mrstft
        )

    def configure_optimizers(self):
        # Explicit selection is persisted in optimizer_config/checkpoints. Keep
        # AdamW as the legacy fallback for pre-selection parametric configurations;
        # ParaNAM explicitly selects Adam for new training jobs.
        parameters = None
        independent_rates = (
            self._scheduler_config is not None
            and self._scheduler_config["class"] == "IndependentGroupLR"
        )
        if self._hypernet_lr_scale != 1.0 or independent_rates:
            # A readout coefficient affects many conditioned audio weights. The
            # static A2 LR is not an equivalent step in this parameter space.
            hyper = (
                list(self.net._conditioner.parameters())
                if isinstance(self.net, _FiLMA2)
                else [
                    p
                    for branch in self.net._branches.values()
                    for p in branch._hypernet.parameters()
                ]
            )
            hyper_ids = {id(p) for p in hyper}
            base = [p for p in self.parameters() if id(p) not in hyper_ids]
            lr = self._optimizer_config.get("lr", 0.001)
            parameters = [
                {"params": base},
                {"params": hyper, "lr": lr * self._hypernet_lr_scale},
            ]
        optimizer = self._make_optimizer("AdamW", parameters=parameters)
        if self._scheduler_config is None:
            return optimizer
        if independent_rates:
            from ._lr_scheduler import GroupUpdateCadenceLR

            schedulers = []
            for index, name in enumerate(("audio", "hypernetwork")):
                schedule = self._scheduler_config["kwargs"][name]
                scheduler = GroupUpdateCadenceLR(
                    optimizer, index, schedule["step_size"], schedule["gamma"]
                )
                schedulers.append(
                    dict(
                        scheduler=scheduler,
                        interval=schedule["interval"],
                        frequency=1,
                        name=name + "_lr",
                    )
                )
            return [optimizer], schedulers
        if self._scheduler_config["class"] == "UpdateCadenceLR":
            from ._lr_scheduler import UpdateCadenceLR as scheduler_class
        else:
            scheduler_class = getattr(
                _torch.optim.lr_scheduler, self._scheduler_config["class"]
            )
        base_scheduler = scheduler_class(optimizer, **self._scheduler_config["kwargs"])
        warmup_epochs = self._scheduler_config.get("warmup_epochs") or 0
        if warmup_epochs > 0:
            warmup = _torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0 / warmup_epochs,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            scheduler = _torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, base_scheduler],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = base_scheduler
        lr_scheduler_config = {"scheduler": scheduler}
        for key in ("interval", "frequency", "monitor"):
            if key in self._scheduler_config:
                lr_scheduler_config[key] = self._scheduler_config[key]
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    def on_train_epoch_start(self):
        self._train_metrics = _EpochMetrics()
        self._train_size_metrics = {}
        self._train_mute_powers = {}

    def _collect_mute_power(self, store, size, preds):
        key = "full" if size is None else str(size)
        power, count = store.setdefault(key, [0.0, 0.0])
        store[key] = [power + float(preds.detach().square().sum()), count + preds.numel()]

    def _report_mute_power(self, store, bucket):
        for size, (power, count) in store.items():
            if count:
                dbfs = 10.0 * _log10(max(power / count, 1e-20))
                self._log_bucket({"Mute RMS dBFS": dbfs}, f"{bucket}/{size}")

    def _size_steps(self, batch, *, synthetic_mute=False):
        if isinstance(self.net, (_HyperA2, _FiLMA2)):
            predictions = self.net.forward_sizes(*batch[:-1], pad_start=False)
            for index, size in enumerate(self.net.sizes):
                with self.net.using_size(size):
                    preds, targets = predictions[:, index, :], batch[-1]
                    result = preds, targets, (
                        {"MSE": _LossItem(1.0, preds.square().mean())}
                        if synthetic_mute else self._get_loss_dict(preds, targets)
                    )
                yield size, result
        elif synthetic_mute:
            preds = self.net(*batch[:-1], pad_start=False)
            yield None, (preds, batch[-1], {"MSE": _LossItem(1.0, preds.square().mean())})
        else:
            yield None, self._shared_step(batch)

    def _mute_anchor_setting(self, net, config, target_index, device):
        """Sample muted endpoints, exact points or AND-rule regions."""
        fixed_targets = config.corner_targets + config.point_targets
        fixed_count = len(fixed_targets)
        special_count = fixed_count + len(config.rule_targets)
        # Sweep every fixed mute point and every conditional mute region before
        # alternating with general single-knob endpoint anchors.
        use_special = bool(special_count) and (
            not config.targets or target_index < special_count
            or (target_index - special_count) % 4 == 0
        )
        setting = _sample_raw_params(net.param_specs, 1, device=device)
        if use_special:
            special_index = (
                target_index % special_count
                if not config.targets or target_index < special_count
                else (target_index - special_count) // 4 % special_count
            )
            if special_index < fixed_count:
                row = fixed_targets[special_index]
                for index, spec in enumerate(net.param_specs):
                    value = row[spec.name]
                    if spec.type == "switch":
                        value = spec.enum_names.index(value)
                    setting[0, index] = float(value)
            else:
                from ..capture.plan_rules import PlanRule
                rule = PlanRule.model_validate(
                    config.rule_targets[special_index - fixed_count]
                )
                for index, spec in enumerate(net.param_specs):
                    if spec.name not in rule.controls:
                        continue  # Unconstrained controls stay randomized.
                    op, threshold = rule.condition_for(spec.name)
                    if spec.type == "switch":
                        setting[0, index] = spec.enum_names.index(threshold)
                    elif op == "=":
                        setting[0, index] = float(threshold)
                    else:
                        # Draw from the exact interval covered by the Mute
                        # condition. Use nextafter in the tensor dtype to keep
                        # strict comparisons strict even on float32 tensors.
                        boundary = _torch.tensor(
                            float(threshold), dtype=setting.dtype, device=device
                        )
                        direction = _torch.full_like(
                            boundary, float("-inf") if op == "<" else float("inf")
                        )
                        bound = _torch.nextafter(boundary, direction)
                        low = _torch.tensor(float(spec.min), dtype=setting.dtype, device=device)
                        high = _torch.tensor(float(spec.max), dtype=setting.dtype, device=device)
                        if op == "<":
                            high = _torch.minimum(high, bound)
                        else:
                            low = _torch.maximum(low, bound)
                        if bool((low > high).item()):
                            raise ValueError(
                                f"Mute rule has no valid neural values for {spec.name}"
                            )
                        setting[0, index] = low + (high - low) * _torch.rand_like(low)
        else:
            name, edge = config.targets[target_index % len(config.targets)]
            index = next(i for i, spec in enumerate(net.param_specs) if spec.name == name)
            spec = net.param_specs[index]
            setting[0, index] = spec.min if edge == "min" else spec.max
        return setting

    def _mute_anchor_losses(self, batch, config, target_index):
        """Apply one muted endpoint to real input audio, alternating targets.

        The same randomized non-muted controls are used throughout the mini-batch
        to preserve HyperA2's packed uniform-parameter execution.
        """
        net = _get_parametric_net(self)
        x = batch[0]
        ny = min(config.ny, x.shape[-1] - net.receptive_field + 1)
        if ny < 1:
            raise ValueError("Mute Anchor input is shorter than the receptive field")
        count = min(config.batch_size, x.shape[0])
        loudness = x[:, -ny:].abs().mean(dim=1)
        indices = _torch.topk(loudness, k=count).indices
        audio = x.index_select(0, indices)[:, -(net.receptive_field - 1 + ny):].contiguous()
        setting = self._mute_anchor_setting(net, config, target_index, x.device)
        setting = setting.expand(count, -1)
        if isinstance(net, (_HyperA2, _FiLMA2)):
            outputs = net.forward_sizes(audio, setting, pad_start=False)
            return outputs.abs().mean(dim=(0, 2))
        return net(audio, setting, pad_start=False).abs().mean().unsqueeze(0)

    def _virtual_mute_step(self, batch, config, target_index):
        """Replace an ordinary audio batch with a zero-target batch, not an extra pass.

        Five percent of capture-homogeneous batches are substituted. No synthetic WAV
        is needed: the same real guitar input is used and the mute output target is
        exactly zero. This loss intentionally bypasses RMS, SNR and MRSTFT.
        """
        net = _get_parametric_net(self)
        x = batch[0]
        setting = self._mute_anchor_setting(net, config, target_index, x.device)
        settings = setting.expand(x.shape[0], -1)
        if isinstance(net, (_HyperA2, _FiLMA2)):
            outputs = net.forward_sizes(x, settings, pad_start=False)
            errors = outputs.square().mean(dim=(0, 2))
            reduced = (errors.sum() if self._loss_config.training_recipe == "a2"
                       else errors.mean())
        else:
            reduced = net(x, settings, pad_start=False).square().mean()
        # With 5% synthetic batches, a plain 0.25*MSE term is far too weak.
        # This finite, fixed factor has no dependency on the capture's zero RMS.
        return (config.weight * 64.0) * reduced

    def _mute_weight_losses(self, config, target_index):
        """Constrain conditioned final-stage weights, without an audio forward."""
        net = _get_parametric_net(self)
        device = next(net.parameters()).device
        setting = self._mute_anchor_setting(net, config, target_index, device)[0]
        branches = (
            [net.branch(size) for size in net.sizes]
            if isinstance(net, _HyperA2) else [net]
        )
        values = []
        for branch in branches:
            encoded = branch._encode_params(setting)
            weights = branch._conditioned_weight_dict(encoded)
            final = [weight.square().mean()
                     for name, weight in weights.items()
                     if name.startswith("_layer_arrays.0._head_rechannel.")]
            if not final:
                raise RuntimeError("No conditioned output-stage weights for mute")
            values.append(_torch.stack(final).sum())
        return _torch.stack(values)

    def training_step(self, batch, batch_idx):
        mute = self._loss_config.mute_anchor
        # Count *optimizer steps*, not per-epoch batch positions. With fewer
        # than 20 batches per epoch, batch_idx == 0 would otherwise make every
        # first batch virtual and starve the real captures of training updates.
        if mute is not None and mute.mode == "virtual" and self.global_step % 20 == 19:
            return self._virtual_mute_step(batch, mute, self.global_step // 20)
        capture_index = self._capture_index(self._train_capture_sampler, batch_idx)
        synthetic_mute = capture_index in self._synthetic_train_indices
        mse_scale = (
            self._capture_mse_scales[capture_index]
            if capture_index is not None and self._capture_mse_scales
            else 1.0
        )
        mrstft_scale = (
            self._capture_mrstft_scales[capture_index]
            if capture_index is not None and self._capture_mrstft_scales
            else 1.0
        )
        losses = []
        steps = self._size_steps(batch, synthetic_mute=True) if synthetic_mute else self._size_steps(batch)
        for size, (preds, targets, loss_dict) in steps:
            loss = _torch.zeros((), device=preds.device)
            segment_esr = self._segment_esr_min_power is not None
            dual = self._dual_settings is not None
            if dual and not synthetic_mute:
                if capture_index is None or not self._dual_energies:
                    raise RuntimeError("Dual file ESR requires capture-grouped training")
                pre, raw_weight, _ = self._dual_settings
                loss = (mse_scale * self._waveform_loss_scale *
                        _dual_file_esr(preds, targets, self._dual_energies[capture_index], pre, raw_weight))
                if self._rms_level_settings is not None:
                    level_weight, min_power = self._rms_level_settings
                    loss = loss + level_weight * _rms_level_loss(preds, targets, min_power)
            elif segment_esr and not synthetic_mute:
                loss = _segment_esr(preds, targets, self._segment_esr_min_power)
            for name, v in loss_dict.items():
                if v.weight is not None and v.weight > 0.0:
                    if v.value is None:
                        raise RuntimeError(
                            "Weighted training losses must define a tensor value"
                        )
                    weight = v.weight
                    if name in ("MSE", "MSE_FFT"):
                        if (segment_esr or dual) and not synthetic_mute:
                            continue  # MSE remains available for logging.
                        if synthetic_mute:
                            weight *= self._synthetic_loss_weight
                            if self._synthetic_loss_normalized and dual:
                                pre, raw_weight, _ = self._dual_settings
                                loss = loss + weight * self._waveform_loss_scale * _dual_file_esr(
                                    preds, _torch.zeros_like(targets), self._synthetic_loss_energy, pre, raw_weight)
                                continue
                            if self._synthetic_loss_normalized and segment_esr:
                                weight /= self._synthetic_loss_energy[0]
                        if not (segment_esr or dual):
                            weight *= mse_scale
                    elif name in ("MRSTFT", "Pre-emphasized MRSTFT"):
                        weight *= mrstft_scale
                    loss = loss + weight * v.value
            losses.append(loss)
            means = _bucket_means(loss_dict)
            if synthetic_mute:
                self._collect_mute_power(self._train_mute_powers, size, preds)
            else:
                self._train_metrics.update(preds, targets, means, capture_index)
                if size is not None:
                    self._train_size_metrics.setdefault(size, _EpochMetrics()).update(
                        preds, targets, means, capture_index
                    )
        stacked = _torch.stack(losses)
        if mute is not None and mute.mode == "weight":
            stacked = stacked + mute.weight * self._mute_weight_losses(mute, self.global_step)
        if mute is not None and mute.mode == "anchor":
            # All microbatches in an accumulated update share the same cadence
            # and target. Lightning averages their losses. global_step persists
            # across checkpoints and keeps the rotation independent of the epoch.
            target_index, remainder = divmod(self.global_step, mute.interval)
            if remainder == 0:
                anchor_losses = self._mute_anchor_losses(batch, mute, target_index)
                stacked = stacked + (mute.weight * mute.interval) * anchor_losses
        return (
            stacked.sum()
            if self._loss_config.training_recipe == "a2"
            else stacked.mean()
        )

    def on_train_epoch_end(self):
        self._log_bucket(self._train_metrics.compute(), _TRAIN_BUCKET)
        for size, metrics in self._train_size_metrics.items():
            self._log_bucket(metrics.compute(), f"{_TRAIN_BUCKET}/{size}")
        self._report_mute_power(self._train_mute_powers, _TRAIN_BUCKET)

    def on_validation_epoch_start(self):
        self._val_metrics = _EpochMetrics()
        self._val_size_metrics = {}
        self._val_mute_powers = {}

    def validation_step(self, batch, batch_idx):
        capture_index = self._capture_index(self._val_capture_sampler, batch_idx)
        synthetic_mute = capture_index in self._synthetic_val_indices
        steps = self._size_steps(batch, synthetic_mute=True) if synthetic_mute else self._size_steps(batch)
        for size, (preds, targets, loss_dict) in steps:
            if synthetic_mute:
                self._collect_mute_power(self._val_mute_powers, size, preds)
            else:
                means = _bucket_means(loss_dict)
                self._val_metrics.update(preds, targets, means, capture_index)
                if size is not None:
                    self._val_size_metrics.setdefault(size, _EpochMetrics()).update(
                        preds, targets, means, capture_index
                    )
        # Reduction happens once in on_validation_epoch_end; nothing to return.

    def on_validation_epoch_end(self):
        self._report_mute_power(self._val_mute_powers, _VALIDATION_BUCKET)
        metrics = self._val_metrics.compute(include_worst=True)
        if not metrics:
            return
        self._log_bucket(metrics, _VALIDATION_BUCKET)
        size_results = {
            size: accumulator.compute(include_worst=True)
            for size, accumulator in self._val_size_metrics.items()
        }
        for size, scores in size_results.items():
            self._log_bucket(scores, f"{_VALIDATION_BUCKET}/{size}")
        val_loss_key = self._val_loss_key()
        if val_loss_key not in metrics:
            raise RuntimeError(
                f"Validation loss {val_loss_key!r} was not accumulated this epoch"
            )
        # Bare keys back the checkpoint monitor (val_loss), the checkpoint filename
        # (ESR, MSE), and any threshold-ESR early stopping.
        monitored = dict(metrics)
        for size, scores in size_results.items():
            monitored[f"ESR_{size}"] = scores["ESR"]
            if "ESR_worst" in scores:
                monitored[f"ESR_worst_{size}"] = scores["ESR_worst"]
        if len(size_results) == 1:
            # Existing checkpoint selectors use two slots. A single-width job
            # aliases that slot internally; its export contains one width only.
            scores = next(iter(size_results.values()))
            for size in ("lite", "full"):
                monitored[f"ESR_{size}"] = scores["ESR"]
        monitored["val_loss"] = metrics[val_loss_key]
        self.log_dict(monitored)

    def _val_loss_key(self) -> str:
        val_loss_type = self._loss_config.val_loss
        if isinstance(val_loss_type, str):
            return val_loss_type.upper()
        return val_loss_type.value.upper()

    def _log_bucket(self, metrics: dict[str, float], bucket: str) -> None:
        if not metrics:
            return
        self.log_dict({f"{name}/{bucket}": value for name, value in metrics.items()})


class _ParametricModelCheckpoint(_ModelCheckpoint):
    """
    Extends ModelCheckpoint to export a `_parametric.pnam` (and, for HyperWaveNet nets, a
    baked stock-WaveNet `.nam`) alongside each `.ckpt` it writes. Mirrors what
    ``nam.train.core._ModelCheckpoint`` does for the non-parametric trainer, so a hard
    crash mid-training still leaves usable `.nam` exports instead of only `.ckpt` files
    that require reloading through the training code to recover a model.
    """

    def __init__(
        self, *args, output_scale: _Optional[float] = None, user_metadata=None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._output_scale = output_scale
        self._user_metadata = user_metadata

    def _nam_stem(self, filepath: str) -> str:
        if not filepath.endswith(self.FILE_EXTENSION):
            raise ValueError(
                f"Checkpoint filepath {filepath} doesn't end in expected extension "
                f"{self.FILE_EXTENSION}"
            )
        return filepath[: -len(self.FILE_EXTENSION)]

    def _save_checkpoint(self, trainer: _pl.Trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        stem = _Path(self._nam_stem(filepath))
        outdir, basename = stem.parent, stem.name
        net = _get_parametric_net(trainer.model)
        try:
            if isinstance(net, _HyperWaveNet):
                _bake(net, net.nominal_params, output_scale=self._output_scale).export(
                    outdir, basename=basename, user_metadata=self._user_metadata
                )
            elif isinstance(net, (_HyperA2, _FiLMA2)):
                net.bake(net.nominal_params, output_scale=self._output_scale).export(
                    outdir, basename=basename, user_metadata=self._user_metadata
                )
            _export_parametric(
                net,
                outdir,
                basename=f"{basename}_parametric",
                output_scale=self._output_scale,
                user_metadata=self._user_metadata,
            )
        except NotImplementedError:
            # Defensive: nothing to checkpoint here if a future ParametricNet subclass
            # doesn't implement .nam weight export.
            pass

    def _remove_checkpoint(self, trainer: _pl.Trainer, filepath: str) -> None:
        super()._remove_checkpoint(trainer, filepath)
        stem = _Path(self._nam_stem(filepath))
        outdir, basename = stem.parent, stem.name
        for nam_basename, extension in (
            (basename, _Exportable.FILE_EXTENSION),
            (f"{basename}_parametric", _ParametricNet.FILE_EXTENSION),
            (f"{basename}_parametric", _Exportable.FILE_EXTENSION),  # Legacy exports
        ):
            nam_path = outdir / f"{nam_basename}{extension}"
            if nam_path.exists():
                nam_path.unlink()


def _create_parametric_checkpoint_callbacks(
    learning_config, output_scale: _Optional[float] = None, user_metadata=None
):
    """
    Same checkpoint cadence/naming as ``nam.train.full._create_callbacks(packed=False)``,
    but using ``_ParametricModelCheckpoint`` so each `.ckpt` also gets a `.nam` export.
    """
    validate_inside_epoch = "val_check_interval" in learning_config["trainer"]
    checkpoint_class = (
        _ParametricModelCheckpoint
        if learning_config.get("export_checkpoints", True)
        else _ModelCheckpoint
    )
    metadata_kwargs = (
        {"output_scale": output_scale, "user_metadata": user_metadata}
        if learning_config.get("export_checkpoints", True)
        else {}
    )
    if validate_inside_epoch:
        kwargs = {
            "every_n_train_steps": learning_config["trainer"]["val_check_interval"]
        }
    else:
        kwargs = {
            "every_n_epochs": learning_config["trainer"].get(
                "check_val_every_n_epoch", 1
            )
        }

    checkpoint_best = checkpoint_class(
        filename=(
            "{epoch:04d}_{step}_{ESR_full:.3e}"
            if learning_config.get("checkpoint_metric") == "ESR_full"
            else "{epoch:04d}_{step}_{ESR:.3e}_{MSE:.3e}"
        ),
        save_top_k=3,
        monitor=learning_config.get("checkpoint_metric", "val_loss"),
        **metadata_kwargs,
        **kwargs,
    )
    checkpoint_epoch = checkpoint_class(
        filename="checkpoint_epoch_{epoch:04d}",
        every_n_epochs=1,
        **metadata_kwargs,
    )
    callbacks = [checkpoint_best]
    if learning_config.get("separate_size_checkpoints"):
        callbacks.append(
            checkpoint_class(
                filename="lite_{epoch:04d}_{step}_{ESR_lite:.3e}",
                save_top_k=1,
                monitor="ESR_lite",
                **metadata_kwargs,
                **kwargs,
            )
        )
    if not validate_inside_epoch:
        callbacks.append(checkpoint_epoch)
        return callbacks
    checkpoint_last = checkpoint_class(
        filename="checkpoint_last_{epoch:04d}_{step}",
        **metadata_kwargs,
        **kwargs,
    )
    callbacks.extend([checkpoint_last, checkpoint_epoch])
    return callbacks


def _create_parametric_callbacks(
    learning_config, output_scale: _Optional[float] = None, user_metadata=None
):
    callbacks = _create_parametric_checkpoint_callbacks(
        learning_config, output_scale, user_metadata
    )
    threshold_esr = learning_config.get("threshold_esr")
    if threshold_esr is not None:
        callbacks.append(
            _ValidationStopping(monitor="ESR", stopping_threshold=threshold_esr)
        )
    return callbacks


def _parametric_plot_label(ds: _ParametricDataset) -> str:
    y_path = getattr(ds.dataset, "_y_path", None)
    if y_path is not None:
        return _Path(y_path).name
    params = ", ".join(f"{value:.3g}" for value in ds.params.detach().cpu().tolist())
    return f"params=[{params}]"


def _plot_parametric(
    model: _LightningModule,
    ds,
    savefig=None,
    show=True,
    window_start: _Optional[int] = None,
    window_end: _Optional[int] = None,
):
    if isinstance(ds, _ConcatDataset):

        def extend_savefig(i, original):
            if original is None:
                return None
            original = _Path(original)
            return original.with_name(f"{original.stem}_{i}{original.suffix}")

        for i, ds_i in enumerate(ds.datasets):
            _plot_parametric(
                model,
                ds_i,
                savefig=extend_savefig(i, savefig),
                show=show and i == len(ds.datasets) - 1,
                window_start=window_start,
                window_end=window_end,
            )
        return
    if not isinstance(ds, _ParametricDataset):
        raise TypeError(
            "Expected a ParametricDataset or ConcatDataset of ParametricDataset; "
            f"got {type(ds).__name__}"
        )
    with _torch.no_grad():
        sample_rate = ds.sample_rate if ds.sample_rate is not None else 48_000
        tx = len(ds.dataset.x) / sample_rate
        print(f"Run (t={tx:.2f})")
        t0 = _time()
        output = model(ds.dataset.x, ds.params).cpu().numpy().flatten()
        t1 = _time()
        try:
            rt = f"{tx / (t1 - t0):.2f}"
        except ZeroDivisionError:
            rt = "???"
        print(f"Took {t1 - t0:.2f} ({rt}x)")
    target = ds.dataset.y.cpu().numpy()
    # Held-out validation clips can be short (a tail of unseen audio). If the requested
    # window starts past the end of this clip the default slice plots nothing, so fall back
    # to the whole clip rather than an empty figure. ESR below is over the full signal.
    if window_start is not None and window_start >= len(output):
        window_start, window_end = None, None
    _plt.figure(figsize=(16, 5))
    _plt.plot(output[window_start:window_end], label="Prediction")
    _plt.plot(target[window_start:window_end], linestyle="--", label="Target")
    nrmse = _rms(_torch.tensor(output) - ds.dataset.y) / _rms(ds.dataset.y)
    esr = nrmse**2
    _plt.title(f"{_parametric_plot_label(ds)}\nESR={esr:.3f}")
    _plt.legend()
    if savefig is not None:
        _plt.savefig(savefig)
    if show:
        _plt.show()


def main(
    data_config,
    model_config,
    learning_config,
    outdir: _Path,
    no_show: bool = False,
    make_plots=True,
    extra_callbacks=(),
):
    raw_metadata = model_config.get("metadata")
    user_metadata = _UserMetadata.model_validate(raw_metadata) if raw_metadata else None
    if not outdir.exists():
        raise RuntimeError(f"No output location found at {outdir}")
    for basename, config in (
        ("data", data_config),
        ("model", model_config),
        ("learning", learning_config),
    ):
        with open(_Path(outdir, f"config_{basename}.json"), "w") as fp:
            _json.dump(config, fp, indent=4)

    if model_config["net"]["name"] == "PackedWaveNet":
        raise ValueError("PackedWaveNet is not supported by the parametric trainer")

    data_config = _data_config_from_model(data_config, model_config)
    model = _ParametricLightningModule.init_from_config(model_config)
    net = _get_parametric_net(model)

    data_config["common"] = data_config.get("common", {})
    if "nx" in data_config["common"]:
        _warn(
            f"Overriding data nx={data_config['common']['nx']} with model required "
            f"{net.receptive_field}"
        )
    data_config["common"]["nx"] = net.receptive_field

    dataset_train = _init_dataset(data_config, _Split.TRAIN)
    dataset_validation = _init_dataset(data_config, _Split.VALIDATION)
    inner_train = _ConcatDataset(_iter_inner_datasets(dataset_train))
    inner_validation = _ConcatDataset(
        _iter_inner_datasets(dataset_validation),
        allow_variable_ny=data_config.get("allow_variable_validation_lengths", False),
    )
    _apply_joint_dataset_hooks(
        dataset_train=inner_train,
        dataset_validation=inner_validation,
        hooks=_get_joint_dataset_hooks(data_config.get("joint", [])),
    )
    net.sample_rate = getattr(dataset_train, "sample_rate", None)
    _handshake_datasets(model, dataset_train, dataset_validation)
    output_scale = _output_scale_from_datasets((dataset_train, dataset_validation))
    model._output_scale = output_scale

    train_dataloader = _make_parametric_dataloader(
        dataset_train, learning_config["train_dataloader"]
    )
    if len(train_dataloader) == 0:
        raise ValueError(
            "Training captures are too short for the selected NY and batch size. Reduce NY or Batch Size."
        )
    val_dataloader = _make_parametric_dataloader(
        dataset_validation, learning_config["val_dataloader"]
    )
    # Lets _EpochMetrics pool ESR/MSE/MRSTFT per capture instead of over the whole split;
    # a no-op (single-level fallback) if capture_grouped_batches was turned off for a loader.
    model.set_capture_batch_samplers(
        train_sampler=train_dataloader.batch_sampler,
        val_sampler=val_dataloader.batch_sampler,
    )
    model.set_synthetic_mute_indices(
        learning_config.get("synthetic_mute_train_indices", ()),
        learning_config.get("synthetic_mute_validation_indices", ()),
        reference_rms=learning_config.get("synthetic_mute_reference_rms", False),
    )
    model.set_waveform_loss(learning_config)
    if (model._synthetic_train_indices or model._synthetic_val_indices) and (
        not isinstance(train_dataloader.batch_sampler, _CaptureBatchSampler)
        or not isinstance(val_dataloader.batch_sampler, _CaptureBatchSampler)
    ):
        raise ValueError("Synthetic mute captures require capture-grouped batches")
    rms = learning_config.get("rms_loss_normalization", True)
    if not isinstance(rms, bool):
        raise ValueError("rms_loss_normalization must be a boolean")
    rms = rms and model._segment_esr_min_power is None and model._dual_settings is None
    if model._dual_settings is not None:
        if not isinstance(train_dataloader.batch_sampler, _CaptureBatchSampler):
            raise ValueError("Dual file ESR requires capture-grouped batches")
        pre, _, floor = model._dual_settings
        model._dual_energies = _dual_file_energies(
            (capture.y for capture in _iter_inner_datasets(dataset_train)),
            model._synthetic_train_indices, pre, floor,
        )
    if model._synthetic_train_indices and model._synthetic_loss_normalized and (
            model._dual_settings is not None or model._segment_esr_min_power is not None):
        from statistics import median
        pairs = []
        pre = model._dual_settings[0] if model._dual_settings is not None else .85
        for i, capture in enumerate(_iter_inner_datasets(dataset_train)):
            if i in model._synthetic_train_indices:
                continue
            y = capture.y.detach().double()
            raw = y.square().mean().item()
            emphasized = (y[..., 1:] - pre * y[..., :-1]).square().mean().item() if model._dual_settings is not None else raw
            if raw > 0 and emphasized > 0 and _isfinite(raw) and _isfinite(emphasized):
                pairs.append((raw, emphasized))
        if not pairs:
            raise ValueError("Synthetic Mute ESR needs positive reference energy")
        model._synthetic_loss_energy = tuple(median(p[j] for p in pairs) for j in (0, 1))
    rms_exponent = learning_config.get("rms_loss_normalization_exponent", 2.0)
    if isinstance(rms_exponent, bool) or not isinstance(rms_exponent, (float, int)) or not _isfinite(rms_exponent) or not 0.01 <= rms_exponent <= 2.0:
        raise ValueError("RMS loss normalization exponent must be between 0.01 and 2")
    snr_weighted = learning_config.get("snr_weighted_loss_normalization", False)
    if not isinstance(snr_weighted, bool):
        raise ValueError("snr_weighted_loss_normalization must be a boolean")
    if rms or snr_weighted:
        if not isinstance(train_dataloader.batch_sampler, _CaptureBatchSampler):
            if snr_weighted:
                raise ValueError("SNR-weighted loss requires capture_grouped_batches")
        else:
            model.set_capture_mse_normalization(
                dataset_train,
                snr_weighted=snr_weighted,
                snr_noise_powers=learning_config.get("snr_noise_powers"),
                rms_exponent=rms_exponent,
                rms_enabled=rms,
            )
    _enable_training_fast_paths(
        net,
        (train_dataloader, val_dataloader),
        learning_config.get("torch_compile", {}),
    )
    callbacks = _create_parametric_callbacks(
        learning_config, output_scale, user_metadata
    )
    callbacks.extend(extra_callbacks)
    safe_io = any(getattr(cb, "_paranam_safe_checkpoint", False) for cb in extra_callbacks)
    if safe_io:
        from paranam.safe_checkpoint import checkpoint_io, load_model
    trainer = _pl.Trainer(
        **({"plugins": [checkpoint_io()]} if safe_io else {}),
        callbacks=callbacks,
        default_root_dir=outdir,
        **learning_config["trainer"],
    )

    try:
        try:
            with _filter_warnings("ignore", category=_PossibleUserWarning):
                _fast_conv1d.fit(
                    trainer,
                    learning_config,
                    model,
                    train_dataloader,
                    val_dataloader,
                    **learning_config.get("trainer_fit_kwargs", {}),
                )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            _release_training_fast_paths(net)
        # Reached on normal completion or a user interrupt; in both cases we still want to
        # export the best model. A hard training error instead propagates past this block
        # (skipping export so a secondary bake/export failure can't mask the real error)
        # while the outer `finally` still tears the datasets down.
        selector = next(
            (cb for cb in trainer.callbacks
             if callable(getattr(cb, "selected_checkpoints", None))),
            None,
        )
        selected = selector.selected_checkpoints() if selector is not None else None
        checkpoint_callback = trainer.checkpoint_callback
        best_checkpoint = (
            selected["full"]["path"]
            if selected and selected.get("full")
            else (
                checkpoint_callback.best_model_path
                if isinstance(checkpoint_callback, _ModelCheckpoint)
                else ""
            )
        )
        if best_checkpoint != "":
            model = (load_model(_ParametricLightningModule, best_checkpoint, model_config)
                     if safe_io else _ParametricLightningModule.load_from_checkpoint(
                         best_checkpoint, **_ParametricLightningModule.parse_config(model_config)))
        net = _get_parametric_net(model)
        if isinstance(net, _HyperA2) and len(net.sizes) == 2 and learning_config.get(
            "separate_size_checkpoints"
        ):
            lite_checkpoint = (
                selected["lite"]["path"]
                if selected and selected.get("lite")
                else next(
                    (
                        callback.best_model_path
                        for callback in trainer.checkpoint_callbacks
                        if callback.monitor == "ESR_lite"
                    ),
                    "",
                )
            )
            if lite_checkpoint:
                lite_model = (load_model(_ParametricLightningModule, lite_checkpoint, model_config)
                              if safe_io else _ParametricLightningModule.load_from_checkpoint(
                                  lite_checkpoint, **_ParametricLightningModule.parse_config(model_config)))
                net.branch("lite").load_state_dict(
                    lite_model.net.branch("lite").state_dict()
                )
        model.cpu()
        model.eval()
        net.sample_rate = getattr(dataset_train, "sample_rate", None)
        _handshake_datasets(model, dataset_train, dataset_validation)
        # Save models before plotting: a plot error or a blocking display must not
        # prevent the completed training run from producing its final .nam files.
        # HyperWaveNet and HyperA2 also export a fixed-setting snapshot; other
        # parametric nets (e.g. ConcatWaveNet) only get the parametric export.
        if isinstance(net, _HyperWaveNet):
            _bake(
                net,
                net.nominal_params,
                output_scale=output_scale,
            ).export(outdir, user_metadata=user_metadata)
        elif isinstance(net, (_HyperA2, _FiLMA2)):
            net.bake(net.nominal_params, output_scale=output_scale).export(
                outdir, user_metadata=user_metadata
            )
        _export_parametric(
            net,
            outdir,
            basename="model_parametric",
            output_scale=output_scale,
            user_metadata=user_metadata,
        )
        if make_plots:
            _plot_parametric(
                model,
                dataset_validation,
                savefig=_Path(outdir, "comparison.png"),
                window_start=100_000,
                window_end=110_000,
                show=False,
            )
            _plot_parametric(model, dataset_validation, show=not no_show)
    finally:
        dataset_train.teardown()
        dataset_validation.teardown()
