"""Named starting recipes; user edits remain separately persisted per capture type."""

import math
from pathlib import Path

from nam._training_defaults import (
    DEFAULT_PARAMETRIC_WEIGHT_DECAY,
    DEFAULT_SYNTHETIC_MUTE_LOSS_WEIGHT,
    DEFAULT_WAVEFORM_LOSS_SCALE,
    DEFAULT_WEIGHT_DECAY,
    MRSTFT_FLOOR_OFF_DBFS,
)
from nam.models.losses import (
    DEFAULT_RMS_LEVEL_WEIGHT,
    DEFAULT_SEGMENT_ESR_MIN_RMS_DBFS,
    DUAL_FILE_ESR_MODES,
)
from .fast_cpu_options import FAST_CPU_DEFAULTS


PRESET_SOURCE = "https://github.com/phillipmself/neural-amp-modeler-parametric/tree/a3684411076be69dab53505df14922487697f2cf"

FILM_PRESETS = {"FiLMA2 Neural": "neural", "FiLMA2 Linear": "linear"}
DEFAULT_HYPERNETWORK_RANK = 2
LR_DECAY_FACTORS = (0.1, 0.125, 0.25, 0.5, 1, 2, 4, 8, 10)

DATASET_RATE_PRESETS = ("a2_dataset", "a2_dataset_sqrt")
CONTROL_RATE_PRESETS = ("a2_updates", "a2_controls", "a2_slow")
UPDATE_RATE_PRESETS = (*CONTROL_RATE_PRESETS, *DATASET_RATE_PRESETS)
RATE_PRESET_LABELS = {
    "a2_updates": "A2 Cadence",
    "a2_slow": "A2 Slow",
    "a2_controls": "A2 Slower",
    "a2_dataset_sqrt": "Dataset-adaptive (√)",
    "a2_dataset": "A2 Dataset-normalized",
}


def control_cadence_multiplier(project):
    switches = sum(control.type == "switch" for control in project.knobs)
    return max(1, len(project.knobs) - switches) * 2**switches


def rate_cadence_multiplier(project, preset):
    if preset not in ("a2_controls", "a2_slow"):
        return 1
    factor = control_cadence_multiplier(project)
    return factor / math.sqrt(2) if preset == "a2_slow" else factor


def effective_lr_decay(options, *, hypernetwork=False):
    key = "hypernetwork_lr_decay" if hypernetwork else "lr_decay"
    base = options.get(key, options["lr_decay"])
    factor = options.get(key + "_factor", 1)
    if not math.isfinite(base) or not 0 <= base <= 1:
        raise ValueError(f"{'Hypernetwork LR Decay' if hypernetwork else 'LR Decay'} must be between 0 and 1")
    if isinstance(factor, bool) or factor not in LR_DECAY_FACTORS:
        raise ValueError("Choose a listed LR decay speed factor")
    return base ** factor


def normalize_training_architecture(options):
    """Retire the old preset label while preserving its effective settings."""
    options = dict(options)
    if options.get("hypernetwork_recipe") == "HyperWaveNet":
        # Fill only fields omitted by older projects; never apply a new preset.
        options.setdefault("hypernetwork_mode", "low_rank")
        options.setdefault("hypernetwork_rank", 2)
        options.setdefault("condition_dilated_convolutions", False)
        options.setdefault("branch_loss_reduction", "mean")
        options["hypernetwork_recipe"] = "HyperA2"
    return options

def default_parametric_weight_decay(waveform_loss):
    return (
        DEFAULT_PARAMETRIC_WEIGHT_DECAY if waveform_loss in DUAL_FILE_ESR_MODES
        else DEFAULT_WEIGHT_DECAY
    )


def legacy_hypernetwork_activation(recipe):
    """Resolve the persisted legacy 'default' alias, not new presets."""
    return "ReLU" if recipe in FILM_PRESETS else "LeakyReLU"


def training_preset(name):
    if name not in ("HyperA2", *FILM_PRESETS):
        raise ValueError(f"Unknown training preset: {name}")
    # Each recipe is explicit; frozen jobs keep their own effective options.
    film = name in FILM_PRESETS
    from .training_strategies import DEFAULTS
    return dict(
        **DEFAULTS,
        a2_flavor="packed",
        a2_activation="LeakyReLU",
        trainable_ir_taps=0,
        rate_preset="fixed_1000" if film else "a2_dataset_sqrt",
        cudnn_benchmark=True,
        deterministic_training=False,
        training_seed=938,
        **FAST_CPU_DEFAULTS,
        hypernetwork_rate_preset="fixed_1000" if film else "a2_dataset_sqrt",
        hypernetwork_lr_decay=0.95 if film else 0.994,
        hypernetwork_recipe=name,
        # FiLM's legacy (missing/"default") setting means ReLU in old jobs.
        # Store the new training default explicitly so it never changes those jobs.
        hypernetwork_activation="LeakyReLU" if name == "FiLMA2 Neural" else "default",
        hypernetwork_mode="low_rank",
        hypernetwork_rank=DEFAULT_HYPERNETWORK_RANK if film else 4,
        hypernetwork_hidden_size=16,
        hypernetwork_hidden_layers=1,
        condition_dilated_convolutions=False,
        branch_loss_reduction="sum",
        optimizer="Adam",
        checkpoint_method="validation",
        checkpoint_alpha=0.75,
        train_esr_every=1,
        learning_rate=0.004 if not film else 0.002,
        hypernetwork_learning_rate=0.001 if not film else 0.002,
        lr_decay=0.95 if film else 0.994,
        ny=48000 if film else 8192,
        fit_mrstft=True,
        rms_loss_normalization=not film,
        rms_loss_normalization_exponent=2.0,
        waveform_loss="dual_file_esr",
        dual_pre_emphasis=0.85 if film else 0.0,
        dual_raw_weight=1.0,
        waveform_loss_scale=DEFAULT_WAVEFORM_LOSS_SCALE,
        dual_floor_db=30.0 if film else 80.0,
        rms_level_weight=DEFAULT_RMS_LEVEL_WEIGHT,
        rms_level_min_rms_dbfs=DEFAULT_SEGMENT_ESR_MIN_RMS_DBFS,
        segment_esr_min_rms_dbfs=DEFAULT_SEGMENT_ESR_MIN_RMS_DBFS,
        snr_weighted_loss_normalization=False,
        mrstft_weight=0.0005,
        mrstft_spectral_convergence=True,
        mrstft_floor_dbfs=MRSTFT_FLOOR_OFF_DBFS,
        weight_decay=default_parametric_weight_decay("dual_file_esr"),
        gradient_clipping=True,
        gradient_clip_val=1.0,
        check_nonfinite_gradients=False,
        synthetic_mute_reference_rms=False,
        synthetic_mute_loss_normalized=False,
        synthetic_mute_loss_weight=DEFAULT_SYNTHETIC_MUTE_LOSS_WEIGHT,
    )


def preset_batch_size(name):
    return 12 if name in FILM_PRESETS else 16


def a2_update_schedule(
    data,
    directory,
    batch_size,
    ny,
    epochs,
    learning_rate,
    hypernetwork_learning_rate,
    reference_gamma=0.994,
    *,
    cadence_multiplier=1,
    normalization=None,
):
    """Match the official single-standard-capture A2 decay per optimizer update.

    Header-only accounting mirrors Dataset cropping/context and the capture-grouped
    drop-last sampler. The reference always uses bundled standard audio, NY=8192,
    batch=16 and the official 10s / final-9s split, independent of custom inputs.
    cadence_multiplier spaces the same discrete reductions farther apart.
    Dataset normalization instead scales by actual complete updates/reference
    updates, linearly or by its square root. It never counts validation captures.
    """
    import soundfile as sf
    from nam.capture.export import (
        _WAVENET_DILATIONS,
        _WAVENET_KERNEL_SIZES,
        _WAVENET_HEAD,
    )
    from .signals import asset_path

    if batch_size < 1 or ny < 1 or epochs < 1 or not 0 <= reference_gamma <= 1:
        raise ValueError(
            "The A2 cadence preset requires positive batch, NY and epochs, and 0 <= decay <= 1"
        )
    if (
        isinstance(cadence_multiplier, bool)
        or not isinstance(cadence_multiplier, (int, float))
        or not math.isfinite(cadence_multiplier)
        or cadence_multiplier <= 0
    ):
        raise ValueError("The A2 cadence multiplier must be a positive finite number")
    receptive_field = (
        1
        + sum((k - 1) * d for k, d in zip(_WAVENET_KERNEL_SIZES, _WAVENET_DILATIONS))
        + _WAVENET_HEAD["kernel_size"]
        - 1
    )
    reference = sf.info(asset_path("standard.wav"))
    reference_samples = reference.frames - 19 * reference.samplerate - 1
    reference_steps = ((reference_samples - receptive_field + 1) // 8192) // 16
    if reference_steps < 1:
        raise ValueError("The bundled A2 reference signal is too short")
    steps, total_seconds = 0, 0
    for item in data["train"]:
        row = {**data.get("common", {}), **item}
        x = sf.info(Path(directory) / row["x_path"])
        y_path = Path(directory) / row["y_path"]
        if y_path.is_file():
            y = sf.info(y_path)
            if (x.frames, x.samplerate) != (y.frames, y.samplerate):
                raise ValueError(
                    "Training input and capture must have matching lengths and sample rates"
                )

        def endpoint(which):
            for suffix in ("_samples", "", "_seconds"):
                value = row.get(which + suffix)
                if value is not None:
                    return (
                        int(value * x.samplerate)
                        if suffix == "_seconds"
                        else int(value)
                    )
            return None

        start, stop, _ = slice(endpoint("start"), endpoint("stop")).indices(x.frames)
        count = stop - start - abs(int(row.get("delay", 0)))
        windows = max(0, (count - receptive_field + 1) // ny)
        capture_steps = windows // batch_size
        if capture_steps < 1:
            raise ValueError(
                "A training capture has no complete batch: reduce Batch Size or NY, or use a longer input signal"
            )
        steps += capture_steps
        total_seconds += count / x.samplerate
    if steps < 1:
        raise ValueError("Apply a capture plan before calculating the A2 cadence")
    if normalization not in (None, *DATASET_RATE_PRESETS):
        raise ValueError("Unknown dataset cadence normalization")
    ratio = steps / reference_steps
    if normalization is not None:
        cadence_multiplier = (
            ratio if normalization == "a2_dataset" else math.sqrt(ratio)
        )
    interval = (
        steps if normalization == "a2_dataset" else reference_steps * cadence_multiplier
    )
    decay_steps = int(interval) if float(interval).is_integer() else interval
    reductions = math.floor(steps * epochs / decay_steps)
    factor = reference_gamma**reductions
    return dict(
        protocol=(
            f"{normalization}-update-cadence-v1"
            if normalization
            else (
                "a2-standard-update-cadence-fractional-v1"
                if not float(interval).is_integer()
                else (
                    "a2-standard-update-cadence-v1"
                    if cadence_multiplier == 1
                    else "a2-standard-update-cadence-scaled-v1"
                )
            )
        ),
        reference_steps=reference_steps,
        cadence_multiplier=cadence_multiplier,
        decay_steps=decay_steps,
        reference_batch_size=16,
        reference_ny=8192,
        reference_gamma=reference_gamma,
        steps_per_epoch=steps,
        **({"dataset_reference_ratio": ratio} if normalization else {}),
        training_seconds=total_seconds,
        gamma_epoch=(
            math.exp(math.log(reference_gamma) * steps / decay_steps)
            if reference_gamma
            else 0.0
        ),
        final_learning_rate=learning_rate * factor,
        final_hypernetwork_learning_rate=hypernetwork_learning_rate * factor,
        equivalent_a2_epochs=steps * epochs / reference_steps,
        equivalent_decay_epochs=steps * epochs / decay_steps,
        reductions=reductions,
    )


def workspace_update_schedule(workspace):
    """Preview pending/captured rows using the same processing as a new job."""
    from nam.capture.export import build_data_config
    from .evaluation import reserve_validation_audio

    project = workspace.project.model_copy(deep=True)
    for entry in project.entries:
        entry.status = "captured"
    data = build_data_config(project)
    reserve_validation_audio(data)
    options = workspace.training_options()
    return a2_update_schedule(
        data,
        workspace.directory,
        workspace.training_batch_size(),
        options["ny"],
        workspace.preferences["epochs"],
        options["learning_rate"],
        options["hypernetwork_learning_rate"],
        effective_lr_decay(options),
        cadence_multiplier=rate_cadence_multiplier(project, options["rate_preset"]),
        normalization=(
            options["rate_preset"]
            if options["rate_preset"] in DATASET_RATE_PRESETS
            else None
        ),
    )


def rate_group_schedule(
    project, data, directory, batch_size, epochs, options, *, hypernetwork=False
):
    """Serializable scheduler/preview description for one independently timed group."""
    preset = (
        options.get("hypernetwork_rate_preset", "follow")
        if hypernetwork
        else options["rate_preset"]
    )
    follow = preset == "follow"
    if follow:
        preset = options["rate_preset"]
    rate = options["hypernetwork_learning_rate" if hypernetwork else "learning_rate"]
    gamma = effective_lr_decay(options, hypernetwork=hypernetwork and not follow)
    if preset == "manual":
        return dict(
            preset=preset,
            interval="epoch",
            step_size=1,
            gamma=gamma,
            initial_learning_rate=rate,
            final_learning_rate=rate * gamma**epochs,
            reductions=epochs,
        )
    if preset == "fixed_1000":
        accounting = a2_update_schedule(
            data, directory, batch_size, options["ny"], epochs, rate, rate, gamma
        )
        reductions = accounting["steps_per_epoch"] * epochs // 1000
        return dict(preset=preset, interval="step", step_size=1000, gamma=gamma,
                    initial_learning_rate=rate, final_learning_rate=rate * gamma**reductions,
                    reductions=reductions)
    if preset not in UPDATE_RATE_PRESETS:
        raise ValueError("Choose a listed learning-rate preset")
    schedule = a2_update_schedule(
        data,
        directory,
        batch_size,
        options["ny"],
        epochs,
        rate,
        rate,
        gamma,
        cadence_multiplier=rate_cadence_multiplier(project, preset),
        normalization=preset if preset in DATASET_RATE_PRESETS else None,
    )
    return dict(
        schedule,
        preset=preset,
        interval="step",
        step_size=schedule["decay_steps"],
        gamma=gamma,
        initial_learning_rate=rate,
    )


def workspace_group_schedules(workspace, options=None):
    from nam.capture.export import build_data_config
    from .evaluation import reserve_validation_audio

    project = workspace.project.model_copy(deep=True)
    for entry in project.entries:
        entry.status = "captured"
    data = build_data_config(project)
    reserve_validation_audio(data)
    return {
        name: rate_group_schedule(
            project,
            data,
            workspace.directory,
            workspace.training_batch_size(),
            workspace.preferences["epochs"],
            options if options is not None else workspace.training_options(),
            hypernetwork=hyper,
        )
        for name, hyper in (("audio", False), ("hypernetwork", True))
    }
