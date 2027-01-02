import json
import math

import pytest
from pathlib import Path

from nam.capture.params import KnobSpec, SwitchSpec
from paranam import training
from paranam.recipes import training_preset
from paranam.training_strategies import DEFAULTS
from paranam.workspace import Workspace, read_json
from tests.paranam.test_training import ready


def requested_settings():
    saved = json.loads(
        (Path(__file__).parent / "fixtures" / "hypera2-20261106-0252.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        **DEFAULTS,
        **saved,
        "cudnn_benchmark": True,
        # The configurable seed defaults to the historical parametric seed.
        "training_seed": 938,
        "fast_cpu_mrstft": "auto",
        "fast_cpu_mrstft_residual": False,
        "fast_cpu_threads": 0,
        "fast_cpu_profile": False,
        "fast_cpu_autotune": True,
        "fast_cpu_vulkan": False,
        "fast_cpu_vulkan_16bit": True,
        "fast_cpu_vulkan_mrstft_residual": False,
        "fast_cpu_vulkan_on_device": False,
        "fast_cpu_vulkan_async_validation": False,
        "fast_cpu_vulkan_double_buffer": True,
        "hypernetwork_recipe": "HyperA2",
        "hypernetwork_activation": "default",
        "a2_flavor": "packed",
        "a2_activation": "LeakyReLU",
        "trainable_ir_taps": 0,
        "mrstft_floor_dbfs": -300.0,
        "checkpoint_method": "validation",
        "checkpoint_alpha": 0.75,
        "train_esr_every": 1,
        "rate_preset": "a2_dataset_sqrt",
        "hypernetwork_rate_preset": "a2_dataset_sqrt",
        "hypernetwork_learning_rate": 0.001,
        "hypernetwork_lr_decay": 0.994,
        "hypernetwork_rank": 4,
        "hypernetwork_hidden_size": 16,
        "hypernetwork_hidden_layers": 1,
        "branch_loss_reduction": "sum",
        "snr_weighted_loss_normalization": False,
        # Explicit advanced-settings option, ON by default: it is
        # the historical MR-STFT loss (log-magnitude + spectral
        # convergence). Old projects without the key keep ON;
        # only an explicit saved False turns it off.
        "mrstft_spectral_convergence": True,
        "gradient_clipping": True,
        "rms_loss_normalization": True,
        "rms_loss_normalization_exponent": 2.0,
        "waveform_loss": "dual_file_esr",
        "dual_pre_emphasis": 0.0,
        "dual_raw_weight": 1.0,
        "waveform_loss_scale": 1.0,
        "dual_floor_db": 80.0,
        "weight_decay": 0.000040000000,
        "rms_level_weight": 0.01,
        "rms_level_min_rms_dbfs": -58.0,
        "segment_esr_min_rms_dbfs": -58.0,
        "synthetic_mute_reference_rms": False,
        # The compatible MSE objective is the default.
        "synthetic_mute_loss_normalized": False,
        "synthetic_mute_loss_weight": 1.0,
    }


def test_hypera2_preset_uses_current_defaults():
    assert training_preset("HyperA2") == requested_settings()


def test_new_projects_use_requested_preset_and_old_projects_keep_settings(tmp_path):
    workspace = Workspace.create(tmp_path / "New rig", "New rig")
    expected = requested_settings()
    assert Workspace(workspace.directory).training_options() == expected
    assert workspace.preferences["epochs"] == 200
    assert workspace.training_batch_size() == 16
    workspace.preferences.update(n_train=2, n_validation=1, corners=False)
    workspace.generate_plan()
    ready(workspace)
    spec = read_json(training.make_job(workspace) / "spec.json")
    model = spec["model"]
    assert model["optimizer"]["lr"] == 0.004
    assert model["optimizer"]["weight_decay"] == 0.000040000000
    assert model["optimizer"]["lr"] * model["hypernet_lr_scale"] == 0.001
    for name in ("audio", "hypernetwork"):
        schedule = spec["preferences"]["rate_schedule"][name]
        clock = model["lr_scheduler"]["kwargs"][name]
        assert clock["interval"] == "step"
        assert clock["step_size"] == pytest.approx(math.sqrt(62 * schedule["steps_per_epoch"]))
        assert clock["gamma"] == 0.994
    learning = spec["learning"]
    assert learning["waveform_loss"] == "dual_file_esr"
    assert learning["dual_pre_emphasis"] == 0.0
    assert learning["dual_raw_weight"] == 1.0
    assert learning["dual_floor_db"] == 80.0
    assert learning["waveform_loss_scale"] == 1.0

    from tests.paranam.legacy_recipes import legacy_hyperwavenet_preset
    from paranam.recipes import normalize_training_architecture
    legacy = legacy_hyperwavenet_preset()
    workspace.preferences["advanced_parametric"] = {
        key: value for key, value in legacy.items() if key != "waveform_loss"
    }
    # An explicitly saved legacy cadence is retained; new projects default to 5.
    workspace.preferences["advanced_parametric"]["train_esr_every"] = 1
    workspace.save()
    assert Workspace(workspace.directory).training_options() == normalize_training_architecture(dict(
        legacy, **DEFAULTS, hypernetwork_hidden_size=16, hypernetwork_hidden_layers=1,
        a2_flavor="packed", waveform_loss_scale=1.0,
        a2_activation="LeakyReLU", hypernetwork_activation="default",
        trainable_ir_taps=0, mrstft_floor_dbfs=-300.0,
        # No spectral-convergence key in the legacy save: the
        # historical loss had it on, so it resolves to True
        # (and stays out of the fingerprint at that default).
        mrstft_spectral_convergence=True,
        synthetic_mute_loss_weight=1.0,
        synthetic_mute_loss_normalized=False,
        train_esr_every=1, training_seed=938,
        fast_cpu_mrstft="auto", fast_cpu_mrstft_residual=False, fast_cpu_threads=0, fast_cpu_profile=False, fast_cpu_autotune=True, fast_cpu_vulkan=False,
        fast_cpu_vulkan_16bit=True, fast_cpu_vulkan_mrstft_residual=False, fast_cpu_vulkan_on_device=False,
        fast_cpu_vulkan_async_validation=False, fast_cpu_vulkan_double_buffer=True,
    ))
    workspace.preferences["advanced_parametric"]["hypernetwork_rank"] = 2
    workspace.save()
    assert Workspace(workspace.directory).training_options()["hypernetwork_rank"] == 2


def test_0252_architecture_optimizer_safety_flags_and_both_decay_clocks(workspace):
    workspace.preferences["advanced_parametric"] = training_preset("HyperA2")
    workspace.preferences["batch_size"] = 16
    workspace.draft_controls = [
        control.to_dict()
        for control in (
            KnobSpec("Gain", 0, 10),
            KnobSpec("Tone", 0, 10),
            SwitchSpec("Bright", ("Off", "On")),
        )
    ]
    workspace.preferences.update(n_train=4, n_validation=2)
    workspace.generate_plan()
    ready(workspace)
    spec = read_json(training.make_job(workspace) / "spec.json")
    hypernet = spec["model"]["net"]["config"]["hypernet"]
    assert hypernet == dict(
        hidden_sizes=[16],
        activation="LeakyReLU",
        selector={"exclude_suffixes": ["_conv.weight"]},
        mode="low_rank",
        rank=4,
    )
    assert spec["model"]["optimizer"] == {
        "class": "Adam",
        "lr": 0.004,
        "weight_decay": 0.000040000000,
    }
    assert spec["model"]["hypernet_lr_scale"] == 0.25
    assert spec["model"]["loss"]["training_recipe"] == "a2"
    assert spec["model"]["loss"]["mrstft_weight"] == 0.0005
    assert spec["model"]["lr_scheduler"]["class"] == "IndependentGroupLR"
    for name in ("audio", "hypernetwork"):
        clock = spec["model"]["lr_scheduler"]["kwargs"][name]
        schedule = spec["preferences"]["rate_schedule"][name]
        assert clock["interval"] == "step"
        assert clock["step_size"] == pytest.approx(math.sqrt(62 * schedule["steps_per_epoch"]))
        assert clock["gamma"] == 0.994
    assert spec["learning"]["trainer"]["gradient_clip_val"] == 1.0
    # cuDNN benchmark is a retired PyTorch/CUDA flag: the preset still
    # saves cudnn_benchmark=True in advanced_training (fingerprint /
    # editor compatibility), but a cpugrad job freezes the trainer
    # benchmark flag off and the resume guard ignores it for native
    # jobs, so it neither enables anything nor blocks resume.
    assert spec["preferences"]["advanced_training"]["cudnn_benchmark"] is True
    assert spec["learning"]["trainer"]["benchmark"] is False
    assert (
        spec["preferences"]["advanced_training"]["mrstft_spectral_convergence"]
        is True
    )
    assert spec["learning"]["trainer"]["deterministic"] is False
    assert spec["model"]["check_nonfinite_gradients"] is False
