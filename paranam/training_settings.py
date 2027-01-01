"""Reconcile editable training choices with the fields consumed by the worker.

A historical spec is immutable. Retrain restores effective settings into a
new editor; it does not rewrite the source spec or copy its random seed.
"""
from copy import deepcopy

from nam._training_defaults import synthetic_mute_loss_normalized, synthetic_mute_loss_weight


def effective_frozen_options(spec, kind="parametric"):
    prefs = spec.get("preferences", {})
    options = deepcopy(prefs.get("advanced_training") or prefs.get("advanced_" + kind, {}))
    model = spec.get("model", {})
    learning = spec.get("learning", {})
    loss = model.get("loss", {})
    optimizer = model.get("optimizer", {})
    trainer = learning.get("trainer", {})

    def transfer(source, mapping):
        for key, dest in mapping.items():
            if key in source:
                options[dest] = source[key]

    # The native worker gets base learning rates from preferences, and the
    # optimizer's type/decay, loss and clipping from model/learning.
    transfer(optimizer, {"class": "optimizer", "weight_decay": "weight_decay"})
    if "lr" in optimizer:
        options.setdefault("learning_rate", optimizer["lr"])
        if "hypernet_lr_scale" in model:
            options.setdefault("hypernetwork_learning_rate", optimizer["lr"] * model["hypernet_lr_scale"])
    transfer(model, {"check_nonfinite_gradients": "check_nonfinite_gradients"})
    if "mrstft_weight" in loss:
        options["fit_mrstft"] = loss["mrstft_weight"] is not None
        if options["fit_mrstft"]:
            options["mrstft_weight"] = loss["mrstft_weight"]
            options["mrstft_spectral_convergence"] = loss.get("mrstft_spectral_convergence", True)
            options["mrstft_floor_dbfs"] = loss.get("mrstft_floor_dbfs", -300.)
    if trainer:
        options["gradient_clipping"] = trainer.get("gradient_clip_val") is not None
        if options["gradient_clipping"]:
            options["gradient_clip_val"] = trainer["gradient_clip_val"]
        if isinstance(trainer.get("deterministic"), bool):
            options["deterministic_training"] = trainer["deterministic"]
        if options.get("deterministic_training") and "seed" in learning:
            options["training_seed"] = learning["seed"]
    if kind == "parametric" and learning:
        waveform = learning.get("waveform_loss", "mse")
        options["waveform_loss"] = waveform
        if waveform.startswith("dual_file"):
            for key, default in (("dual_pre_emphasis", .85), ("dual_raw_weight", 1.),
                                 ("dual_floor_db", 30.), ("waveform_loss_scale", 1.)):
                options[key] = learning.get(key, default)
        transfer(learning, {key: key for key in (
            "dual_pre_emphasis", "dual_raw_weight", "dual_floor_db", "waveform_loss_scale",
            "segment_esr_min_rms_dbfs", "rms_level_weight", "rms_level_min_rms_dbfs",
            "rms_loss_normalization_exponent", "snr_weighted_loss_normalization")})
        # The disabled RMS controls remain editable when switching back to MSE.
        if waveform == "mse":
            transfer(learning, {"rms_loss_normalization": "rms_loss_normalization",
                                "synthetic_mute_reference_rms": "synthetic_mute_reference_rms"})
        options["synthetic_mute_loss_weight"] = synthetic_mute_loss_weight(learning)
        options["synthetic_mute_loss_normalized"] = synthetic_mute_loss_normalized(learning)
        if "training_recipe" in loss:
            options["branch_loss_reduction"] = "sum" if loss["training_recipe"] == "a2" else "mean"
        config = model.get("net", {}).get("config", {})
        if config.get("conditioning") in ("neural", "linear"):
            options["hypernetwork_recipe"] = "FiLMA2 " + config["conditioning"].title()
            if "conditioner_activation" in config:
                options["hypernetwork_activation"] = config["conditioner_activation"]
            elif config["conditioning"] == "neural":
                options["hypernetwork_activation"] = "ReLU"
        elif "hypernet" in config:
            hyper = config["hypernet"]
            options["hypernetwork_recipe"] = "HyperA2"
            transfer(hyper, {"activation": "hypernetwork_activation",
                             "mode": "hypernetwork_mode", "rank": "hypernetwork_rank"})
            sizes = hyper.get("hidden_sizes")
            if isinstance(sizes, list):
                options["hypernetwork_hidden_layers"] = len(sizes)
                if sizes:
                    options["hypernetwork_hidden_size"] = sizes[0]
            if "selector" in hyper:
                options["condition_dilated_convolutions"] = "_conv.weight" not in hyper["selector"].get("exclude_suffixes", [])
    scheduler = model.get("lr_scheduler", {})
    if scheduler.get("class") == "DurationLR":
        kwargs = scheduler.get("kwargs", {})
        transfer(kwargs, {"kind": "learning_rate_scheduler", "warmup": "learning_rate_warmup_percent"})
        if "final" in kwargs:
            options["final_learning_rate_percent"] = kwargs["final"] * 100.
    elif scheduler:
        options["learning_rate_scheduler"] = "exponential"
    return options


def frozen_settings_differences(spec, kind="parametric"):
    """Diagnose actual disagreements, ignoring absent and inactive UI fields."""
    saved = spec.get("preferences", {}).get("advanced_training", {})
    effective = effective_frozen_options(spec, kind)
    differences = {}
    for key, value in effective.items():
        if key not in saved or saved[key] == value:
            continue
        if key == "hypernetwork_activation" and saved[key] == "default":
            default = "ReLU" if effective.get("hypernetwork_recipe") == "FiLMA2 Neural" else "LeakyReLU"
            if value == default:
                continue
        # The spectral weight/threshold and clipping value are inactive when
        # their checkbox is off; effective_frozen_options keeps those choices.
        if isinstance(value, float) and isinstance(saved[key], (float, int)):
            from math import isclose
            if isclose(value, saved[key], rel_tol=1e-12, abs_tol=1e-15):
                continue
        differences[key] = {"advanced": saved[key], "effective": value}
    prefs = spec.get("preferences", {})
    model = spec.get("model", {})
    learning = spec.get("learning", {})
    optimizer = model.get("optimizer", {})
    from math import isclose

    def compare(key, worker, duplicate):
        if worker is None or duplicate is None:
            return
        if isinstance(worker, (float, int)) and isinstance(duplicate, (float, int)):
            if isclose(worker, duplicate, rel_tol=1e-12, abs_tol=1e-15):
                return
        elif worker == duplicate:
            return
        differences[key] = {"native": worker, "other_spec_field": duplicate}

    compare("optimizer.lr", saved.get("learning_rate"), optimizer.get("lr"))
    if "hypernet_lr_scale" in model and "lr" in optimizer:
        compare("model.hypernet_lr_scale", saved.get("hypernetwork_learning_rate"),
                optimizer["lr"] * model["hypernet_lr_scale"])
    compare("learning.train_dataloader.batch_size", prefs.get("batch_size"),
            learning.get("train_dataloader", {}).get("batch_size"))
    for entry in spec.get("data", {}).get("train", []):
        if entry.get("ny") is not None and entry["ny"] != saved.get("ny"):
            compare("data.train.ny", saved.get("ny"), entry["ny"])
            break
    return differences
