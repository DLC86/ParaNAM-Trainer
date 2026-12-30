"""Shared export provenance and final native model metadata.

Native training retains its exact NumPy checkpoint state. The final export
uses the same NAM metadata and float32 JSON compaction routines as PyTorch.
"""
from __future__ import annotations

from copy import deepcopy


def training_provenance(spec, device=None):
    """Describe the frozen effective cpugrad recipe, not current UI settings.

    Every training device (GPU/CPU/Kaggle/Colab, and every legacy alias)
    runs the cpugrad backend; PyTorch remains only for export/ESR.
    """
    prefs = spec.get("preferences", {})
    requested = prefs.get("device", "auto")
    actual = str(device or "").split(":")[0]
    if requested == "kaggle":
        backend = "cpugrad (Kaggle)"
    elif requested in ("colab", "colab_auto"):
        backend = "cpugrad (Colab)"
    else:
        label = {"cpu": "CPU", "fast_cpu": "CPU", "cuda": "GPU", "mps": "GPU",
                 "xpu": "GPU", "gpu": "GPU", "vulkan": "GPU",
                 "kosmickrisp": "GPU", "moltenvk": "GPU"}.get(
                     actual or requested)
        backend = f"cpugrad ({label})" if label else "cpugrad"
    return dict(backend=backend,
                waveform_loss="mse" if spec.get("static_captures") else
                    spec.get("learning", {}).get("waveform_loss", "mse"),
                mrstft_weight=spec.get("model", {}).get("loss", {}).get("mrstft_weight") or 0)


def finalize_native_export(payload, spec, member=0, *, intermediate=False):
    """Calculate actual metadata after selecting both widths; never change
    native optimizer/checkpoint weights or run PyTorch training.

    Reconstruct CPU inference models from the final exported weights, using the
    frozen network config for parametric models (display indices can differ
    from their original neural layout). Use NAM's standard loudness input,
    nominal controls, date and compression heuristic.
    """
    import torch
    from nam.models._from_nam import init_from_nam
    from nam.models.exportable import Exportable, _compact_model_weights
    from nam.models.parametric import HyperA2, FiLMA2
    from .training import annotate_validation_metadata
    from .a2_flavors import flavor_for, select_export

    payload = deepcopy(payload)
    # The trained payload is authoritative for network topology: its
    # weights were produced by the frozen native template, which can
    # legitimately differ from the spec's declared config (legacy jobs,
    # device switches). The spec still supplies the parameter layout,
    # whose display indices can differ from the payload's.
    topology = {}
    if not spec.get("static_captures"):
        payload_config = payload.get("config", {})
        for key in ("hypernet", "conditioning", "head_scale", "activation",
                    "submodels", "sizes"):
            if key in payload_config:
                topology[key] = deepcopy(payload_config[key])
        if isinstance(topology.get("hypernet"), dict):
            topology["hypernet"].pop("delta_map", None)
        payload = select_export(payload, flavor_for(spec), finalize=False)
    metadata = payload.setdefault("metadata", {})
    training = metadata.get("training", {})
    static = payload["architecture"] == "SlimmableContainer"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        if static:
            children = payload["config"]["submodels"]
            user = {k: v for k, v in metadata.items()
                    if k not in ("date", "loudness", "gain", "training", "paranam_training")}
            captures = spec.get("static_captures") or []
            if member < len(captures):
                capture = captures[member]
                user.update(capture.get("metadata", {}), name=capture["name"])
            metadata.update(user)
            flavor = flavor_for(spec)
            # Native single-width jobs keep both slots for checkpoint ABI;
            # never measure or inherit metadata from an untrained sibling.
            measured = children if flavor == "packed" else [children[0 if flavor == "lite" else -1]]
            for child in measured:
                model = child["model"]
                net = init_from_nam(model).cpu().eval()
                md = model.setdefault("metadata", {})
                md.update(user)
                for key in ("loudness", "gain"):
                    md.pop(key, None)
                md.update(net._get_non_user_metadata())
            metadata.update(Exportable._get_non_user_metadata(None))
            highest = max(measured, key=lambda child: child["max_value"])["model"]["metadata"]
            for key in ("loudness", "gain"):
                metadata.pop(key, None)
                if key in highest:
                    metadata[key] = highest[key]
            from nam.capture.input_calibration import clear_unset_output_calibration
            clear_unset_output_calibration(payload)
        else:
            config = deepcopy(spec["model"]["net"]["config"])
            if topology:
                # Reconstruct the net that actually produced these
                # weights; a spec/template topology divergence must not
                # fail the export after training has completed.
                for key in ("hypernet", "conditioning", "activation"):
                    config.pop(key, None)
                config.update(topology)
            config["sample_rate"] = payload["sample_rate"]
            # The saved layout is compared value by value with the derived one, and a checkpoint that came from PyTorch
            # differs in what does not matter: head_scale rounded to float32, no display indices. The import below checks
            # the number of weights.
            config.pop("submodels", None)
            flavor = flavor_for(spec)
            if flavor != "packed":
                # Native checkpoints keep both widths for their ABI, but the
                # payload above has already been trimmed to the selected one.
                # Older specs may still describe a two-branch training net.
                # Reconstruct only the exported width, with a freshly derived
                # layout rather than any stale packed submodel offsets.
                config.update(sizes=[flavor], size=flavor)
            cls = FiLMA2 if "conditioning" in config else HyperA2
            net = cls.init_from_config(config).cpu().eval()
            net.import_weights(payload["weights"])
            net.set_size(net.sizes[-1])
            if intermediate and training.get("validation_esr_full") is not None:
                from .evaluation import complete_train_esr
                scores = complete_train_esr(spec, net, {
                    size: training.get(f"train_esr_{size}") for size in ("full", "lite")
                })
                for size, value in scores.items():
                    training[f"train_esr_{size}"] = value
            for key in ("loudness", "gain"):
                metadata.pop(key, None)
            metadata.update(net._get_non_user_metadata())
            net.populate_size_metadata(payload)
    if training.get("validation_esr_full") is not None:
        full, lite = training["validation_esr_full"], training["validation_esr_lite"]
        epoch = training.get("epoch_full", training["epoch"])
        metrics = dict(full=full, lite=lite, mean=(full+lite)/2, epoch=epoch,
                       epoch_full=epoch, epoch_lite=training.get("epoch_lite", epoch),
                       train_full=None if static else training.get("train_esr_full"),
                       train_lite=None if static else training.get("train_esr_lite"))
        advanced = None if static else deepcopy(spec.get("preferences", {}).get("advanced_training", {}))
        if advanced is not None:
            # Legacy native jobs may have used a different effective recipe.
            advanced.update(waveform_loss=training.get("waveform_loss", "mse"),
                            fit_mrstft=bool(training.get("mrstft_weight")),
                            mrstft_weight=training.get("mrstft_weight", 0))
            if "checkpoint_method" in training:
                advanced["checkpoint_method"] = training["checkpoint_method"]
            if "checkpoint_alpha" in training:
                advanced["checkpoint_alpha"] = training["checkpoint_alpha"]
            if "deterministic_training" in training:
                advanced["deterministic_training"] = training["deterministic_training"]
        provenance = dict(backend=training.get("backend", "Fast CPU (Mike Oliphant)"),
                          waveform_loss=training.get("waveform_loss", "mse"),
                          mrstft_weight=training.get("mrstft_weight", 0))
        annotate_validation_metadata(payload, metrics, training.get("optimizer", "Adam"),
                                     advanced, provenance=provenance)
        if intermediate:
            metadata["training"]["intermediate"] = True
    # Native trainable tensors are float32. The shared helper keeps any value
    # changed by output compensation at its original non-float32 precision.
    return _compact_model_weights(select_export(payload, flavor_for(spec)), include_untagged=True)
