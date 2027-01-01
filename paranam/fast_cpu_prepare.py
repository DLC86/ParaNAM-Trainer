"""Freeze the app's model schema and initial weights when a native job is queued."""
from copy import deepcopy


def build_template(model, metadata, sample_rate, seed=938):
    if model["net"]["name"] == "PackedWaveNet":
        from .native_initialization import available_library, static_template
        library = available_library()
        if library is not None:
            return static_template(model, metadata, sample_rate, seed, library)
    elif "conditioning" in model["net"]["config"]:
        from .native_initialization import available_library, film_template
        library = available_library(film=True)
        if library is not None:
            return film_template(model, metadata, sample_rate, seed, library)
    elif model["net"]["name"] == "HyperA2":
        from .native_initialization import available_library, hyper_template
        library = available_library(hyper=True)
        if library is not None:
            return hyper_template(model, metadata, sample_rate, seed, library)
    return _legacy_build_template(model, metadata, sample_rate, seed)


def _legacy_build_template(model, metadata, sample_rate, seed=938):
    # Temporary compatibility path for cloud-only installations without
    # the native library and legacy Engine clients.
    import torch

    from nam.models.parametric import HyperA2, FiLMA2
    from nam.models.wavenet import PackedWaveNet

    config = deepcopy(model["net"]["config"])
    kind = model["net"]["name"]
    # Native state keeps its two-slot checkpoint ABI. The worker evaluates only
    # the selected slot and finalization removes the unused export branch.
    config.pop("sizes", None)
    config["size"] = "full"
    if kind == "PackedWaveNet":
        from nam.train.core import _get_packed_model_config
        from nam._a2_options import acoustic_activation, set_acoustic_activation
        activation = acoustic_activation(config["submodels"][0]["config"])
        ir_taps = config.get("trainable_ir_taps", 0)
        config = _get_packed_model_config()["net"]["config"]
        if ir_taps:
            config["trainable_ir_taps"] = ir_taps
        if activation != "LeakyReLU":
            for child in config["submodels"]:
                set_acoustic_activation(child["config"], activation)
    cls = PackedWaveNet if kind == "PackedWaveNet" else (
        FiLMA2 if "conditioning" in config else HyperA2)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        net = cls.init_from_config(config)
        net.sample_rate = sample_rate
        payload = dict(version=net._get_export_version(), sample_rate=sample_rate,
                       metadata=dict(metadata), weights=[])
        shapes = []
        layout = []
        if cls is PackedWaveNet:
            children = []
            for i, threshold in enumerate((0.5, 1.0)):
                from .trainable_ir import wrap_nam
                sub = net.extract_submodel(i, include_ir=False)
                child = dict(version=sub._get_export_version(), architecture="WaveNet",
                             metadata=dict(metadata), sample_rate=sample_rate,
                             config=sub._export_config(), weights=sub._export_weights().tolist())
                if net.ir_taps:
                    child = wrap_nam(child, net._ir_tail[i].detach().cpu().numpy())
                children.append(dict(max_value=threshold, model=child))
            payload.update(architecture="SlimmableContainer", config=dict(submodels=children))
        else:
            payload.update(architecture=net._get_export_architecture(), config=net._export_config(),
                           weights=net._export_weights().tolist())
            if cls is FiLMA2:
                layout = [(k, list(v.shape)) for k, v in net._template.named_parameters()]
                shapes.append([list(v.shape) for v in net._conditioner.parameters()])
            else:
                for size in net.sizes:
                    shapes.append([list(v.shape) for v in net.branch(size)._hypernet.parameters()])
        template = dict(model=payload, shapes=shapes, layout=layout)
        if cls is PackedWaveNet:
            from .native_checkpoint_layout import NativeLayout
            native_layout = NativeLayout(net)
            template["inactive_adam_spans"] = native_layout.inactive_spans()
            template["inactive_adam_count"] = len(native_layout.inactive_parameters)
        return template


def prepare_switch_template(job, spec, workspace, *, require_local_engine=True):
    """Prepare native state for a job which has not performed any optimizer step."""
    from .fast_cpu_model import available
    from nam.capture.project import atomic_write_json
    from nam.capture.export import apply_model_display_indices
    if require_local_engine and not available():
        # The cpugrad engine is the local backend now; the legacy Fast CPU
        # library alone no longer decides whether a switch can be prepared.
        from . import gpugrad_model

        if not (gpugrad_model.available() or gpugrad_model.cpu_available()):
            raise ValueError(
                "The cpugrad training engine is unavailable on this computer")
    options = spec["preferences"]["advanced_training"]
    if spec["model"]["loss"].get("mrstft_weight") and options["ny"] <= 1024:
        raise ValueError("cpugrad with MRSTFT requires NY greater than 1024 samples")
    if spec.get("static_captures") is not None:
        metadata = dict(workspace.project.user_metadata)
        for key in ("input_level_dbu", "output_level_dbu"):
            value = getattr(workspace.project, key, None)
            if value is not None:
                metadata.setdefault(key, value)
    else:
        # Keep the export metadata frozen when the parametric job was queued.
        metadata = dict(spec["model"].get("metadata", {}))
    active = (spec.get("static_captures") is None
              and spec["preferences"].get("mode") == "active_learning")
    seed = spec["learning"].get("seed", 938)
    if active:
        seed += spec.get("round", 0) * 101
    template = build_template(spec["model"], metadata, workspace.project.sample_rate,
                              seed=seed)
    template["native_recipe_version"] = 2
    if spec.get("static_captures") is not None:
        template["capture_paths"] = {
            c["id"]: [e.y_path for e in workspace.project.entries if e.capture_id == c["id"]]
            for c in workspace.static_model_captures()
        }
        spec["learning"]["snr_weighted_loss_normalization"] = False
        spec["learning"]["rms_loss_normalization"] = False
    else:
        template["parametric_recipe_version"] = 1
        apply_model_display_indices(template["model"], [k.model_dump() for k in workspace.project.knobs],
                                    output_gain=spec["model"].get("output_gain"))
    atomic_write_json(job / "fast-cpu-template.json", template)
    if active:
        for member in range(1, spec.get("members", 1)):
            member_template = build_template(
                spec["model"], metadata, workspace.project.sample_rate,
                seed=seed + member)
            member_template["native_recipe_version"] = 2
            member_template["parametric_recipe_version"] = 1
            apply_model_display_indices(
                member_template["model"],
                [k.model_dump() for k in workspace.project.knobs],
                output_gain=spec["model"].get("output_gain"))
            atomic_write_json(job / f"member-{member}" / "native-template.json",
                              member_template)
