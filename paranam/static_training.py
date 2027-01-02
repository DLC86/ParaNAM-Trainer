"""Independent standard A2 models for a named batch of static captures."""

import copy
import os
import re
import time
from pathlib import Path

from nam.capture.project import atomic_write_json
from .model_names import model_basename


def model_config(project, size=None):
    from nam.train.core import _get_packed_model_config

    config = _get_packed_model_config()
    config["net"]["config"]["sample_rate"] = project.sample_rate
    return config


def train(data_config, model_config, learning, output, callback):
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader
    from nam.data import (
        Split,
        init_dataset,
        apply_joint_dataset_hooks,
        get_joint_dataset_hooks,
    )
    from nam.train.lightning_module import LightningModule, PackedLightningModule
    from nam.models import _fast_conv1d
    from nam.models.parametric._export import output_scale_from_datasets
    from .training import epoch_checkpoint

    module_class = (
        PackedLightningModule
        if model_config["net"]["name"] == "PackedWaveNet"
        else LightningModule
    )
    model = module_class.init_from_config(model_config)
    data = copy.deepcopy(data_config)
    data.setdefault("common", {})["nx"] = model.net.receptive_field
    for split in (Split.TRAIN, Split.VALIDATION):
        rows = data[split.value]
        if isinstance(rows, list) and len(rows) == 1:
            data[split.value] = rows[0]
    datasets = []
    try:
        datasets = [
            init_dataset(data, split) for split in (Split.TRAIN, Split.VALIDATION)
        ]
        apply_joint_dataset_hooks(
            dataset_train=datasets[0],
            dataset_validation=datasets[1],
            hooks=get_joint_dataset_hooks(data.get("joint", [])),
        )
        callback.train_output_scale = output_scale_from_datasets(datasets)
        model.net.sample_rate = datasets[0].sample_rate
        for dataset in datasets:
            dataset.handshake(model.net)
            model.net.handshake(dataset)
        loaders = []
        for dataset, key in zip(datasets, ("train_dataloader", "val_dataloader")):
            config = dict(learning[key])
            seed = config.pop("sampler_seed", None)
            if seed is not None:
                import torch
                from nam.train._samplers import EpochShuffleSampler

                config["generator"] = torch.Generator().manual_seed(seed)
                if config.pop("shuffle", False):
                    config["sampler"] = EpochShuffleSampler(dataset, seed)
            loaders.append(DataLoader(dataset, **config))
        if len(loaders[0]) == 0:
            raise ValueError(
                "Training capture is too short for the selected NY and batch size. Reduce NY or Batch Size."
            )
        from nam.train.lightning_module import PackedBestCheckpoint
        from pathlib import Path
        from .workspace import read_json

        best_by_size = PackedBestCheckpoint(dirpath=output / "size-checkpoints")
        saved_sizes = read_json(output / "size-checkpoints" / "packed_best.json", {})
        best_by_size.best = {
            entry["submodel_index"]: entry
            for entry in saved_sizes.get("submodels", [])
            if Path(entry["checkpoint_path"]).is_file()
        }
        reference_index = len(model.net.submodel_names) - 1
        best = pl.callbacks.ModelCheckpoint(
            monitor=f"ESR_packed_{reference_index}",
            save_top_k=1,
            filename="{epoch:04d}_{step}",
        )
        from .safe_checkpoint import checkpoint_io, load_model
        trainer = pl.Trainer(
            plugins=[checkpoint_io()],
            callbacks=[
                callback,
                *([best_by_size] if learning.get("separate_size_checkpoints") else []),
                best,
                epoch_checkpoint(callback, output.parent),
            ],
            default_root_dir=output,
            **learning["trainer"],
        )
        _fast_conv1d.fit(
            trainer, learning, model, *loaders, **learning.get("trainer_fit_kwargs", {})
        )
        if best.best_model_path:
            model = load_model(module_class, best.best_model_path, model_config)
        model.eval()
        if learning.get("separate_size_checkpoints"):
            from nam.train.core import _apply_packed_best_checkpoints

            _apply_packed_best_checkpoints(
                model, model_config, best_by_size.checkpoint_paths, safe_io=True
            )
        # Loading the best checkpoint creates a fresh net without dataset export
        # hooks. Restore the recorded level after the Full/Lite weights are chosen.
        datasets[0].handshake(model.net)
        model.net.sample_rate = datasets[0].sample_rate
        model.net.export(output)
    finally:
        for dataset in datasets:
            dataset.teardown()


def run_batch(job, spec, workspace, shared, elapsed_base, clock_start):
    import pytorch_lightning as pl
    import torch
    from .training import (
        build_progress_callback,
        read_json,
        annotate_validation_metadata,
        requested_total_epochs,
    )

    from .training_log import member_marker

    print(member_marker(-1), end="", flush=True)
    from . import member_control
    completed = list(shared.get("completed_members", []))
    member_exports = dict(shared.get("member_exports", dict(zip(map(str, completed), shared.get("exports", [])))))
    exports = list(member_exports.values())
    metadata = dict(workspace.project.user_metadata)
    for key in ("input_level_dbu", "output_level_dbu"):
        value = getattr(workspace.project, key)
        if value is not None:
            metadata[key] = value
    member = 0
    while member < len(spec["static_captures"]):
        if str(member) in member_control.holds(job):
            member += 1
            continue
        target = requested_total_epochs(job, spec)
        saved = read_json(job / f"resume-{member}.json", {})
        if member in completed and int(saved.get("completed_epoch") or 0) >= target:
            member += 1
            continue
        if member in completed:
            completed.remove(member)
            shared["completed_members"] = list(completed)
        if member > 0 and read_json(job / "command.json", {}).get("action") == "switch_device":
            from .training import TrainingPaused
            shared.update(status="paused", member=member, message="Device switch at member boundary")
            atomic_write_json(job / "progress.json", shared)
            raise TrainingPaused()
        capture = spec["static_captures"][member]
        print(member_marker(member), end="", flush=True)
        seed = spec["learning"].get("seed", 938 + member)
        pl.seed_everything(seed, workers=True)
        paths = {
            e.y_path for e in workspace.project.entries if e.capture_id == capture["id"]
        }
        data = copy.deepcopy(spec["data"])
        for split in ("train", "validation", "train_evaluation"):
            if split not in data:
                continue
            data[split] = [e for e in data[split] if e["y_path"] in paths]
            if len(data[split]) != 1:
                raise ValueError(
                    "Each static model requires one training and one validation recording"
                )
        output = job / f"member-{member}"
        output.mkdir(exist_ok=True)
        learning = copy.deepcopy(spec["learning"])
        if learning["trainer"].get("deterministic") is True:
            learning["train_dataloader"]["sampler_seed"] = seed
            learning["val_dataloader"]["sampler_seed"] = seed + 1
        learning["trainer"]["enable_progress_bar"] = False
        checkpoint = job / f"resume-{member}.ckpt"
        if checkpoint.exists():
            learning.setdefault("trainer_fit_kwargs", {})["ckpt_path"] = str(checkpoint)
        else:
            shared.update(best_esr=None, epoch=0)
        if os.environ.get("PARANAM_FORCE_CPU") == "1":
            # See training.run_job: force CPU even when Automatic was
            # already resolved to "gpu" by an earlier device switch.
            learning["trainer"]["accelerator"] = "cpu"
        pinned = (
            learning["trainer"]["accelerator"] != "cpu" and torch.cuda.is_available()
        )
        for split in ("train_dataloader", "val_dataloader"):
            learning[split]["pin_memory"] = pinned
        shared.update(
            elapsed=elapsed_base + time.monotonic() - clock_start,
            message=f"Training A2 Full + Lite: {capture['name']}",
        )
        callback = build_progress_callback(
            job, spec, member, shared, evaluation_data=data
        )
        train(data, spec["model"], learning, output, callback)
        # A changed limit may land after the old last epoch. Continue from
        # this member's saved optimizer checkpoint before exporting.
        target = requested_total_epochs(job, spec)
        saved = read_json(job / f"resume-{member}.json", {})
        if int(saved.get("completed_epoch") or 0) < target:
            continue
        model = read_json(output / "model.nam")
        # A model rename may happen from the queue while this member trains.
        captures_now = read_json(job / "spec.json", {}).get("static_captures") or []
        model_name = (
            captures_now[member].get("name", capture["name"])
            if member < len(captures_now) else capture["name"]
        )
        model.setdefault("metadata", {}).update(metadata)
        model["metadata"].update(capture.get("metadata", {}), name=model_name)
        if model.get("architecture") == "SlimmableContainer":
            for child in model["config"]["submodels"]:
                child["model"].setdefault("metadata", {}).update(metadata)
                child["model"]["metadata"].update(
                    capture.get("metadata", {}), name=model_name
                )
        from nam.capture.input_calibration import clear_unset_output_calibration
        clear_unset_output_calibration(model)
        from .export_metadata import training_provenance
        annotate_validation_metadata(
            model,
            callback.best_metrics,
            spec["model"]["optimizer"].get("class", "Adam"),
            provenance=training_provenance(spec, shared.get("device")),
        )
        safe_name = model_basename(model["metadata"].get("name"), "Capture")
        export_root = (
            Path(spec["models_directory"])
            if spec.get("models_directory")
            else workspace.directory / "models" / job.name
        )
        target = export_root / f"{safe_name}.nam"
        if str(target) in exports and (
            member_exports.get(str(member)) != str(target)
        ):
            target = export_root / capture["id"] / f"{safe_name}.nam"
        from .a2_flavors import flavor_for, select_export
        atomic_write_json(target, select_export(model, flavor_for(spec)))
        member_exports[str(member)] = str(target)
        exports = [member_exports[k] for k in sorted(member_exports, key=int)]
        if member not in completed:
            completed.append(member)
        shared.setdefault("member_results", {})[str(member)] = dict(
            completed_at=time.time(), completed_epoch=int(saved.get("completed_epoch") or 0),
            best_validation=callback.best_metrics, best_esr=callback.best,
            best_train_esr=callback.best_train, esr_history=list(callback.esr_history))
        shared.update(
            completed_members=list(completed),
            exports=list(exports), member_exports=member_exports,
            export=str(target),
            member=member + 1,
            elapsed=elapsed_base + time.monotonic() - clock_start,
        )
        atomic_write_json(job / "progress.json", shared)
        member += 1
        if member == spec["members"]:
            target_epochs = requested_total_epochs(job, spec)
            pending = [
                index for index in range(spec["members"])
                if str(index) not in member_control.holds(job) and int(read_json(job / f"resume-{index}.json", {}).get(
                    "completed_epoch"
                ) or 0) < target_epochs
            ]
            if pending:
                member = pending[0]
    incomplete = member_control.pending(job, spec, shared)
    state = member_control.terminal_status(job, incomplete)
    selected_member = incomplete[0] if incomplete else max(0, spec["members"] - 1)
    selected_epoch = int(read_json(job / f"resume-{selected_member}.json", {}).get("completed_epoch") or 0)
    shared.update(
        status=state,
        completed_at=time.time() if state == "completed" else None,
        member=selected_member,
        epoch=requested_total_epochs(job, spec) if state == "completed" else selected_epoch,
        completed_epoch=requested_total_epochs(job, spec) if state == "completed" else selected_epoch,
        eta=0,
        message=f"{len(exports)} static A2 models are ready",
        elapsed=elapsed_base + time.monotonic() - clock_start,
    )
    atomic_write_json(job / "progress.json", shared)
