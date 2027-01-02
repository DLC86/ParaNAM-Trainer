"""Convert complete epoch checkpoints between Lightning and the native A2 worker.

The native worker never needs torch. Conversion runs while the instance lock
is held, before the device is changed. All new files are staged and validated
before any original checkpoint is replaced.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import torch

from .checkpoint_format import native_file as _native_file
from .native_checkpoint_layout import encode_adam, decode_adam
from .native_scheduler import capture_torch_clocks, restore_torch_clocks
from .workspace import read_json


def _module(spec):
    from nam.train.lightning_module import PackedLightningModule
    from nam.train.parametric import _ParametricLightningModule
    cls = PackedLightningModule if spec.get("static_captures") else _ParametricLightningModule
    return cls.init_from_config(spec["model"])


def _optimizers(module):
    configured = module.configure_optimizers()
    if isinstance(configured, torch.optim.Optimizer):
        return configured, []
    if isinstance(configured, dict):
        return configured["optimizer"], [configured["lr_scheduler"]["scheduler"]]
    optimizers, schedulers = configured
    if len(optimizers) != 1:
        raise ValueError("Native migration requires one optimizer")
    return optimizers[0], [s["scheduler"] for s in schedulers]


def _load(path):
    try:
        from .safe_checkpoint import load_checkpoint
        return load_checkpoint(path)
    except Exception as error:
        raise ValueError(f"Cannot safely read PyTorch checkpoint {path.name}") from error


def _from_torch(spec, state, template=None):
    # A checkpoint written before these fields were recorded carries no
    # hypernet_lr_scale/sample_rate.  The frozen spec (and its template) is
    # the authority for the job that produced the checkpoint, so supply the
    # missing metadata from there instead of assuming the historical
    # defaults (scale 1.0), which would reject or silently re-rate a
    # stabilized-recipe job.  A recorded value is never overwritten: a
    # genuine mismatch still fails in on_load_checkpoint.
    state = dict(state)
    state.setdefault("hypernet_lr_scale",
                     spec.get("model", {}).get("hypernet_lr_scale", 1.0))
    if state.get("sample_rate") is None:
        state["sample_rate"] = (
            (template or {}).get("model", {}).get("sample_rate")
            or spec.get("model", {}).get("net", {}).get("config", {}).get("sample_rate")
            or 48000)
    module = _module(spec)
    module.on_load_checkpoint(state)
    module.load_state_dict(state["state_dict"])
    return module


def _method(spec):
    options = spec["preferences"]["advanced_training"]
    return ("validation" if spec.get("static_captures") else options.get("checkpoint_method", "validation"),
            options.get("checkpoint_alpha", .75))


def _history(state):
    for callback in state.get("callbacks", {}).values():
        if isinstance(callback, dict) and "esr_history" in callback:
            return list(callback["esr_history"])
    raise ValueError("PyTorch checkpoint has no durable ESR history")


def _row(history, epoch):
    for row in history:
        if row["epoch"] == epoch:
            # Train ESR may be skipped on some epochs (train_esr_every).
            if all(math.isfinite(float(row[k])) for k in ("full", "lite", "train_full", "train_lite")
                   if k in ("full", "lite") or row.get(k) is not None):
                return row
    raise ValueError(f"Missing validated checkpoint metrics at epoch {epoch}")


def _normalization(job, spec, member, template):
    if not spec.get("static_captures"):
        return 1.
    from .fast_cpu_training import load_capture
    paths = template["capture_paths"][spec["static_captures"][member]["id"]]
    row = next(r for r in spec["data"]["train"] if r["y_path"] in paths)
    _, y, _ = load_capture(Path(spec["project"]), {**spec["data"].get("common", {}), **row},
                           [], template["model"]["sample_rate"])
    rms = float(np.sqrt(np.mean(y**2, dtype=np.float64)))
    if not rms:
        raise ValueError("Static normalization is undefined")
    return 10**(-18/20) / rms


def _raw_payload(template, net):
    payload = deepcopy(template["model"])
    if payload["architecture"] == "SlimmableContainer":
        for i, sub in enumerate(payload["config"]["submodels"]):
            from .trainable_ir import split_nam
            child = net.extract_submodel(i, include_ir=False)
            wave, ir = split_nam(sub["model"])
            wave["weights"] = child._export_weights().tolist()
            wave["config"]["head_scale"] = wave["weights"][-1]
            if ir is not None:
                ir["weights"][1:] = net._ir_tail[i].detach().cpu().numpy().tolist()
    else:
        # The template was frozen when the job was queued; the checkpoint's
        # own architecture (e.g. hypernetwork hidden sizes) is authoritative
        # for its weights.  Taking config/offsets from a stale template
        # slices the flat weights at the wrong boundaries and the native
        # conditioner reshape then fails on a mismatched parameter count.
        if hasattr(net, "_export_config"):
            payload["architecture"] = net._get_export_architecture()
            config = deepcopy(net._export_config())
            # Display indices are JSON metadata applied to the template at
            # queue time; keep them when the parameter order is unchanged.
            old_params = payload["config"].get("params", [])
            if [p.get("name") for p in old_params] == [p.get("name") for p in config.get("params", [])]:
                config["params"] = old_params
                for old_sub, sub in zip(payload["config"].get("submodels", []),
                                        config.get("submodels", [])):
                    if [p.get("name") for p in old_sub["config"].get("params", [])] == \
                            [p.get("name") for p in sub["config"].get("params", [])]:
                        sub["config"]["params"] = old_sub["config"]["params"]
            payload["config"] = config
        payload["weights"] = net._export_weights().tolist()
        for sub in payload["config"].get("submodels", []):
            sub["config"]["head_scale"] = payload["weights"][sub["weight_offset"] + sub["base_weight_count"] - 1]
    return payload


def _member_template(template, raw, net):
    """Native template whose conditioner layout matches the checkpoint net."""
    member = {**template, "model": raw}
    if hasattr(net, "branch") and hasattr(net, "sizes"):
        member["shapes"] = [[list(p.shape) for p in net.branch(size)._hypernet.parameters()]
                            for size in net.sizes]
        member["layout"] = []
    elif hasattr(net, "_conditioner") and hasattr(net, "_template"):
        member["shapes"] = [[list(p.shape) for p in net._conditioner.parameters()]]
        member["layout"] = [(k, list(v.shape)) for k, v in net._template.named_parameters()]
    return member


def _import_payload(spec, payload, *, raw_template=None):
    module = _module(spec)
    net = module.net
    net.sample_rate = (payload.get("sample_rate")
                       or spec.get("model", {}).get("net", {}).get("config", {}).get("sample_rate")
                       or 48000)
    if spec.get("static_captures"):
        for i, sub in enumerate(payload["config"]["submodels"]):
            from .trainable_ir import split_nam
            if net.ir_taps:
                from nam.models._from_nam import init_from_nam
                exported = deepcopy(sub["model"])
                wave, _ = split_nam(exported)
                if raw_template is not None:
                    fixed, _ = split_nam(raw_template["config"]["submodels"][i]["model"])
                    wave["weights"][-1] = fixed["weights"][-1]
                    wave["config"]["head_scale"] = fixed["weights"][-1]
                net.import_submodel(i, init_from_nam(exported))
                continue
            child = net.extract_submodel(i)
            values = list(sub["model"]["weights"])
            if raw_template is not None:
                # The candidate is in physical output units. The last scalar
                # is fixed, not learned; recover it from the raw training template.
                values[-1] = raw_template["config"]["submodels"][i]["model"]["weights"][-1]
            child.import_weights(values)
            net.import_submodel(i, child)
        net.apply_mask()
    else:
        net.import_weights(payload["weights"])
    return module


def _candidate_payload(spec, member, template, net, row, scale):
    payload = _raw_payload(template, net)
    payload["metadata"].update(spec["model"].get("metadata", {}))
    if spec.get("static_captures"):
        capture = spec["static_captures"][member]
        for sub in payload["config"]["submodels"]:
            from .trainable_ir import split_nam
            child, _ = split_nam(sub["model"])
            child["weights"][-1] /= scale
            child["config"]["head_scale"] = child["weights"][-1]
        for m in [payload, *[s["model"] for s in payload["config"]["submodels"]]]:
            m["metadata"].update(capture.get("metadata", {}), name=capture["name"])
    method, alpha = _method(spec)
    payload["metadata"]["training"] = dict(
        validation_reference="full", validation_esr=row["full"],
        validation_esr_full=row["full"], validation_esr_lite=row["lite"],
        train_esr_full=row.get("train_full"), train_esr_lite=row.get("train_lite"),
        epoch=row["epoch"], epoch_full=row["epoch"], epoch_lite=row["epoch"],
        optimizer=spec["model"]["optimizer"].get("class", "Adam"),
        checkpoint_method=method, checkpoint_alpha=alpha,
    )
    return payload


def _torch_candidates(job, spec, member, checkpoint, history, film):
    from .checkpoint_selection import select_candidate
    method, alpha = _method(spec)
    callbacks = checkpoint.get("callbacks", {})
    frontier = {"full": [], "lite": []}
    paths = {}
    if not history:
        return frontier, paths
    if spec.get("static_captures"):
        entries = read_json(job / f"member-{member}" / "size-checkpoints" / "packed_best.json", {}).get("submodels", [])
        for entry in entries:
            size = ("lite", "full")[entry["submodel_index"]]
            epoch = int(entry["epoch"]) + 1
            row = _row(history, epoch)
            frontier[size] = [dict(epoch=epoch, val=row[size], train=row["train_" + size])]
            paths[epoch] = Path(entry["checkpoint_path"])
    elif method != "validation":
        selector = callbacks.get("ParametricCheckpointSelector")
        if not selector or selector["method"] != method:
            raise ValueError("Missing historical checkpoint selection state")
        for size in frontier:
            if film and size == "lite":
                continue
            for item in selector["frontier"][size]:
                epoch = int(item["epoch"])
                frontier[size].append({k: item[k] for k in ("epoch", "val", "train")})
                paths[epoch] = Path(item["path"])
    else:
        for size in frontier:
            if film and size == "lite":
                continue
            entry = next((v for v in callbacks.values() if isinstance(v, dict) and
                          v.get("monitor") == "ESR_" + size), None)
            if not entry or not entry.get("best_model_path"):
                raise ValueError("Missing PyTorch best checkpoint for " + size)
            path = Path(entry["best_model_path"])
            snapshot = _load(path)
            epoch = int(snapshot["epoch"]) + 1
            row = _row(history, epoch)
            frontier[size] = [dict(epoch=epoch, val=row[size], train=row["train_" + size])]
            paths[epoch] = path
    for size in ("full",) if film else ("full", "lite"):
        if select_candidate(frontier[size], method, alpha) is None:
            raise ValueError("Missing historical checkpoint for " + size)
    root = (job / f"member-{member}").resolve()
    for path in paths.values():
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError("Best checkpoint does not belong to this training member")
    return frontier, paths


def _to_native(job, stage, spec, member, path, template):
    from .fast_cpu_training import Model, save, _selected_payload
    checkpoint = _load(path)
    module = _from_torch(spec, checkpoint, template)
    optimizer, schedulers = _optimizers(module)
    optimizer.load_state_dict(checkpoint["optimizer_states"][0])
    if len(schedulers) != len(checkpoint.get("lr_schedulers", [])):
        raise ValueError("PyTorch scheduler count has changed")
    for scheduler, state in zip(schedulers, checkpoint.get("lr_schedulers", [])):
        scheduler.load_state_dict(state)
    encoded = encode_adam(module.net, optimizer)
    info = read_json(job / f"resume-{member}.json", {})
    epoch = int(info["completed_epoch"])
    history = _history(checkpoint)
    if max((row["epoch"] for row in history), default=0) != epoch:
        raise ValueError("PyTorch resume checkpoint is not at a complete epoch")
    clocks = capture_torch_clocks(optimizer, schedulers, spec["model"].get("lr_scheduler"),
                                   completed_epoch=epoch, global_step=checkpoint["global_step"],
                                   adam_step=encoded["step"])
    if "global_step" in info and info["global_step"] != clocks["schedule_step"]:
        raise ValueError("PyTorch checkpoint step does not match resume metadata")
    raw = _raw_payload(template, module.net)
    # A HyperA2 anchor is fixed for the entire run. Preserve its exact
    # serialized values instead of generating a new anchor from a seed.
    member_template = _member_template(template, raw, module.net)
    native = Model(member_template)
    for i, p in enumerate(native.params):
        if not np.array_equal(p, encoded[f"w{i}"]):
            raise ValueError("Native and PyTorch parameter layouts differ")
    scale = _normalization(job, spec, member, template)
    if spec.get("static_captures") and epoch:
        if not math.isclose(float(checkpoint.get("output_scale") or 0), scale, rel_tol=2e-6):
            raise ValueError("Static output normalization differs between backends")
    frontier, paths = _torch_candidates(job, spec, member, checkpoint, history, native.film)
    candidate_dir = stage / f"member-{member}" / "native-selection"
    for number, candidate in paths.items():
        historical = _from_torch(spec, _load(candidate), template)
        save(candidate_dir / f"epoch-{number:06d}.json",
             _candidate_payload(spec, member, member_template, historical.net, _row(history, number), scale))
    if frontier["full"]:
        method, alpha = _method(spec)
        best_name = "model.nam" if spec.get("static_captures") else "model_parametric.pnam"
        save(candidate_dir.parent / best_name,
             _selected_payload(candidate_dir, frontier, method, alpha, native.film))
    # Preserve the fixed template per member. The raw weights are redundant,
    # but guarantee exact anchors, head scales and layout after a switch.
    save(stage / f"member-{member}" / "native-template.json", member_template)
    state = {**encoded, **clocks, "normalization": scale, "history": json.dumps(history),
             "frontier": json.dumps(frontier),
             "best": min((row["full"] for row in history), default=float("inf")),
             "lite_best": min((row["lite"] for row in history), default=float("inf"))}
    with (stage / path.name).open("wb") as stream:
        np.savez(stream, **state)


def _fill_tracker(tracker, count):
    for key in ("ready", "started", "processed", "completed"):
        if hasattr(tracker, key):
            setattr(tracker, key, count)


def _loops(epoch, step):
    import pytorch_lightning as pl
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False)
    fit = trainer.fit_loop
    for tracker in (fit.epoch_progress.total, fit.epoch_progress.current):
        _fill_tracker(tracker, epoch)
    loop = fit.epoch_loop
    _fill_tracker(loop.batch_progress.total, step)
    _fill_tracker(loop.automatic_optimization.optim_progress.optimizer.step.total, step)
    _fill_tracker(loop.automatic_optimization.optim_progress.optimizer.zero_grad.total, step)
    loop._batches_that_stepped = step
    return {"fit_loop": fit.state_dict(), "validate_loop": trainer.validate_loop.state_dict(),
            "test_loop": trainer.test_loop.state_dict(), "predict_loop": trainer.predict_loop.state_dict()}


def _checkpoint(module, epoch, step, row, scale):
    import pytorch_lightning as pl
    result = {"epoch": max(0, epoch-1), "global_step": step, "pytorch-lightning_version": pl.__version__,
              "state_dict": module.state_dict()}
    module.on_save_checkpoint(result)
    if scale is not None:
        result["output_scale"] = scale
    if row:
        result.update(validation_reference="full", validation_esr=row["full"],
                      validation_esr_full=row["full"], validation_esr_lite=row["lite"],
                      train_esr_full=row.get("train_full"), train_esr_lite=row.get("train_lite"))
    return result


def _candidate_row(payload):
    md = payload["metadata"]["training"]
    full, lite = md["validation_esr_full"], md["validation_esr_lite"]
    return dict(epoch=int(md["epoch"]), full=full, lite=lite, mean=(full+lite)/2,
                train_full=md.get("train_esr_full"), train_lite=md.get("train_esr_lite"))


def _best_callback_state(callback, output, item):
    callback.dirpath = str(output / "checkpoints")
    if item:
        path, score = item["path"], torch.tensor(item["val"], dtype=torch.float32)
        callback.best_model_path = path
        callback.best_model_score = score
        callback.current_score = score
        callback.best_k_models = {path: score}
        callback.kth_best_model_path = path
        callback.kth_value = score
    return callback.state_dict()


def _to_torch(job, stage, spec, member, path, template):
    import pytorch_lightning as pl
    from .training import build_progress_callback, _is_film
    from .checkpoint_selection import select_candidate
    from .fast_cpu_training import Model, save
    with np.load(path, allow_pickle=False) as archive:
        state = {k: archive[k].copy() for k in archive.files}
    if "frontier" not in state:
        raise ValueError("Legacy native checkpoints have no portable best-selection state")
    epoch, step = int(state["epoch"]), int(state["step"])
    global_step = int(state.get("schedule_step", step))
    info = read_json(job / f"resume-{member}.json", {})
    if int(info.get("completed_epoch", -1)) != epoch:
        raise ValueError("Native checkpoint is not at a complete epoch")
    member_template = read_json(job / f"member-{member}" / "native-template.json", template)
    scale = float(state["normalization"]) if "normalization" in state else _normalization(job, spec, member, template)
    raw = member_template["model"]
    module = _import_payload(spec, raw)
    optimizer, schedulers = _optimizers(module)
    decode_adam(module.net, optimizer, state)
    restore_torch_clocks(optimizer, schedulers, spec["model"].get("lr_scheduler"),
                         epoch=epoch, schedule_step=global_step, step=step)
    frontier = json.loads(str(state["frontier"]))
    history = json.loads(str(state["history"])) if "history" in state else []
    if not history:
        progress = read_json(job / "progress.json", {})
        if progress.get("esr_history_member") == member:
            history = progress.get("esr_history", [])
    method, alpha = _method(spec)
    output = job / f"member-{member}"
    staged = stage / output.name
    film = _is_film(spec)
    candidates = {}
    for number in sorted({i["epoch"] for items in frontier.values() for i in items}):
        payload = read_json(output / "native-selection" / f"epoch-{number:06d}.json")
        row = _candidate_row(payload)
        if row["epoch"] != number:
            raise ValueError("Native historical checkpoint epoch mismatch")
        historical = _import_payload(spec, payload, raw_template=raw)
        candidate = _checkpoint(historical, number, 0, row, scale if spec.get("static_captures") else None)
        relative = Path("transfer-selection") / f"epoch-{number:06d}.ckpt"
        target = staged / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        from .safe_checkpoint import save_checkpoint
        save_checkpoint(candidate, target)
        candidates[number] = row
        for items in frontier.values():
            for item in items:
                if item["epoch"] == number:
                    item["path"] = str(output / relative)
    if epoch and (not history or max(row["epoch"] for row in history) != epoch):
        raise ValueError("Native checkpoint has no complete historical ESR record")
    if epoch and (not frontier["full"] or (not film and not frontier["lite"])):
        raise ValueError("Native checkpoint is missing a best candidate")
    last = _row(history, epoch) if epoch else None
    best_full = min(history, key=lambda x:x["full"]) if history else None
    best_lite = min(history, key=lambda x:x["lite"]) if history else None
    progress = build_progress_callback(job, spec, member, dict(esr_history=history))
    callback_state = dict(validation_reference="full", best_validation=best_full,
                          last_validation=last, best_lite_validation=best_lite,
                          best_esr=best_full["full"] if best_full else None,
                          best_train_esr=min((x["train_full"] for x in history if x.get("train_full") is not None),
                                              default=None),
                          esr_history=history)
    callbacks = {progress.state_key: callback_state}
    if spec.get("static_captures"):
        entries = []
        for i, size in enumerate(("lite", "full")):
            item = select_candidate(frontier[size], "validation")
            if item:
                relative = Path("size-checkpoints") / f"packed_best_submodel_{i}.ckpt"
                source = staged / Path(item["path"]).relative_to(output)
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                entries.append(dict(submodel_index=i, submodel_name=module.net.submodel_names[i],
                                    best_metric=item["val"], epoch=item["epoch"]-1, step=0,
                                    checkpoint_path=str(output / relative)))
        if entries:
            save(staged / "size-checkpoints" / "packed_best.json", {"submodels": entries})
        best = pl.callbacks.ModelCheckpoint(monitor="ESR_packed_1", save_top_k=1,
                                           filename="{epoch:04d}_{step}")
        callbacks[best.state_key] = _best_callback_state(best, output, select_candidate(frontier["full"], "validation"))
    else:
        from nam.train.parametric import _create_parametric_checkpoint_callbacks
        for callback in _create_parametric_checkpoint_callbacks(spec["learning"]):
            size = {"ESR_full":"full", "ESR_lite":"lite"}.get(callback.monitor)
            if size:
                callbacks[callback.state_key] = _best_callback_state(
                    callback, output, select_candidate(frontier[size], "validation"))
        if method != "validation":
            if film:
                frontier["lite"] = [dict(epoch=i["epoch"], val=candidates[i["epoch"]]["lite"],
                                         train=candidates[i["epoch"]].get("train_lite"), path=i["path"])
                                    for i in frontier["full"]]
            callbacks["ParametricCheckpointSelector"] = dict(kind="checkpoint_selection",
                method=method, alpha=alpha, frontier=frontier)
    checkpoint = _checkpoint(module, epoch, global_step, last, scale if spec.get("static_captures") else None)
    checkpoint.update(loops=_loops(epoch, global_step), callbacks=callbacks,
                      optimizer_states=[optimizer.state_dict()],
                      lr_schedulers=[s.state_dict() for s in schedulers])
    from .safe_checkpoint import save_checkpoint
    save_checkpoint(checkpoint, stage / path.name)
    save(stage / f"resume-{member}.json", {**info, "completed_epoch": epoch,
        "restart_epoch": epoch+1, "global_step": global_step, "adam_step": step,
        "best_esr": best_full["full"] if best_full else None})


def convert_job(job, spec, *, native):
    """Stage every member, then install candidates before resume checkpoints.

    Originals are retained outside the member directories; cloud bundles do
    not include the backup. On installation failure, roll back each replacement.
    Repeated conversion to the current format is a no-op.
    """
    job = Path(job)
    paths = sorted(job.glob("resume-*.ckpt"))
    try:
        pending = [p for p in paths if _native_file(p) != native]
    except (OSError, zipfile.BadZipFile) as error:
        raise ValueError("Cannot migrate a corrupt checkpoint") from error
    if not pending:
        return
    if spec["preferences"]["advanced_training"].get("a2_flavor", "packed") != "packed":
        raise ValueError("Native migration currently requires the Full + Lite training architecture")
    template = read_json(job / "fast-cpu-template.json", {})
    if template.get("native_recipe_version", 0) < 2:
        raise ValueError("Native migration requires the current training recipe")
    with tempfile.TemporaryDirectory(prefix=".backend-transfer-", dir=job) as directory:
        stage = Path(directory) / "new"
        stage.mkdir()
        with torch.random.fork_rng(devices=[]):
            for path in pending:
                member = int(path.stem.split("-")[1])
                try:
                    (_to_native if native else _to_torch)(job, stage, spec, member, path, template)
                except (KeyError, TypeError, IndexError, OSError, RuntimeError) as error:
                    raise ValueError(f"Cannot convert complete checkpoint for member {member+1}: {error}") from error
        backup = job / "backend-transfer-backup"
        backup.mkdir(exist_ok=True)
        generation = Path(tempfile.mkdtemp(prefix="switch-", dir=backup))
        files = sorted((p for p in stage.rglob("*") if p.is_file()),
                       key=lambda p: p.parent == stage)
        installed = []
        try:
            for source in files:
                relative = source.relative_to(stage)
                target = job / relative
                old = generation / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_file():
                    old.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, old)
                os.replace(source, target)
                installed.append((target, old))
        except BaseException:
            for target, old in reversed(installed):
                if old.is_file():
                    shutil.copy2(old, target)
                else:
                    target.unlink(missing_ok=True)
            raise
