"""Go on with Bolt from a training that an earlier engine started.

The checkpoints of the earlier engines are resume-0.ckpt, resume-1.ckpt... (one for each static capture). Each one becomes
the pnam-resume.bin of its Bolt folder, in the format of docs/checkpoint.md in Bolt. It happens once, when the training
starts again; the original files are kept in before-bolt.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np

ORIGINALS = "before-bolt"
FORMAT = 0x32304D414E50
SELECTION = 0x524553454E4152
METHODS = ("validation", "tolerance", "combined")
START_AGAIN = "Its files are kept. To train these captures with Bolt from the beginning, use Retrain."


def pending(job):
    """The members whose old checkpoint is still to be converted."""
    return sorted(int(path.stem.split("-")[1]) for path in Path(job).glob("resume-*.ckpt"))


def only_old_engine(spec):
    """Trainings that Bolt has no module for yet: they go on with the engine that started them."""
    net = spec.get("model", {}).get("net", {})
    return bool(net.get("config", {}).get("trainable_ir_taps") and not spec.get("static_captures"))


def member_template(job, member):
    """The frozen model of a member: a checkpoint that came from PyTorch has its own, with its own fixed values."""
    from .workspace import read_json
    own = Path(job) / f"member-{member}" / "native-template.json"
    return read_json(own if own.is_file() else Path(job) / "fast-cpu-template.json")


def _floats(values):
    values = np.asarray(values, "<f4").ravel()
    return struct.pack("<Q", values.size) + values.tobytes()


def _is_film(template):
    return bool(template.get("layout")) and all(sub.get("architecture") == "FiLMA2"
        for sub in template["model"]["config"]["submodels"])


def _shapes(template):
    """The shapes of the trained arrays of Lite, then of Full."""
    model = template["model"]
    if _is_film(template):
        full = model["config"]["submodels"][1]
        return [[(full["base_weight_count"] - 1,), *map(tuple, template["shapes"][0])], []]
    if model["architecture"] == "SlimmableContainer":
        from .trainable_ir import split_nam
        result = []
        for sub in model["config"]["submodels"]:
            wave, ir = split_nam(sub["model"])
            result.append([(len(wave["weights"]) - 1 + (len(ir["weights"]) - 1 if ir else 0),)])
        return result
    return [[(sub["base_weight_count"] - 1,), *map(tuple, shapes)]
            for sub, shapes in zip(model["config"]["submodels"], template["shapes"], strict=True)]


def _weights(model, template, side):
    """The weights of a width as Bolt keeps them, with its loudness and gain."""
    sub = model["config"]["submodels"][side]
    frozen = template["model"]["config"]["submodels"][side]
    if model["architecture"] == "SlimmableContainer":
        # The last value of an exported static model contains the level of its capture; Bolt wants the one of the template.
        from .trainable_ir import split_nam
        wave, ir = split_nam(sub["model"])
        frozen_wave, frozen_ir = split_nam(frozen["model"])
        if bool(ir) != bool(frozen_ir) or (ir and (len(ir["weights"]) != len(frozen_ir["weights"]) or ir["weights"][0] != 1.0)):
            raise ValueError("the saved best model has another trainable IR")
        if len(wave["weights"]) != len(frozen_wave["weights"]):
            raise ValueError("the saved best model has another WaveNet")
        weights = [*wave["weights"][:-1], *(ir["weights"][1:] if ir else []), frozen_wave["weights"][-1]]
        expected = len(frozen_wave["weights"]) + (len(frozen_ir["weights"]) - 1 if frozen_ir else 0)
        metadata = sub["model"].get("metadata") or {}
    else:
        weights = model["weights"][sub["weight_offset"]:sub["weight_offset"] + sub["weight_count"]]
        metadata = sub.get("metadata") or model["metadata"]
    if model["architecture"] != template["model"]["architecture"] or len(weights) != (
            expected if "model" in frozen else frozen["weight_count"]):
        raise ValueError("the saved best model is of another network")
    loudness, gain = metadata.get("loudness"), metadata.get("gain")
    return weights, -math.inf if loudness is None else loudness, 0. if gain is None else gain


def _candidates(state, folder, best_model, side):
    """The epochs that can still be chosen as the best: (epoch, ESR, training ESR, model). Those without a model are lost."""
    from .workspace import read_json
    size = ("lite", "full")[side]
    current = read_json(best_model, None) if best_model.is_file() else None
    training = (current or {}).get("metadata", {}).get("training", {})
    epoch = training.get("epoch_" + size, training.get("epoch"))
    entries = json.loads(str(state["frontier"]))[size] if "frontier" in state else []
    if "frontier" not in state and epoch:  # before the choice of the best model had more methods
        entries = [dict(epoch=epoch, val=float(state["lite_best" if side == 0 and "lite_best" in state else "best"]), train=None)]
    found = []
    for entry in entries:
        saved = folder / "native-selection" / f"epoch-{entry['epoch']:06d}.json"
        model = read_json(saved, None) if saved.is_file() else current if entry["epoch"] == epoch else None
        if model is None:
            print(f"Old checkpoint: the model of epoch {entry['epoch']} ({size}) is missing", flush=True)
        else:
            found.append((entry, model))
    return found


def encode(state, template, folder, best_model, flavor="packed", method="validation", alpha=.75):
    """The bytes of pnam-resume.bin from an open checkpoint of the earlier engines."""
    from .checkpoint_selection import select_candidate
    shapes = _shapes(template)
    shared = _is_film(template)
    names = [name for name in state if name[0] == "w" and name[1:].isdigit()]
    if len(names) != sum(map(len, shapes)):
        raise ValueError("the network of the checkpoint is not that of the job")
    step = int(state["step"])
    parts = [struct.pack("<6Q", FORMAT, 0, 0, int(state["epoch"]),
                         int(state["schedule_step"]) if "schedule_step" in state else step, step)]
    moments, selection, index, known = [], [], 0, False
    shared_found = _candidates(state, folder, best_model, 1) if shared else []
    shared_choice = select_candidate([entry for entry, _ in shared_found], method, alpha)
    if shared:
        for i, shape in enumerate(shapes[0]):
            arrays = [np.asarray(state[f"{kind}{i}"]) for kind in "wmv"]
            if any(array.shape != shape or not np.isfinite(array).all() for array in arrays):
                raise ValueError(f"the values of w{i} are not those of the shared FiLM network")
            parts.append(_floats(arrays[0]))
            moments += map(_floats, arrays[1:])
        shapes = [[], []]
    for side, size in enumerate(("lite", "full")):
        active = flavor in ("packed", size)
        for shape in shapes[side]:
            arrays = [np.asarray(state[f"{kind}{index}"]) for kind in "wmv"]
            if any(array.shape != shape or not np.isfinite(array).all() for array in arrays):
                raise ValueError(f"the values of w{index} are not those of the network of the job")
            parts.append(_floats(arrays[0]))
            if active:
                moments += map(_floats, arrays[1:])
            index += 1
        if shared and active:
            # FiLM has one joint best epoch. The previous native engine only
            # stores the Full frontier; the matching Lite metrics live in the model.
            found = []
            for entry, model in shared_found:
                training = model.get("metadata", {}).get("training", {})
                val = training.get("validation_esr_" + size, entry["val"] if side else None)
                train = training.get("train_esr_" + size, entry["train"] if side else None)
                if val is None or not math.isfinite(float(val)):
                    raise ValueError("the saved FiLM model lacks its per-width ESR")
                found.append((dict(epoch=entry["epoch"], val=float(val), train=train), model))
            chosen = next((entry for entry, _ in found if shared_choice and entry["epoch"] == shared_choice["epoch"]), None)
        else:
            found = _candidates(state, folder, best_model, side) if active else []
            chosen = select_candidate([entry for entry, _ in found], method, alpha)
        if chosen is None:  # nothing validated yet, or a width that is not trained
            parts.append(struct.pack("<dQdd", math.inf, 0, -math.inf, 0) + _floats([]))
            selection.append(struct.pack("<ddQ", math.nan, math.inf, 0))
            continue
        encoded = {}
        for entry, model in found:
            weights, loudness, gain = _weights(model, template, side)
            encoded[entry["epoch"]] = struct.pack("<Qdd", entry["epoch"], loudness, gain) + _floats(weights)
        parts.append(struct.pack("<d", chosen["val"]) + encoded[chosen["epoch"]])
        lowest = float(state["lite_best" if side == 0 and "lite_best" in state else "best"])
        measured = lambda entry: math.nan if entry["train"] is None else entry["train"]
        candidates = [] if method == "validation" else found  # there the best model is the only one
        selection.append(struct.pack("<ddQ", measured(chosen), lowest, len(candidates)) + b"".join(
            struct.pack("<dd", entry["val"], measured(entry)) + encoded[entry["epoch"]] for entry, _ in candidates))
        known = known or chosen["train"] is not None
    parts += moments
    if known or method != "validation":
        parts += [struct.pack("<QQd", SELECTION, METHODS.index(method), alpha), *selection]
    return b"".join(parts)


def _keep(job, path, *, move=False):
    target = job / ORIGINALS / path.relative_to(job)
    target.parent.mkdir(parents=True, exist_ok=True)
    if move:
        path.replace(target)
    elif path.is_file():
        shutil.copy2(path, target)


def convert(job, spec, executable, project):
    """Convert every old checkpoint of the job. Returns the spec, which importing a cloud checkpoint can change."""
    from .a2_flavors import flavor_for
    from .bolt_training import CHECKPOINT, check, static_part
    from .checkpoint_format import native_file
    from .fast_cpu_training import atomic, save
    from .recovery import ensure_resume_checkpoint
    from .workspace import read_json

    job = Path(job)
    if spec.get("restore_colab_checkpoint"):
        from .device_transfer import restore_colab_checkpoint
        restore_colab_checkpoint(job, spec)
        spec = read_json(job / "spec.json")
    # Translate before the P9 check (also after restoring a cloud checkpoint).
    from .bolt_segment_esr import for_bolt
    translated = for_bolt(spec)
    if translated is not spec:
        save(job / "spec.json", translated)
        spec = translated
    # Freeze the module before Bolt checks the job, including after cloud restore.
    net = spec["model"]["net"]
    if str(net.get("name", "")).startswith("FiLM") or "conditioning" in net.get("config", {}):
        modules = spec["learning"].setdefault("bolt_modules", {})
        if modules.get("film", {}) != {}:
            raise ValueError("FiLMA2 takes its conditioner topology from the frozen model")
        modules["film"] = {}
        save(job / "spec.json", spec)
    if not any(job.glob("resume-*.ckpt*")):
        return spec
    ensure_resume_checkpoint(job, lock_held=True)
    static = bool(spec.get("static_captures"))
    options = spec["preferences"].get("advanced_training", {})
    method = "validation" if static else options.get("checkpoint_method", "validation")
    try:
        if any(not native_file(job / f"resume-{member}.ckpt") for member in pending(job)):
            from .native_transfer import convert_job  # from PyTorch to the format of the engine before Bolt
            convert_job(job, spec, native=True)
        ready = []
        for member in pending(job):
            folder = static_part(job, spec, member) if static else job
            if (folder / CHECKPOINT).is_file():  # interrupted after writing it
                continue
            if problem := check(executable, folder, project):
                raise ValueError(problem)
            best = job / f"member-{member}" / ("model.nam" if static else "model_parametric.pnam")
            with np.load(job / f"resume-{member}.ckpt", allow_pickle=False) as archive:
                state = {name: archive[name] for name in archive.files}
            template = member_template(job, member)
            ready.append((member, folder, best, template, state, encode(
                state, template, best.parent, best, flavor_for(spec), method, options.get("checkpoint_alpha", .75))))
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f"This training cannot go on with Bolt: {error}. {START_AGAIN}") from error
    for member, folder, best, template, state, data in ready:
        history = json.loads(str(state["history"])) if "history" in state else None
        epoch = int(state["epoch"])
        if static:
            if best.is_file():
                (folder / "member-0").mkdir(parents=True, exist_ok=True)
                shutil.copy2(best, folder / "member-0" / best.name)
            progress = dict(status="paused", completed_epoch=epoch)
        else:
            _keep(job, best)
            _keep(job, job / "fast-cpu-template.json")
            save(job / "fast-cpu-template.json", template)
            progress = read_json(job / "progress.json", {}, worker_lock_held=True)
        if history is not None:
            progress["esr_history"] = history
        if math.isfinite(float(state["best"])):
            progress["best_esr"] = float(state["best"])
        save(folder / "progress.json", progress)
        saved = read_json(job / f"resume-{member}.json", {})
        save(folder / "resume-0.json", {"completed_epoch": epoch, "restart_epoch": epoch + 1, **saved})
        atomic(folder / CHECKPOINT, lambda stream, data=data: stream.write(data))
        print(f"Old checkpoint converted for Bolt: member {member + 1}, {epoch} epochs done; the original is in {ORIGINALS}", flush=True)
    for path in sorted(job.glob("resume-*.ckpt*")):
        _keep(job, path, move=True)
    return spec
