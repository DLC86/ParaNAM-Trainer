"""Read-only, on-demand ESR analysis of the selected checkpoint."""
import json
import math
from pathlib import Path
import tempfile


def checkpoint_stamp(job, native=None):
    """Cheap polling; never read partial checkpoint files in the GUI."""
    job = Path(job)
    paths = [job / "member-0" / "model_parametric.pnam", job / "resume-0.ckpt"]
    if native is not None:
        paths = paths[:1] if native else paths[1:]
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        return str(path), stat.st_mtime_ns, stat.st_size
    return None


def evaluate_native(job, spec):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from .fast_cpu_training import Model, Audio, load_capture, read
    from .a2_flavors import flavor_for
    from .evaluation import chunk_esr_with_context
    from .chunk_signals import chunks_enabled

    selected = read(job / "member-0" / "model_parametric.pnam")
    template = read(job / "fast-cpu-template.json")
    model = Model({**template, "model": selected})
    frames = spec["preferences"]["advanced_training"]["ny"]
    audio = Audio(model, frames)
    flavor = flavor_for(spec)
    audio.active_sides = (0, 1) if flavor == "packed" else (0 if flavor == "lite" else 1,)
    params = model.payload["config"]["params"]
    rate = model.payload["sample_rate"]
    context = model.context
    result = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for split, name, exclude in (("validation", "validation", "synthetic_mute_validation_indices"),
                                      ("train_evaluation", "train", "synthetic_mute_train_indices")):
            excluded = set(spec.get("learning", {}).get(exclude, []))
            for i, raw in enumerate(spec["data"].get(split, [])):
                if i in excluded:
                    continue
                row = {**spec["data"].get("common", {}), **raw}
                if split == "train_evaluation" and chunks_enabled(spec["preferences"]):
                    row = chunk_esr_with_context(row, context + 1, rate)
                x, y, p = load_capture(Path(spec["project"]), row, params, rate, context)
                target = y[context:]
                power = np.sum(target**2, dtype=np.float64)
                if power <= 0:
                    continue
                w = model.forward(p)
                futures = [pool.submit(audio.window, w, x[pos:pos+frames+context], target[pos:pos+frames], False)
                           for pos in range(0, len(target), frames)]
                error = np.zeros(2)
                for f in futures:
                    error += f.result()
                item = dict(split=name, params=raw.get("params", {}))
                for side in audio.active_sides:
                    item[("lite", "full")[side]] = float(error[side] / power)
                result.append(item)
    return selected.get("metadata", {}).get("training", {}), result


def evaluate_torch(job, spec):
    import torch
    from copy import deepcopy
    from nam.models.parametric import HyperA2, FiLMA2
    from .a2_flavors import flavor_for
    from .training import export_saved_best
    from .evaluation import TrainEvaluator, absolute_evaluation_data
    from .chunk_signals import chunks_enabled

    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="paranam-esr-snapshot-") as directory:
        path = Path(directory) / "best.pnam"
        export_saved_best(job, path, measure_train_esr=False)
        payload = json.loads(path.read_text(encoding="utf-8"))
    config = deepcopy(spec["model"]["net"]["config"])
    config["sample_rate"] = payload["sample_rate"]
    flavor = flavor_for(spec)
    if flavor != "packed":
        config.update(sizes=[flavor], size=flavor)
        config.pop("submodels", None)
    cls = FiLMA2 if "conditioning" in config else HyperA2
    net = cls.init_from_config(config).cpu().eval()
    net.import_weights(payload["weights"])
    net.set_size(net.sizes[-1])
    rows = []
    for split, name, excluded in (("validation", "validation", "synthetic_mute_validation_indices"),
                                   ("train_evaluation", "train", "synthetic_mute_train_indices")):
        data = absolute_evaluation_data(spec)
        indices = spec.get("learning", {}).get(excluded, [])
        if not data.get(split) or len(indices) == len(data[split]):
            continue
        evaluator = TrainEvaluator(data, spec["model"], net, synthetic_indices=indices,
                                   chunked=chunks_enabled(spec["preferences"]), split=split)
        try:
            details = []
            evaluator.compute(net, torch.device("cpu"), details=details)
            rows.extend(dict(split=name, **row) for row in details)
        finally:
            evaluator.close()
    return payload.get("metadata", {}).get("training", {}), rows


def run(job, output):
    from .workspace import read_json, atomic_write_json
    from .fast_cpu_options import uses_native_training
    job = Path(job).resolve()
    try:
        spec = read_json(job / "spec.json")
        if spec.get("static_captures"):
            raise ValueError("Select a parametric training job.")
        if uses_native_training(spec["preferences"]):
            metrics, rows = evaluate_native(job, spec)
        else:
            metrics, rows = evaluate_torch(job, spec)
        for row in rows:
            for size in ("full", "lite"):
                if size in row and not math.isfinite(row[size]):
                    row.pop(size)
        atomic_write_json(Path(output), dict(ok=True, metrics=metrics, rows=rows))
        return 0
    except Exception as error:
        atomic_write_json(Path(output), dict(ok=False, error=str(error)))
        return 1
