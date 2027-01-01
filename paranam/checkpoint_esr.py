"""Read-only, on-demand ESR analysis of the selected checkpoint."""
import math
from pathlib import Path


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


def evaluate_model_rows(model, spec, *, splits=("validation", "train_evaluation")):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from .fast_cpu_training import Audio, load_capture
    from .a2_flavors import flavor_for
    from .evaluation import chunk_esr_with_context
    from .chunk_signals import chunks_enabled

    frames = spec["preferences"].get("advanced_training", {}).get("ny", 8192)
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
            if split not in splits:
                continue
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
    return result


def evaluate_native(job, spec):
    from .fast_cpu_training import read
    from .native_export_metrics import parametric_export_model, read_export_template

    selected = read(job / "member-0" / "model_parametric.pnam")
    if selected is None:
        raise ValueError("No complete native parametric checkpoint is available")
    model = parametric_export_model(selected, read_export_template(job, 0))
    return selected.get("metadata", {}).get("training", {}), evaluate_model_rows(model, spec)


def complete_native_train_esr(spec, model, scores):
    """Preserve existing metrics; evaluate missing held-out train ESR natively."""
    from .a2_flavors import flavor_for

    scores = dict(scores)
    missing = [size for size in ("full", "lite")
               if scores.get(size) is None or not math.isfinite(scores[size])]
    if not missing or not spec.get("data", {}).get("train_evaluation"):
        return scores
    rows = evaluate_model_rows(model, spec, splits=("train_evaluation",))
    flavor = flavor_for(spec)
    for size in missing:
        source = size if flavor == "packed" else flavor
        values = [row[source] for row in rows
                  if source in row and math.isfinite(row[source])]
        if values:
            scores[size] = sum(values) / len(values)
    return scores


def run(job, output):
    from .workspace import read_json, atomic_write_json
    from .fast_cpu_options import uses_native_training
    job = Path(job).resolve()
    try:
        spec = read_json(job / "spec.json")
        if spec.get("static_captures"):
            raise ValueError("Select a parametric training job.")
        if not uses_native_training(spec["preferences"]):
            raise ValueError("Checkpoint ESR requires a native training device.")
        metrics, rows = evaluate_native(job, spec)
        for row in rows:
            for size in ("full", "lite"):
                if size in row and not math.isfinite(row[size]):
                    row.pop(size)
        atomic_write_json(Path(output), dict(ok=True, metrics=metrics, rows=rows))
        return 0
    except Exception as error:
        atomic_write_json(Path(output), dict(ok=False, error=str(error)))
        return 1
