"""Fast CPU training worker. Both audio branches and their controls train without torch."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import time

from filelock import FileLock
import numpy as np
import soundfile as sf

from .fast_cpu_model import Conditioner, FilmBranch, HyperBranch, Kernel
from .model_names import model_basename


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            writer(stream)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save(path, data):
    atomic(path, lambda stream: stream.write(json.dumps(data, allow_nan=False).encode()))


class Model:
    def __init__(self, template):
        self.payload = copy.deepcopy(template["model"])
        self.children = self.payload["config"]["submodels"]
        self.static = self.payload["architecture"] == "SlimmableContainer"
        self.film = bool(template["layout"])
        self.bases, self.scales, self.groups, self.branches = [], [], [], []
        packed = np.asarray(self.payload["weights"], np.float32)
        for i, sub in enumerate(self.children):
            if self.static:
                flat = np.asarray(sub["model"]["weights"], np.float32)
                count = len(flat)
            else:
                start = sub["weight_offset"]
                flat = packed[start:start + sub["weight_count"]]
                count = sub["base_weight_count"]
            base = flat[:count-1].copy()
            self.scales.append(float(flat[count-1]))
            self.bases.append(base)
            if self.film and i == 0:
                continue
            group = [base]
            if not self.static:
                shapes = template["shapes"][0 if self.film else i]
                net = Conditioner(flat[count:].copy(), shapes)
                branch = (FilmBranch(base, net, template["layout"]) if self.film else
                          HyperBranch(base, net, sub["config"]["hypernet"]["delta_map"]))
                self.branches.append(branch)
                group.extend(net.params)
            self.groups.append(group)
        self.params = [v for group in self.groups for v in group]

    def forward(self, p):
        if self.static:
            return self.bases
        if self.film:
            return self.branches[0].forward(p)
        return [branch.forward(p) for branch in self.branches]

    def backward(self, gradients):
        if self.static:
            return gradients
        if self.film:
            return self.branches[0].backward(*gradients)
        return [g for branch, grad in zip(self.branches, gradients)
                for g in branch.backward(grad)]

    def export(self):
        payload = copy.deepcopy(self.payload)
        if self.static:
            for sub, base in zip(payload["config"]["submodels"], self.bases):
                sub["model"]["weights"][:-1] = base.tolist()
            return payload
        chunks = []
        for i, c in enumerate((3, 8)):
            branch = self.branches[0 if self.film else i]
            base = branch.base[branch.lite] if self.film and i == 0 else branch.base
            net = branch.net
            state = list(net.params)
            anchor = net.anchor
            if self.film and i == 0:
                w, b = state[-2:]
                state[-2:] = [w.reshape(23, 8, 2, -1)[:, :c], b.reshape(23, 8, 2)[:, :c]]
                anchor = anchor.reshape(23, 8, 2)[:, :c]
            chunks.extend([base, np.array([self.scales[i]], np.float32), *state, anchor])
        payload["weights"] = np.concatenate([v.ravel() for v in chunks]).tolist()
        return payload


def controls(row, specs):
    values = []
    for spec in specs:
        raw = row["params"][spec["name"]]
        if spec.get("type") == "switch":
            n = len(spec.get("options") or spec["enum_names"])
            if int(raw) != raw or not 0 <= raw < n:
                raise ValueError(f"Invalid switch index {raw}")
            values.extend(float(i == raw) for i in range(n))
        else:
            v = (raw - spec["min"]) / (spec["max"] - spec["min"])
            values.append(v if spec.get("normalization") == "min_max_unit" else 2*v-1)
    return np.asarray(values, np.float32)


def load_capture(root, row, specs, rate):
    x, xr = sf.read(root / row["x_path"], dtype="float32")
    y, yr = sf.read(root / row["y_path"], dtype="float32")
    if xr != rate or yr != rate or x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Fast CPU requires matching mono capture files at the project sample rate")
    def sample(key):
        val = row.get(key + "_seconds")
        return None if val is None else round(rate*val)
    mark = slice(sample("start"), sample("stop"))
    x, y = x[mark], y[mark]
    delay = row.get("delay", 0) or 0
    if int(delay) != delay:
        raise ValueError("Fast CPU requires captures with fractional alignment already applied")
    d = int(delay)
    if d > 0:
        x, y = x[:-d], y[d:]
    elif d < 0:
        x, y = x[-d:], y[:d]
    if len(x) <= 6346 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Capture is too short or contains nonfinite samples")
    if row.get("require_unclipped_raw_output") and np.max(np.abs(y)) >= 1:
        raise ValueError("Output clipped before calibration compensation")
    return (x * 10**(row.get("input_gain", 0)/20), y * row.get("y_scale", 1.0),
            controls(row, specs))


class Audio:
    def __init__(self, model, frames):
        self.model = model
        self.frames = frames
        self.local = threading.local()

    def window(self, weights, x, target, train):
        size = len(target)
        cache = getattr(self.local, "kernels", None)
        if cache is None:
            self.local.kernels = cache = {}
        # Bound memory when the last validation window has a different length.
        if size not in cache:
            if len(cache) >= 2:
                cache.pop(next(n for n in cache if n != self.frames))
            cache[size] = [Kernel(c, size, scale) for c, scale in zip((3, 8), self.model.scales)]
        result = []
        for k, w in zip(cache[size], weights):
            diff = k.forward(w, x) - target
            result.append(k.backward(diff * (2/size)) if train else float(np.sum(diff**2, dtype=np.float64)))
        return result


def optimize(params, gradients, moments, step, rates):
    for w, g, (m, v), lr in zip(params, gradients, moments, rates):
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite native training gradient")
        m *= 0.9
        m += 0.1*g
        v *= 0.999
        v += 0.001*g*g
        w -= (lr / (1-0.9**step))*m / (np.sqrt(v/(1-0.999**step)) + 1e-8)


def run(job):
    spec = read(job / "spec.json")
    project = Path(spec["project"])
    with FileLock(str(project / "training" / "worker.lock"), timeout=0):
        return _run(job, spec, project)


def _run(job, spec, project):
    template = read(job / "fast-cpu-template.json")
    progress = read(job / "progress.json", {})
    start = time.monotonic() - progress.get("elapsed", 0)
    def progress_write(**changes):
        progress.update(changes, elapsed=time.monotonic()-start)
        save(job / "progress.json", progress)
    def interrupted():
        request = read(job / "export-request.json", {})
        if request and request["id"] != read(job / "export-result.json", {}).get("id"):
            member = progress.get("member", 0)
            path = job / f"member-{member}" / ("model.nam" if spec.get("static_captures") else "model_parametric.pnam")
            if path.exists():
                try:
                    save(Path(request["path"]), read(path))
                    result = dict(id=request["id"], ok=True, path=request["path"])
                except (OSError, ValueError) as error:
                    result = dict(id=request["id"], ok=False, error=str(error))
                save(job / "export-result.json", result)
        action = read(job / "command.json", {}).get("action")
        if action in ("stop", "pause"):
            progress_write(status="paused" if action == "pause" else "stopped", eta=None)
            return True
        return False
    prefs = spec["preferences"]
    frames = prefs["advanced_training"]["ny"]
    batch = prefs["batch_size"]
    members = spec.get("static_captures") or [None]
    completed = list(progress.get("completed_members", []))
    for member, capture in enumerate(members):
        model = Model(template)
        audio = Audio(model, frames)
        params = model.payload["config"].get("params", [])
        splits = {}
        for split in ("train", "validation", "train_evaluation"):
            rows = spec["data"][split]
            if capture:
                paths = template["capture_paths"][capture["id"]]
                rows = [r for r in rows if r["y_path"] in paths]
            splits[split] = [load_capture(project, {**spec["data"].get("common", {}), **r},
                                         params, model.payload["sample_rate"]) for r in rows]
            if not rows:
                raise ValueError(f"No {split} captures for this model")
        normalization = 1.0
        if capture:
            target = splits["train"][0][1]
            rms = float(np.sqrt(np.mean(target**2, dtype=np.float64)))
            if rms == 0:
                raise ValueError("The static training capture is silent")
            normalization = 10**(-18/20) / rms
            for split, rows in splits.items():
                splits[split] = [(x, y*normalization, p) for x, y, p in rows]
        train = splits["train"]
        chunks = [[(i, offset) for offset in range(0, len(x)-6346-frames+1, frames)]
                  for i, (x, _, _) in enumerate(train)]
        if not any(chunks):
            raise ValueError("No complete Fast CPU window. Reduce NY or provide longer audio.")
        moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
        checkpoint = job / f"resume-{member}.ckpt"
        epoch = step = 0
        best = float("inf")
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as state:
                epoch, step, best = int(state["epoch"]), int(state["step"]), float(state["best"])
                for i, (p, (m, v)) in enumerate(zip(model.params, moments)):
                    p[:], m[:], v[:] = state[f"w{i}"], state[f"m{i}"], state[f"v{i}"]
        rates = [prefs["advanced_training"]["learning_rate"] if i == 0 else
                 prefs["advanced_training"]["hypernetwork_learning_rate"]
                 for group in model.groups for i in range(len(group))]
        workers = min(8, batch, os.cpu_count() or 1)
        def epoch_limit():
            return read(job / "epoch-target.json", {}).get("epochs", prefs["epochs"])
        best_path = job / f"member-{member}" / ("model.nam" if capture else "model_parametric.pnam")
        with ThreadPoolExecutor(workers) as pool:
            while epoch < epoch_limit():
                rng = np.random.default_rng(938 + member + epoch*1009)
                batches = []
                for windows in chunks:
                    rng.shuffle(windows)
                    batches.extend(windows[j:j+batch] for j in range(0, len(windows), batch))
                rng.shuffle(batches)
                progress_write(status="running", member=member, epoch=epoch, device_name="Fast CPU (Mike Oliphant)")
                for windows in batches:
                    if interrupted():
                        return
                    x, y, p = train[windows[0][0]]
                    weights = model.forward(p)
                    def window(item):
                        pos = item[1]
                        return audio.window(weights, x[pos:pos+frames+6346], y[pos+6346:pos+6346+frames], True)
                    grads = list(pool.map(window, windows))
                    gradients = model.backward([np.mean(side, axis=0) for side in zip(*grads)])
                    step += 1
                    optimize(model.params, gradients, moments, step, rates)
                metrics = {}
                for split in ("validation", "train_evaluation"):
                    scores = []
                    for x, y, p in splits[split]:
                        target = y[6346:]
                        power = np.sum(target**2, dtype=np.float64)
                        if power == 0:
                            continue
                        w = model.forward(p)
                        error = np.zeros(2)
                        for pos in range(0, len(target), frames):
                            if interrupted():
                                return
                            error += audio.window(w, x[pos:pos+frames+6346], target[pos:pos+frames], False)
                        scores.append(error/power)
                    if not scores:
                        raise ValueError("Validation requires non-silent audio")
                    metrics[split] = np.mean(scores, axis=0).tolist()
                epoch += 1
                lite, full = metrics["validation"]
                tl, tf = metrics["train_evaluation"]
                record = dict(epoch=epoch, full=full, lite=lite, mean=(lite+full)/2, train_full=tf, train_lite=tl)
                if full < best:
                    best = full
                    payload = model.export()
                    current = read(job / "spec.json", spec)
                    payload["metadata"].update(current["model"].get("metadata", {}))
                    if capture:
                        capture = current["static_captures"][member]
                        for sub in payload["config"]["submodels"]:
                            weights = sub["model"]["weights"]
                            weights[-1] /= normalization
                            sub["model"]["config"]["head_scale"] = weights[-1]
                        for m in [payload, *[s["model"] for s in payload["config"]["submodels"]]]:
                            m["metadata"].update(capture.get("metadata", {}), name=capture["name"])
                    payload["metadata"]["training"] = dict(backend="Fast CPU (Mike Oliphant)", optimizer="Adam",
                        waveform_loss="mse", validation_reference="full", validation_esr=full,
                        validation_esr_full=full, validation_esr_lite=lite, epoch=epoch)
                    save(best_path, payload)
                state = dict(epoch=epoch, step=step, best=best)
                for i, (p, (m, v)) in enumerate(zip(model.params, moments)):
                    state.update({f"w{i}":p, f"m{i}":m, f"v{i}":v})
                atomic(checkpoint, lambda stream: np.savez(stream, **state))
                save(job / f"resume-{member}.json", dict(completed_epoch=epoch, best_esr=best))
                history = progress.get("esr_history", []) if progress.get("esr_history_member") == member else []
                history = [r for r in history if r["epoch"] < epoch] + [record]
                progress_write(epoch=epoch, completed_epoch=epoch, best_esr=best, best_train_esr=min(r["train_full"] for r in history),
                               esr_history=history, esr_history_member=member, resume_available=True)
        model_file = read(best_path)
        name = model_file["metadata"].get("name") or "ParaNAM"
        root = Path(spec.get("models_directory") or project / "models" / job.name)
        target = root / (model_basename(name, "ParaNAM") + best_path.suffix)
        exports = progress.get("exports", [])
        if str(target) in exports[:member] and capture:
            target = root / capture["id"] / target.name
        save(target, model_file)
        if member not in completed:
            completed.append(member)
        progress_write(completed_members=completed, export=str(target), exports=exports[:member]+[str(target)]+exports[member+1:])
    progress_write(status="completed", eta=0, message="Fast CPU training completed")
