"""Deterministic, offline raw-output stress tests using the Compare native DSP."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.stats import qmc

SEED = 42
SAMPLES = 4096
MODES = {"Quick": (8, 4), "Standard": (128, 16), "Thorough": (256, 64)}
FREQUENCY_FRACTIONS = (100/48000, 1000/48000, 5000/48000, 10000/48000,
                       16000/48000, 18000/48000, 19500/48000, 20500/48000,
                       21000/48000, 21500/48000, 22000/48000, 22250/48000,
                       22500/48000, 22750/48000, 23000/48000, 23500/48000, 23900/48000)


def control_points(controls, mode, volume_name=None):
    """Bounded corners + default/centre + deterministic Sobol interior points."""
    limit, interior = MODES[mode]
    if not controls:
        return [()], 1
    choices, defaults, middle = [], [], []
    for c in controls:
        lo, hi = float(c["min"]), float(c["max"])
        default = float(c["default"])
        positions = c.get("position_values") or (
            list(range(int(lo), int(hi) + 1)) if c.get("positions") else []
        )
        values = tuple(float(v) for v in positions) if positions else (lo, hi)
        if not all(math.isfinite(v) and lo <= v <= hi for v in (*values, default)):
            raise ValueError("Invalid control range/default")
        if c["name"] == volume_name:
            # Do not let a muted linear volume hide neural instability.
            values = (hi,)
        choices.append(values)
        defaults.append(default)
        middle.append(values[len(values)//2] if positions or len(values) == 1 else (lo + hi)/2)
    count = math.prod(map(len, choices))
    points = {}
    def add(values):
        key = tuple(float(v) for v in values)
        points[key] = None
    if count <= limit:
        for point in itertools.product(*choices):
            add(point)
    else:
        rng = random.Random(SEED)
        indexes = {0, count - 1}
        while len(indexes) < limit:
            indexes.add(rng.randrange(count))
        for index in sorted(indexes):
            point = []
            for values in reversed(choices):
                index, offset = divmod(index, len(values))
                point.append(values[offset])
            add(reversed(point))
    add(defaults)
    add(middle)
    # Include every switch option when possible, even when the corner grid is capped.
    for i, (c, values) in enumerate(zip(controls, choices)):
        if c.get("positions") or c.get("position_values"):
            for value in values:
                point = list(middle)
                point[i] = value
                add(point)
    samples = qmc.Sobol(d=len(controls), scramble=True, seed=SEED).random_base2(
        int(math.log2(interior))
    )
    for row in samples:
        point = []
        for u, c, values in zip(row, controls, choices):
            if len(values) == 1 or c.get("positions") or c.get("position_values"):
                point.append(values[min(int(u * len(values)), len(values) - 1)])
            else:
                point.append(float(c["min"]) + float(u) * (float(c["max"]) - float(c["min"])))
        add(point)
    return list(points), count


def receptive_field(config):
    """Finite convolution history when the exported config describes it."""
    if not isinstance(config, dict):
        return None
    if "receptive_field" in config:
        n = config["receptive_field"]
        return int(n) if isinstance(n, (int, float)) and 1 <= n <= 1000000 else None
    if "base_config" in config:
        return receptive_field(config["base_config"])
    layers = config.get("layers")
    if not isinstance(layers, list) or not layers:
        return None
    history = 0
    for layer in layers:
        if not isinstance(layer, dict) or not layer.get("dilations"):
            return None
        dilations = layer["dilations"]
        kernels = layer.get("kernel_sizes", layer.get("kernel_size"))
        if isinstance(kernels, int):
            kernels = [kernels] * len(dilations)
        if not isinstance(kernels, list) or len(kernels) != len(dilations):
            return None
        history += sum((int(k) - 1) * int(d) for k, d in zip(kernels, dilations))
        history += int((layer.get("head") or {}).get("kernel_size", 1)) - 1
    if not 0 <= history < 1000000:
        raise ValueError("Invalid/unsupported model receptive field")
    return history + 1


def model_history(document):
    config = document.get("config", {})
    children = config.get("submodels", [])
    if children:
        fields = [model_history(c.get("model", c)) for c in children]
        return max(fields) if fields and all(f is not None for f in fields) else None
    return receptive_field(config)


def signal_specs(rate, mode):
    def spec(kind, level=0, frequency=None):
        return dict(kind=kind, level_dbfs=level, frequency_hz=frequency)
    base = [spec("White noise"), spec("White noise 2"), spec("White noise", -6),
            spec("Gaussian noise"), spec("Guitar-band noise"), spec("High-band noise"),
            spec("Sine", frequency=rate * 22250/48000),
            spec("Sine", frequency=rate * 23000/48000),
            spec("Impulse"), spec("Silence", None)]
    if mode == "Quick":
        return [base[i] for i in (0, 2, 4, 5, 6, 8, 9)]
    result = base + [spec("Sine", frequency=rate*f) for f in FREQUENCY_FRACTIONS
                     if f not in (22250/48000, 23000/48000)]
    if mode == "Thorough":
        result += [spec(kind, level) for kind in ("White noise", "Guitar-band noise",
                    "High-band noise", "Multitone") for level in (-30, -18, -12, -6, 0)]
        result += [spec("Negative impulse"), spec("DC"), spec("DC", -18)]
        result += [spec("Sine", level, rate*f) for f in (1000/48000, 22250/48000)
                   for level in (-18, -6)]
    return list({tuple(s.items()): s for s in result}.values())


def make_signal(spec, rate, history, samples=SAMPLES):
    n = history + samples
    t = np.arange(n, dtype=np.float64) / rate
    rng = np.random.default_rng(SEED + (1 if spec["kind"] == "White noise 2" else 0))
    kind, level = spec["kind"], spec["level_dbfs"]
    if kind == "Silence":
        return np.zeros(n, dtype=np.float32)
    if kind.startswith("White noise"):
        x = rng.uniform(-1, 1, n)
    elif kind == "Gaussian noise":
        x = rng.normal(size=n)
    elif kind in ("Guitar-band noise", "High-band noise"):
        x = rng.normal(size=n)
        f = np.fft.rfftfreq(n, 1/rate)
        lo, hi = (80, min(5000, rate*.49)) if kind == "Guitar-band noise" else (rate*20000/48000, rate*23900/48000)
        spectrum = np.fft.rfft(x)
        spectrum[(f < lo) | (f > hi)] = 0
        x = np.fft.irfft(spectrum, n=n)
    elif kind == "Sine":
        x = np.sin(2*np.pi*spec["frequency_hz"]*t)
    elif kind == "Multitone":
        x = sum(np.sin(2*np.pi*f*t + i*.73) for i, f in enumerate(
            (rate*.003, rate*.017, rate*.061, rate*.173, rate*.461)))
    elif kind in ("Impulse", "Negative impulse"):
        x = np.zeros(n)
        x[history] = -1 if kind == "Negative impulse" else 1
    elif kind == "DC":
        x = np.ones(n)
    else:
        raise ValueError("Unknown stress signal")
    peak = float(np.max(np.abs(x)))
    if peak:
        x = x / peak * 10**(level/20)
    return x.astype(np.float32)


def db(value):
    return float(20*math.log10(max(float(value), 1e-15)))


def measure(output, warning=6.0, severe=20.0, nonfinite=0):
    y = np.asarray(output, dtype=np.float64)
    nonfinite += int(np.count_nonzero(~np.isfinite(y)))
    finite = y[np.isfinite(y)]
    peak = db(np.max(np.abs(finite))) if len(finite) else None
    rms = db(np.sqrt(np.mean(finite**2))) if len(finite) else None
    status = ("Numerical failure" if nonfinite else "Severe instability" if peak > severe
              else "Potential instability" if peak > warning else "High output level" if peak > 0 else "Normal")
    return dict(peak_dbfs=peak, rms_dbfs=rms, nonfinite_samples=nonfinite, status=status)


def _severity(record):
    return (bool(record["nonfinite_samples"]),
            record["peak_dbfs"] if record["peak_dbfs"] is not None else -300)


def _waveform(values):
    return [float(v) if math.isfinite(float(v)) else None for v in values]


def _weight_stats(document, label, points, controls):
    """HyperWaveNet packed export diagnostics; never guess unknown layouts."""
    config = document.get("config", {})
    node = next((c for c in config.get("submodels", [])
                 if str(c.get("name", "")).lower() == label.lower()), document)
    try:
        if node is document:
            weights = np.asarray(document["weights"], dtype=np.float32)
        else:
            offset, count = int(node["weight_offset"]), int(node["weight_count"])
            weights = np.asarray(document["weights"][offset:offset+count], dtype=np.float32)
        if not len(weights) or not np.isfinite(weights).all():
            return {}
        result = dict(exported_weight_rms=float(np.sqrt(np.mean(weights.astype(np.float64)**2))),
                      exported_weight_max=float(np.max(np.abs(weights))))
        c = node["config"]
        h = c["hypernet"]
        n = int(node["base_weight_count"])
        mapping = h["delta_map"]
        params = c["params"]
        # The diagnostic handles the known one-hidden-layer continuous HyperA2 layout.
        if len(h["hidden_sizes"]) != 1 or not all(p.get("type", "continuous") == "continuous" for p in params):
            return result
        hidden = int(h["hidden_sizes"][0])
        inputs = len(params)
        width = sum(int(t["numel"]) if t["mode"] == "full" else
                    int(t["rank"])*(int(t["out_features"])+int(t["rest_features"])) for t in mapping)
        if n <= 0 or len(weights) != n+hidden*inputs+hidden+width*hidden+2*width:
            return result
        base = weights[:n]
        tail = weights[n:]
        i = hidden*inputs
        w1 = tail[:i].reshape(hidden, inputs)
        b1 = tail[i:i+hidden]
        i += hidden
        w2 = tail[i:i+width*hidden].reshape(width, hidden)
        i += width*hidden
        b2, anchor = tail[i:i+width], tail[i+width:]
        indexes = [next(i for i, v in enumerate(controls) if v["name"] == p["name"]) for p in params]
        ps = np.asarray([[2*(row[j]-p["min"])/(p["max"]-p["min"])-1
                          for j,p in zip(indexes,params)] for row in points], np.float32)
        act = h.get("activation")
        if isinstance(act, dict):
            slope = float(act.get("negative_slope", .01))
            act = act.get("name", act.get("type"))
        else:
            slope = .01
        if act not in ("LeakyReLU", "ReLU", "Tanh"):
            return result
        # Bound temporary matrices independently of the number of control
        # points. Diagnostics must not exhaust memory after the audio tests.
        batch = max(1, min(16, 2000000 // max(1, n + width)))
        max_delta_rms = max_effective_weight = 0.0
        for start in range(0, len(ps), batch):
            z = ps[start:start+batch] @ w1.T + b1
            if act == "LeakyReLU":
                z = np.maximum(z, z*slope)
            elif act == "ReLU":
                z = np.maximum(z, 0)
            else:
                z = np.tanh(z)
            flat = z @ w2.T + b2
            delta = np.zeros((len(z), n), np.float32)
            k = 0
            for t in mapping:
                numel, off = int(t["numel"]), int(t["export_offset"])
                if off < 0 or off+numel > n:
                    return result
                if t["mode"] == "full":
                    value = flat[:, k:k+numel]
                    k += numel
                elif t["mode"] == "low_rank":
                    rank, o, r = (int(t[key]) for key in ("rank","out_features","rest_features"))
                    u, v = o*rank, rank*r
                    U = (flat[:, k:k+u]+anchor[k:k+u]).reshape(-1,o,rank)
                    k += u
                    V = (flat[:, k:k+v]+anchor[k:k+v]).reshape(-1,rank,r)
                    k += v
                    value = (U @ V).reshape(-1,numel)
                else:
                    return result
                delta[:,off:off+numel] = value
            if k != width or not np.isfinite(delta).all():
                return result
            delta64 = delta.astype(np.float64)
            max_delta_rms = max(max_delta_rms, float(np.sqrt(np.mean(delta64**2,axis=1)).max()))
            max_effective_weight = max(max_effective_weight, float(np.abs(delta64+base).max()))
        result.update(base_weight_rms=float(np.sqrt(np.mean(base.astype(np.float64)**2))),
                      base_weight_max=float(np.max(np.abs(base))),
                      hypernetwork_state_rms=float(np.sqrt(np.mean(tail.astype(np.float64)**2))),
                      max_delta_rms=max_delta_rms,
                      max_effective_weight=max_effective_weight)
        return result
    except (KeyError, ValueError, TypeError, IndexError, StopIteration,
            ArithmeticError, MemoryError):
        return {}


def run_stability(path, mode="Standard", warning=6., severe=20., progress=lambda *_: None, factory=None):
    if mode not in MODES or not 0 < warning < severe or not math.isfinite(severe):
        raise ValueError("Choose a valid mode and thresholds (0 < warning < severe)")
    if factory is None:
        from .playback import NativeModel
        factory = NativeModel
    path = Path(path)
    raw = path.read_bytes()
    document = json.loads(raw)
    probe = factory(path, sample_rate=48000, block_size=2048)
    try:
        size_selection = bool(probe.info.get("size_selection"))
        rate = float(probe.info.get("sample_rate", 48000))
    finally:
        probe.close()
    if not math.isfinite(rate) or not 8000 <= rate <= 384000:
        raise ValueError("Unsupported model sample rate")
    rf = model_history(document)
    history = max((rf-1) if rf else math.ceil(rate), math.ceil(rate*.2))
    volume = document.get("extensions", {}).get("linear_volume") or {}
    if document.get("architecture") == "ParametricOutputGain":
        volume = document.get("config", {}).get("output_gain") or volume
    volume_name = volume.get("name")
    specs = signal_specs(rate, mode)
    signals = [make_signal(s, rate, history) for s in specs]
    report = dict(ok=True, model=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                  architecture=document.get("architecture"), mode=mode, seed=SEED,
                  sample_rate=rate, measured_samples=SAMPLES, preroll_samples=history,
                  receptive_field=rf, warning_dbfs=warning, severe_dbfs=severe,
                  engine="Native Compare DSP, raw output, fixed controls",
                  notes=["No audio device, calibration, normalization or limiter.",
                         "Known finite receptive fields are covered; unknown/recurrent models use a one-second preroll.",
                         "Linear Volume is tested at maximum on corner/interior points, plus defaults.",
                         "Only sampled conditions are tested; a pass is not a guarantee of stability.",
                         "Internal layer activations are not exposed by the native runtime."],
                  branches=[])
    branches = [False, True] if size_selection else [False]
    for branch_index, lite in enumerate(branches):
        label = "Lite" if lite else "Full" if size_selection else "Model"
        def report_progress(done, total, phase="testing"):
            # Equal progress ranges for Full/Lite, with the final 1% reserved
            # for statistics, teardown, and durable report delivery.
            fraction = (branch_index + done / max(1, total)) / len(branches)
            progress(f"{label} — {phase}", min(99, int(99*fraction)), 100)
        report_progress(0, 1, "loading")
        model = factory(path, sample_rate=rate, block_size=2048, lite=lite)
        try:
            controls = model.info["controls"]
            points, corner_count = control_points(controls, mode, volume_name)
            total = len(points)*len(specs)
            counts = dict(tests=0, above_zero=0, above_warning=0, above_severe=0, numerical_failures=0,
                          nonfinite_samples=0)
            worst = []
            by_signal = {}
            def test(point, spec, x):
                model.parameters(point)
                model.reset()
                y = model.process(x.copy())
                # Retain exactly the evaluated tail, but detect non-finite warm-up samples too.
                measured = y[history:]
                record = measure(measured, warning, severe, int(np.count_nonzero(~np.isfinite(y[:history]))))
                record.update(signal=spec, controls=[dict(name=c["name"], value=v)
                              for c,v in zip(controls,point)], input_peak_dbfs=spec["level_dbfs"])
                peak = record["peak_dbfs"]
                counts["tests"] += 1
                counts["nonfinite_samples"] += record["nonfinite_samples"]
                counts["numerical_failures"] += int(bool(record["nonfinite_samples"]))
                if peak is not None:
                    counts["above_zero"] += int(peak > 0)
                    counts["above_warning"] += int(peak > warning)
                    counts["above_severe"] += int(peak > severe)
                key = json.dumps(spec, sort_keys=True)
                if key not in by_signal or _severity(record) > _severity(by_signal[key]):
                    by_signal[key] = record.copy()
                if len(worst) < 5 or _severity(record) > _severity(worst[-1]):
                    record.update(input_waveform=_waveform(x[history:]), output_waveform=_waveform(measured))
                    worst.append(record)
                    worst.sort(key=_severity, reverse=True)
                    del worst[5:]
                report_progress(counts["tests"], total,
                                f'{counts["tests"]:,} / {total:,} tests')
            report_progress(0, total, "starting tests")
            for point in points:
                for spec, x in zip(specs, signals):
                    test(point, spec, x)
            if mode == "Thorough" and worst:
                # Refine the worst observed corner, varying frequency and one knob at a time.
                seed = worst[0]
                point = tuple(c["value"] for c in seed["controls"])
                spec = seed["signal"]
                extra = []
                frequency = spec["frequency_hz"]
                if frequency is not None:
                    for offset in (-100, -50, -25, -10, 10, 25, 50, 100):
                        f = frequency + offset*rate/48000
                        if 0 < f < rate/2:
                            extra.append((point, dict(spec, frequency_hz=f)))
                for i,c in enumerate(controls):
                    if c.get("positions") or c.get("position_values"):
                        continue
                    for direction in (-1,1):
                        v = min(float(c["max"]), max(float(c["min"]), point[i]+direction*.05*(c["max"]-c["min"])))
                        if v != point[i]:
                            p = list(point)
                            p[i] = v
                            extra.append((tuple(p), spec))
                total += len(extra)
                for p,s in extra:
                    test(p,s,make_signal(s,rate,history))
            report_progress(counts["tests"], total, "calculating statistics")
            status = ("Numerical failure" if counts["numerical_failures"] else
                      "Severe instability" if counts["above_severe"] else
                      "Potential instability" if counts["above_warning"] else
                      "Passed (high output)" if counts["above_zero"] else "Passed")
            stats = _weight_stats(document, label, points, controls)
            stats = {k: v for k, v in stats.items() if math.isfinite(v)}
            report["branches"].append(dict(name=label,status=status,control_points=len(points),
                corner_space=corner_count, counts=counts, worst=worst,
                by_signal=list(by_signal.values()), weight_statistics=stats))
        finally:
            model.close()
    return report


def _write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    # Windows readers/antivirus can briefly deny replacement of progress.json.
    # Retry the sharing violation instead of aborting the entire model check.
    for attempt in range(30):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(.025)


def worker(request, folder):
    try:
        options = json.loads(request.read_text(encoding="utf-8"))
        last_write = 0.0
        last_phase = ""
        last_done = 0
        def progress(branch, done, total):
            nonlocal last_write, last_phase, last_done
            now = time.monotonic()
            # Throttle disk I/O, but always deliver transitions and avoid a
            # backwards jump when Thorough adds refinement cases.
            phase = branch.split(" — ", 1)[-1]
            important = "tests" not in phase or phase == "starting tests"
            if important or now-last_write >= .25:
                last_done = max(last_done, done)
                try:
                    _write_json(folder/"progress.json", dict(branch=branch, done=last_done, total=total))
                except OSError:
                    # Progress is advisory; the final report is authoritative.
                    pass
                last_write = now
                last_phase = branch
        report = run_stability(options["path"], options["mode"], options["warning"],
                               options["severe"], progress)
        progress("Writing report", 99, 100)
        _write_json(folder/"report.json", report)
        return 0
    except Exception as error:
        _write_json(folder/"report.json", dict(ok=False, error=str(error)))
        return 1
