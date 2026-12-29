"""Read-only throughput benchmark, separate from hardware tuning.

The live CPU and GPU measurements come from Bolt itself. Legacy workload helpers remain
for the PNAM-Engine reference and regression tests.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import json
import math
import os
import subprocess
import time
from statistics import median
import tempfile

import numpy as np
from scipy.signal import lfilter

from . import gpugrad_model as gpu
from . import hardware_optimization as opt
from . import packed_tuning as tuning
from .fast_cpu_training import Audio, Model
from .fast_cpu_loss import file_energies

STATIC_EPOCHS = 100
PARAMETRIC_SECONDS = 5.
SAMPLE_RATE = 48000
FRAMES = 8192
BATCH = 16


@lru_cache(maxsize=1)
def static_signal():
    # Upstream uses std::normal_distribution<float> (library-dependent);
    # same seed, duration, level distribution, filter and identity task.
    rng = np.random.RandomState(123)
    signal = np.empty(190*SAMPLE_RATE, np.float32)
    state = np.zeros(1, np.float32)
    for sec in range(190):
        gain = np.float32(rng.uniform(.01, .5))
        noise = rng.standard_normal(SAMPLE_RATE).astype(np.float32)
        filtered, state = lfilter(np.array([.2], np.float32), np.array([1., -.8], np.float32),
                                  noise, zi=state)
        signal[sec*SAMPLE_RATE:(sec+1)*SAMPLE_RATE] = gain*filtered
    return signal


@lru_cache(maxsize=1)
def bolt_signal():
    # Bolt's Random::Normal: std::mt19937, upper 27 bits, Box-Muller.
    # RandomState's scalar integer seed uses the same MT19937 recurrence.
    rng = np.random.RandomState(1)
    n = 30*SAMPLE_RATE
    u = (rng.randint(0, 2**32, size=(n, 2), dtype=np.uint32) >> 5) / 134217728.
    white = (.06 * np.sqrt(-2*np.log1p(-u[:, 0])) *
             np.cos(6.283185307179586*u[:, 1])).astype(np.float32)
    return lfilter(np.array([1.], np.float32), np.array([1., -.97], np.float32), white)


class StaticWork:
    name = "static"
    frames, batch = FRAMES, BATCH
    speed_benchmark = True

    def __init__(self, side):
        self.active_sides = (side,)
        _, self.options = tuning.defaults(self.name)
        self.template = tuning.template(self.name, self.options)
        self.context = Model(self.template).context
        signal = static_signal()
        x = signal[13*SAMPLE_RATE:-9*SAMPLE_RATE]
        scale = np.float32(10**(-18/20) / np.sqrt(np.mean(x*x, dtype=np.float64)))
        p = np.empty(0, np.float32)
        self.train = [(x, x*scale, p)]
        self.windows = [(0, pos) for pos in range(0, len(x)-self.context-self.frames+1, self.frames)]
        self.rng = np.random.RandomState(123)
        self.batches = []
        self.shuffle()
        v = signal[-9*SAMPLE_RATE:]
        self.validation = [(v[pos:pos+n+self.context], v[pos+self.context:pos+n+self.context]*scale, p)
                           for pos in range(0, len(v)-self.context, self.frames)
                           for n in [min(self.frames, len(v)-self.context-pos)]]
        self.validation_sample = self.validation
        self.spectral = .0005
        self.waveform = "mse"
        self.learning = dict(self.options, waveform_loss=self.waveform)
        self.energies = [None]
        self.scales = self.spectral_scales = [1.]
        self.reduction = 1.
        self.optimizer = {"class":"Adam", "weight_decay":0.}
        self.clip = None

    def shuffle(self):
        order = self.rng.permutation(len(self.windows))
        self.batches = [[self.windows[i] for i in order[j:j+self.batch]]
                        for j in range(0, len(order), self.batch)]


class BoltWork:
    frames, batch = FRAMES, BATCH
    speed_benchmark = True

    def __init__(self, name, sides):
        self.name, self.active_sides = name, tuple(sides)
        _, self.options = tuning.defaults(name)
        # BenchJob uses three knobs, hidden width 16, rank 4, one hidden
        # layer, constant LR, clipping 1 and coupled Adam decay 4e-5.
        self.options.update(hypernetwork_hidden_size=16, hypernetwork_hidden_layers=1,
                            hypernetwork_mode="low_rank", hypernetwork_rank=4,
                            condition_dilated_convolutions=False,
                            learning_rate=.004, hypernetwork_learning_rate=.001,
                            optimizer="Adam", weight_decay=4e-5,
                            gradient_clip_val=1., gradient_clipping=True,
                            mrstft_spectral_convergence=True,
                            check_nonfinite_gradients=False)
        self.template = tuning.template(name, self.options, controls=3)
        self.context = Model(self.template).context
        x = bolt_signal()
        self.train = [(x, (.5*np.tanh((1+2*c)*x)).astype(np.float32),
                       np.array([c/1.5-1, 0, 0], np.float32)) for c in range(4)]
        self.nwindows = (len(x)-self.context)//self.frames
        # All eligible offsets, for optional target FFT caching. The actual
        # Bolt sampler picks windows with replacement on every step.
        self.batches = [[(c, j*self.frames) for j in range(start, min(start+self.batch, self.nwindows))]
                        for c in range(4) for start in range(0, self.nwindows, self.batch)]
        self.validation_sample = self.validation = []
        self.waveform, self.spectral = "dual_file_esr", .0005
        self.learning = dict(self.options, waveform_loss=self.waveform, dual_pre_emphasis=.85,
                             dual_raw_weight=1., dual_floor_db=30., waveform_loss_scale=1.)
        self.energies = file_energies([y for _, y, _ in self.train], set(), .85, 30.)
        self.scales = self.spectral_scales = [1.]*4
        self.reduction = 1.
        self.optimizer = {"class":"Adam", "weight_decay":4e-5}
        self.clip = 1.

    def batch_at(self, n, rng):
        positions = rng.randint(0, 2**32, size=self.batch, dtype=np.uint32) % self.nwindows
        return [(n % 4, int(pos)*self.frames) for pos in positions]


def configuration(work, backend, device, half):
    """Snapshot the current manual/tuned choices without writing profiles."""
    cfg = tuning.cpu_reference(work) if backend == "cpu" else tuning.gpu_reference(work, None)
    if backend == "cpu":
        row = next((r for r in (opt.load("cpu") or {}).get("results", [])
                    if r.get("workload", "static") == work.name), {})
        cfg.update(threads=min(work.batch, row.get("threads", cfg["threads"])),
                   isa=row.get("cpu_isa", cfg["isa"]), amx=row.get("cpu_amx", cfg["amx"]),
                   cpu_reuse=(row.get("cpu_options") or {}).get("reuse", cfg["cpu_reuse"]),
                   prefetch=(row.get("cpu_options") or {}).get("prefetch", cfg["prefetch"]))
    else:
        row = opt._matching_gpu_row(work.frames, work.batch, 8, half, gpu.device_name(device),
                                    device, workload=work.name)
        cfg.update({k: row[k] for k in ("uniform", "max_sums", "arithmetic") if k in row})
        cfg.update(row.get("step_options") or {})
        cfg["threads"] = min(work.batch, row.get("host_threads", cfg["threads"]))
        if work.name == "static":
            # The upstream epoch benchmark always validates on the CPU.
            cfg["cpu_validation"] = True
        if len(work.active_sides) == 1:
            # Packed resident parameter updates need both widths. An isolated
            # branch must not decay/update the inactive branch via GPU Adam.
            cfg.update(parametric_resident=False, adam=False, async_adam=False)
    return cfg, "saved profile" if row else "upstream defaults"


def phase_ms(trial, count):
    return {k: round(v*1000/count, 4) for k, v in trial.phase_timer.totals.items()} if count else {}


def static_measure(trial, epochs):
    work = trial.w
    # CPU-only validation as in nam-cpu-trainer. For GPU overlap the previous
    # validation with the following training epoch, on frozen weight copies.
    audio = Audio(trial.model, work.frames)
    audio.active_sides = work.active_sides
    validation_times = []
    with ThreadPoolExecutor(trial.cfg["threads"]) as workers, ThreadPoolExecutor(1) as coordinator:
        def validation(weights):
            began = time.perf_counter()
            values = list(workers.map(lambda item: audio.window(weights, *item[:2], False),
                                      work.validation))
            if not np.isfinite(values).all():
                raise ValueError("nonfinite validation")
            validation_times.append(time.perf_counter()-began)
        def train_epoch(epoch):
            work.shuffle()
            trial.rates[:] = [.004 * .993**epoch for _ in trial.rates]
            for _ in work.batches:
                trial.step()
            trial.drain()
        # Pre-warm actual CPU/GPU and populate the caches; do not time setup.
        clock = tuning.gpu_clock_probe(trial.device) if trial.is_gpu else None
        warmed = tuning.warmup(trial, minimum=2., maximum=5., read_clocks=clock)
        trial.drain()
        train_epoch(0)
        validation([w.copy() for w in trial.model.bases])
        validation_times.clear()
        trial.phase_timer.totals.clear()
        train_times, epoch_times = [], []
        previous = None
        start = time.perf_counter()
        last = start
        for epoch in range(epochs):
            t = time.perf_counter()
            train_epoch(epoch+1)
            train_times.append(time.perf_counter()-t)
            weights = [w.copy() for w in trial.model.bases]
            if trial.is_gpu:
                if previous is not None:
                    previous.result()
                    now = time.perf_counter()
                    epoch_times.append(now-last)
                    last = now
                previous = coordinator.submit(validation, weights)
            else:
                validation(weights)
                now = time.perf_counter()
                epoch_times.append(now-last)
                last = now
            if (epoch+1) % 10 == 0:
                print(f"  Static epoch {epoch+1}/{epochs}", flush=True)
        if previous is not None:
            previous.result()
            epoch_times.append(time.perf_counter()-last)
        count = len(work.batches)*epochs
        training = sum(train_times)
        return dict(epochs=epochs, steps_per_epoch=len(work.batches), elapsed_s=time.perf_counter()-start,
                    epoch_s=sorted(epoch_times)[len(epoch_times)//2], warmup_stable=warmed,
                    validation_s=median(validation_times),
                    it_per_s=count/training, phase_ms=phase_ms(trial, count))


def bolt_measure(trial, seconds):
    clock = tuning.gpu_clock_probe(trial.device) if trial.is_gpu else None
    telemetry_probe = getattr(clock, "telemetry", None)
    warmed = tuning.warmup(trial, minimum=max(2., seconds/4), maximum=max(5., seconds/4),
                           read_clocks=clock)
    while trial.count < 8:
        trial.step()
    trial.sync()
    trial.phase_timer.totals.clear()
    begin_count = trial.count
    native = getattr(getattr(trial, "pair", None), "native_step_times", None)
    if native:
        native(reset=True)
    host = getattr(trial, "native_parametric", None)
    if host is not None:
        host.times(reset=True)
    telemetry = [telemetry_probe()] if telemetry_probe else []
    rates = []
    for _ in range(5):
        start = time.perf_counter()
        n = trial.native_sampled_round(seconds/5) if hasattr(trial, "native_sampled_round") else None
        if n is None:
            n = 0
            while n == 0 or time.perf_counter()-start < seconds/5:
                trial.step()
                n += 1
        trial.sync()
        rates.append(n/(time.perf_counter()-start))
        if telemetry_probe:
            telemetry.append(telemetry_probe())
    phases = phase_ms(trial, trial.count-begin_count)
    native_times = native(reset=True) if native else []
    host_times = host.times(reset=True) if host is not None else {}
    trial.drain()
    if not all(np.isfinite(v).all() for v in trial.model.params):
        raise ValueError("nonfinite benchmark parameters")
    rate = median(rates)
    return dict(it_per_s=rate, spread=(max(rates)-min(rates))/rate, warmup_stable=warmed,
                round_rates=rates, phase_ms=phases, native_step_times=native_times,
                native_host_step_times=host_times, gpu_telemetry=telemetry)


def measure(work, backend, device=None, half=None, *, epochs=STATIC_EPOCHS, seconds=PARAMETRIC_SECONDS):
    cfg, source = configuration(work, backend, device, half)
    row = dict(workload=work.name, sides=list(work.active_sides), backend=backend,
               bits=16 if half else 32, device=gpu.device_name(device) if backend == "vulkan" else "CPU",
               configuration=cfg, source=source)
    keys = dict(PARANAM_CPUGRAD_CPU_ISA=cfg.get("isa", "baseline"),
                PARANAM_CPUGRAD_CPU_AMX="1" if cfg.get("amx") else "0",
                PARANAM_FAST_CPU_REUSE_ACTIVATIONS="1" if cfg.get("cpu_reuse") else "0",
                PARANAM_CPUGRAD_REUSE_ACTIVATIONS="1" if cfg.get("activation_reuse") else "0",
                PARANAM_FAST_CPU_MRSTFT_RESIDUAL=None, PARANAM_VULKAN_MRSTFT_RESIDUAL=None)
    with opt.env(keys), ExitStack() as stack:
        trial = tuning.Trial(work, cfg, stack, device, half)
        try:
            row.update(static_measure(trial, epochs) if work.name == "static" else bolt_measure(trial, seconds))
            if not all(np.isfinite(v).all() for v in trial.model.params):
                raise ValueError("nonfinite benchmark parameters")
        finally:
            trial.drain()
    return row


from .bolt_benchmark import SCHEMA, results_path, load_results, signature


def format_results(report, phases=True):
    lines = []
    for row in (report or {}).get("results", []):
        name = opt.CPUGRAD_WORKLOAD_LABELS[row["workload"]]
        width = "Full+Lite" if len(row["sides"]) == 2 else ("Lite" if row["sides"] == [0] else "Full")
        device = "CPU" if row["backend"] == "cpu" else f"GPU {row['bits']}-bit"
        engine = "Bolt " if row.get("engine") == "bolt" else ""
        prefix = f"{engine}{name} {width} — {device}: "
        if "error" in row:
            lines.append(prefix + row["error"])
            continue
        value = f"{row['it_per_s']:.2f} it/s"
        if "epoch_s" in row:
            value += f" | {row['epoch_s']:.3f} s/epoch (median)"
        if "spread" in row:
            value += f" | spread {100*row['spread']:.1f}%"
        if row.get("warmup_stable") is False:
            value += " | warm-up not stable"
        lines.append(prefix + value)
        if phases and row.get("native_host_step_times"):
            lines.append("    Native host: " + " | ".join(
                f"{k}: {v:.3f} ms/batch" for k, v in row["native_host_step_times"].items()))
        if phases and row.get("phase_ms"):
            lines.append("    " + " | ".join(f"{k}: {v:.3f} ms/batch" for k,v in row["phase_ms"].items()))
            if "validation_s" in row:
                lines.append(f"    CPU validation: {row['validation_s']:.3f} s/epoch (median)")
        if phases:
            for timing in row.get("native_step_times") or []:
                count = timing["steps"]
                if count:
                    lines.append("    Native Vulkan: " + " | ".join(
                        f"{label}: {timing[key]/count:.3f} ms" for key, label in
                        (("host_write_ms", "host upload"), ("record_ms", "record"),
                         ("submit_wait_ms", "submit/wait"), ("gpu_timestamp_ms", "GPU timestamp"),
                         ("host_read_ms", "host readback"))) +
                        f" | command reuse {100*timing['reused']/count:.0f}%")
            readings = row.get("gpu_telemetry") or []
            values = []
            for key, unit in (("sm_mhz", "SM MHz"), ("memory_mhz", "VRAM MHz"),
                              ("temperature_c", "°C"), ("power_w", "W"), ("power_limit_w", "limit W"),
                              ("pstate", "P-state")):
                samples = [v[key] for v in readings if key in v]
                if samples:
                    values.append(f"{min(samples):g}–{max(samples):g} {unit}")
            if values:
                lines.append("    NVIDIA telemetry: " + " | ".join(values))
    if report and report.get("engine") == "bolt":
        devices = report.get("devices") or {(report.get("bolt") or {}).get("device", "gpu"): report.get("bolt")}
        headers = []
        for device, info in devices.items():
            if not info:
                continue
            name = (f"{info['cpu']} | {info['threads']} threads" if device == "cpu"
                    else f"{' + '.join(info['gpus'])} | driver {info.get('driver', '?')}")
            headers.append(f"Bolt {device.upper()} | {name} | batch {info['batch']}, NY {info['window']}")
        if report.get("gpu_unavailable"):
            headers.append("Bolt GPU | no usable graphics card")
        lines[:0] = headers
        lines.append("Reference workload; actual project speed may differ. Auto prefers CPU only when its matching result is clearly faster.")
    return "\n".join(lines)


def query_bolt(device="gpu", *, seconds=None):
    """Measure the real pinned Bolt executable. Never substitute cpugrad timings."""
    from . import bolt_training

    executable = bolt_training.program()
    if executable is None:
        raise RuntimeError(bolt_training.UNAVAILABLE)
    if device not in ("cpu", "gpu"):
        raise ValueError("Invalid Bolt benchmark device")
    # Match the local Bolt trainer, which uses PNAM_GPU (not legacy cpugrad selectors).
    selection = os.environ.get("PNAM_GPU", "1")
    if device == "gpu" and selection not in ("1", "2", "cpu"):
        raise ValueError("Bolt benchmark supports one GPU or two GPUs.")
    args = [str(executable), "bench", "--json", "--device", device]
    if device == "gpu":
        args += ["--gpus", "2" if selection == "2" else "1"]
    if seconds is not None:
        args += ["--seconds", str(seconds)]
    print(f"Measuring Bolt {device.upper()} training throughput…", flush=True)
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace", **bolt_training._options()) as process:
        tied = bolt_training._stop_with_parent(process)  # keep Windows job object alive
        try:
            stdout, stderr = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise RuntimeError("Bolt benchmark timed out.") from None
        if device == "gpu" and process.returncode == bolt_training.NO_GRAPHICS_CARD:
            raise bolt_training.NoGraphicsCard("Bolt found no usable graphics card.")
        if process.returncode:
            raise RuntimeError(f"Bolt benchmark failed: {(stderr or stdout).strip()[-2000:]}")
    try:
        return json.loads(stdout)
    except ValueError as error:
        raise RuntimeError("Bolt benchmark did not return valid JSON.") from error


def bolt_report(data):
    """Validate the JSON contract and preserve the device, precision and fixed workload geometry."""
    networks = {"full+lite": [0, 1], "full": [1], "lite": [0]}
    try:
        device = data.get("device", "gpu")  # older GPU JSON omitted this field
        if device == "cpu":
            names = [data["cpu"]]
            if not isinstance(names[0], str) or not names[0] or type(data["threads"]) is not int or data["threads"] <= 0:
                raise ValueError("CPU information")
        elif device == "gpu":
            names = data["gpus"]
            if not isinstance(names, list) or not names or not all(isinstance(name, str) and name for name in names):
                raise ValueError("GPU names")
        else:
            raise ValueError("device")
        batch, window = data["batch"], data["window"]
        if type(batch) is not int or type(window) is not int or min(batch, window) <= 0:
            raise ValueError("workload geometry")
        half = data["half_precision"]
        if type(half) is not bool or (device == "cpu" and half):
            raise ValueError("half_precision")
        expected = {(net, bits) for net in networks for bits in ((32, 16) if half else (32,))}
        seen = set()
        rows = []
        for result in data["results"]:
            net, bits = result["network"], result["bits"]
            key = (net, bits)
            speed, spread = float(result["it_per_s"]), float(result["spread"])
            if (key not in expected or key in seen or not math.isfinite(speed) or speed <= 0
                    or not math.isfinite(spread) or spread < 0):
                raise ValueError("invalid or duplicate benchmark case")
            seen.add(key)
            rows.append(dict(workload="hyper", sides=networks[net], backend="cpu" if device == "cpu" else "vulkan", engine="bolt",
                             bits=bits, it_per_s=speed, spread=spread, device=" + ".join(names),
                             batch=batch, frames=window))
        if seen != expected:
            raise ValueError("incomplete benchmark")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Unexpected Bolt benchmark JSON: {error}") from error
    return dict(completed=time.time(), engine="bolt", bolt=data, results=rows,
                methodology="Bolt's built-in reference benchmark (fixed batch and window). "
                            "Not a measurement of a specific project or a CPU tuning profile.")


def run():
    from .bolt_training import NoGraphicsCard
    before = signature()
    cpu = bolt_report(query_bolt("cpu"))
    if cpu["bolt"].get("device") != "cpu":
        raise ValueError("Bolt CPU benchmark returned the wrong device")
    try:
        gpu = bolt_report(query_bolt("gpu"))
    except NoGraphicsCard:
        gpu = None
    if gpu is not None and gpu["bolt"].get("device", "gpu") != "gpu":
        raise ValueError("Bolt GPU benchmark returned the wrong device")
    if before is None or signature() != before:
        raise RuntimeError("Bolt executable or machine changed during benchmark. Run it again.")
    report = dict(completed=time.time(), engine="bolt", schema=SCHEMA, signature=before,
                  devices=dict(cpu=cpu["bolt"], gpu=gpu["bolt"] if gpu else None),
                  bolt=(gpu or cpu)["bolt"], gpu_unavailable=gpu is None,
                  results=cpu["results"] + (gpu["results"] if gpu else []),
                  methodology="Bolt built-in CPU and GPU benchmark, fixed geometry; "
                              "not a measurement of a specific project.")
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A failed or interrupted measurement retains the previous successful report.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temp = out.name
            json.dump(report, out, indent=2, allow_nan=False)
        os.replace(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)
    print(format_results(report), flush=True)
    print("Bolt performance benchmark completed.", flush=True)
    return 0
