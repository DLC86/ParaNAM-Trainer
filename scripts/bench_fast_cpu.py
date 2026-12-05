"""Build a synthetic HyperA2 Fast CPU job with the 0.9.2 defaults and time it.

Usage:
    python scripts/bench_fast_cpu.py OUT_DIR [--captures 8] [--seconds 34]
        [--validation 4] [--epochs 1] [--threads N] [--deterministic]

The job mirrors what the app freezes for a parametric HyperA2 project:
rank 4 low-rank hypernet (16 hidden), dual file ESR (no pre-emphasis,
80 dB floor), MRSTFT 0.0005, NY 8192, batch 16, final 9 s held out for
train evaluation. Audio is a synthetic knob-dependent saturator so the
measurement needs no studio data. Phase timings land in
OUT_DIR/job/fast-cpu-profile.jsonl (PARANAM_FAST_CPU_PROFILE=1 is set).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import soundfile as sf

RATE = 48000


def synth(rng, seconds, drive, tone):
    n = int(seconds * RATE)
    x = rng.normal(0, .15, n).astype(np.float32)
    # Bursty level so the audio is not stationary noise.
    envelope = np.repeat(rng.uniform(.1, 1., n // 4800 + 1), 4800)[:n].astype(np.float32)
    x *= envelope
    y = np.tanh((1 + 9*drive) * x) / (1 + 2*drive)
    y = (y + tone*np.concatenate([[0], y[:-1]])).astype(np.float32) * .5
    return x, y


def build(out, captures, seconds, validation, epochs, deterministic, preset="HyperA2"):
    from paranam.fast_cpu_prepare import build_template
    from paranam.fast_cpu_training import save
    from paranam.recipes import training_preset

    if out.exists():
        shutil.rmtree(out)
    (out / "training").mkdir(parents=True)
    (out / "audio").mkdir()
    rng = np.random.default_rng(938)
    params = [dict(name="Drive", min=0, max=10, default=5),
              dict(name="Tone", min=0, max=10, default=5)]
    rows = {"train": [], "validation": []}
    grid = np.linspace(0, 10, int(np.ceil(np.sqrt(captures + validation))))
    knobs = [(d, t) for d in grid for t in grid]
    order = rng.permutation(len(knobs))
    for n, k in enumerate(order[:captures + validation]):
        drive, tone = knobs[k]
        split = "train" if n < captures else "validation"
        length = seconds if split == "train" else 9.2
        x, y = synth(rng, length, drive/10, tone/20)
        xp, yp = f"audio/x{n}.wav", f"audio/y{n}.wav"
        sf.write(out / xp, x, RATE, subtype="FLOAT")
        sf.write(out / yp, y, RATE, subtype="FLOAT")
        rows[split].append(dict(x_path=xp, y_path=yp, params=dict(Drive=float(drive), Tone=float(tone))))
    data = dict(type="parametric", train=rows["train"], validation=rows["validation"])
    from paranam.evaluation import reserve_validation_audio
    reserve_validation_audio(data)

    from paranam.recipes import FILM_PRESETS, preset_batch_size
    options = training_preset(preset)
    options["deterministic_training"] = deterministic
    config = dict(params=params, head_scale=.01, size="full", sample_rate=float(RATE))
    if preset in FILM_PRESETS:
        config["conditioning"] = FILM_PRESETS[preset]
        name = "ParametricSlimmableContainer"
    else:
        config["hypernet"] = dict(hidden_sizes=[options["hypernetwork_hidden_size"]], activation="LeakyReLU",
                                  mode=options["hypernetwork_mode"], rank=options["hypernetwork_rank"],
                                  selector={"exclude_suffixes": ["_conv.weight"]})
        name = "HyperA2"
    model = dict(net=dict(name=name, config=config),
                 loss=dict(val_loss="esr", mrstft_weight=options["mrstft_weight"], training_recipe="a2"),
                 optimizer={"class": "Adam", "lr": options["learning_rate"], "weight_decay": 0.},
                 lr_scheduler={"class": "ExponentialLR", "kwargs": {"gamma": options["lr_decay"]}},
                 check_nonfinite_gradients=False)
    template = build_template(model, {}, RATE)
    template["parametric_recipe_version"] = 1
    template["native_recipe_version"] = 2
    learning = dict(waveform_loss=options["waveform_loss"], dual_pre_emphasis=options["dual_pre_emphasis"],
                    dual_raw_weight=options["dual_raw_weight"], dual_floor_db=options["dual_floor_db"],
                    rms_loss_normalization=options["rms_loss_normalization"],
                    rms_loss_normalization_exponent=options["rms_loss_normalization_exponent"],
                    trainer=dict(gradient_clip_val=options["gradient_clip_val"], deterministic=deterministic))
    spec = dict(project=str(out), model=model, learning=learning, data=data,
                preferences=dict(device="fast_cpu", batch_size=preset_batch_size(preset), epochs=epochs, advanced_training=options))
    job = out / "job"
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--captures", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=34.)
    parser.add_argument("--validation", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--preset", default="HyperA2", help="HyperA2, 'FiLMA2 Neural' or 'FiLMA2 Linear'")
    args = parser.parse_args()
    os.environ["PARANAM_FAST_CPU_PROFILE"] = "1"
    if args.threads:
        os.environ["PARANAM_FAST_CPU_THREADS"] = str(args.threads)
    job = build(args.out.resolve(), args.captures, args.seconds, args.validation, args.epochs, args.deterministic, args.preset)
    # Loudness metadata on export runs torch; keep it out of the measurement.
    import nam.models.base
    import torch
    nam.models.base._Base._metadata_loudness_x = classmethod(lambda cls: torch.linspace(-.2, .2, 128))
    from paranam.fast_cpu_training import run, read
    started = time.perf_counter()
    run(job)
    wall = time.perf_counter() - started
    progress = read(job / "progress.json")
    history = progress.get("esr_history", [])
    profile = [json.loads(line) for line in (job / "fast-cpu-profile.jsonl").read_text().splitlines()]
    import psutil
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", None) or memory.rss
    print(json.dumps(dict(wall_seconds=round(wall, 2), threads=args.threads, peak_mb=round(peak / 2**20),
                          iterations_per_second=progress.get("iterations_per_second"),
                          esr=history[-1] if history else None, profile=profile), indent=1))


if __name__ == "__main__":
    sys.exit(main())
