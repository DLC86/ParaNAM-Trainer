"""Small reproducible Fast CPU kernel ablation, without training captures."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paranam.fast_cpu_model import Kernel, Spectral, SpectralCache
from paranam.fast_cpu_loss import spectral_gradient
from paranam.trainable_ir import _FFTIR, forward, backward


def measure(fn, repeats):
    result = fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(1000 * (time.perf_counter() - start))
    return result, statistics.median(samples)


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    rows = []

    def report(case, base, candidate, error, **details):
        rows.append(dict(case=case, baseline_ms=base, candidate_ms=candidate,
                         relative_error=error, speedup=base/max(candidate, 1e-12), **details))

    frames = args.frames
    for channels in (3, 8, 16):
        k = Kernel(channels, frames, .01, "Fasttanh")
        w = rng.normal(0, .04, k.count).astype(np.float32)
        x = rng.normal(0, .1, frames+6346).astype(np.float32)
        y = rng.normal(0, .1, frames).astype(np.float32)
        a, t0 = measure(lambda: k.backward((k.forward(w, x)-y)*(2./frames)), args.repeats)
        b, t1 = measure(lambda: k.mse(w, x, y), args.repeats)
        report("fused-mse", t0, t1, relative(b, a), channels=channels)

    targets = rng.normal(0,.1,(4,2,frames)).astype(np.float32)
    preds = (targets*.8+rng.normal(0,.01,targets.shape)).astype(np.float32)
    for fast in (False, True):
        base = [Spectral(frames, fast) for _ in range(2)]
        cache = SpectralCache(64 << 20)
        cached = [Spectral(frames, fast, cache=cache) for _ in range(2)]
        residual = [Spectral(frames, fast, cache=cache, residual=True) for _ in range(2)]

        def replay(states):
            return np.stack([spectral_gradient(p,t,native=states) for p,t in zip(preds,targets)])

        a, t0 = measure(lambda: replay(base), args.repeats)
        b, t1 = measure(lambda: replay(cached), args.repeats)
        c, t2 = measure(lambda: replay(residual), args.repeats)
        report("mrstft-target-cache", t0,t1,relative(b,a), pffft=fast, cache=cache.stats())
        report("mrstft-residual", t1,t2,relative(c,b), pffft=fast)

    n, taps = 8192, 4096
    raw = rng.normal(0,.1,n+taps-1).astype(np.float32)
    tail = rng.normal(0,.01,taps-1).astype(np.float32)
    error = rng.normal(0,.02,n).astype(np.float32)

    def direct():
        return np.concatenate((forward(raw,tail), *backward(raw,tail,error)))

    def reused():
        fft = _FFTIR(raw,tail)
        return np.concatenate((fft.forward(), *fft.backward(error)))

    a, t0 = measure(direct,args.repeats)
    b, t1 = measure(reused,args.repeats)
    report("ir-fft-reuse", t0,t1,relative(b,a), taps=taps, frames=n)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print(json.dumps(rows,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
