"""Optional wall-clock phase timers for the Fast CPU worker.

Enabled with PARANAM_FAST_CPU_PROFILE=1. Disabled timers cost one attribute
lookup per phase, so the training loop keeps them unconditionally.
"""
from contextlib import contextmanager
import json
import os
import time


class PhaseTimer:
    def __init__(self, enabled=None):
        self.enabled = os.environ.get("PARANAM_FAST_CPU_PROFILE") == "1" if enabled is None else enabled
        self.totals = {}
        self.started = time.perf_counter()

    @contextmanager
    def _measure(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.totals[name] = self.totals.get(name, 0.) + time.perf_counter() - start

    @contextmanager
    def _idle(self, name):
        yield

    def add(self, name, seconds):
        if self.enabled:
            self.totals[name] = self.totals.get(name, 0.) + seconds

    def __call__(self, name):
        return (self._measure if self.enabled else self._idle)(name)

    def report(self, epoch, batches, path=None):
        if not self.enabled:
            return None
        wall = time.perf_counter() - self.started
        summary = dict(epoch=epoch, batches=batches, wall_seconds=wall,
                       phases={k: round(v, 4) for k, v in sorted(self.totals.items(), key=lambda kv: -kv[1])})
        line = " | ".join(f"{k} {v:.2f}s ({100*v/wall:.0f}%)" for k, v in summary["phases"].items())
        print(f"\nFast CPU profile epoch {epoch}: {wall:.2f}s, {batches} batches | {line}", flush=True)
        if path is not None:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(summary) + "\n")
        self.totals = {}
        self.started = time.perf_counter()
        return summary
