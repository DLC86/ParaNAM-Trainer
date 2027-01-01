"""Opt-in training policy; native PNAM-Engine executes the mixed gradient update."""
from collections import defaultdict, deque
import math

import numpy as np

DEFAULTS = dict(capture_combinations_per_batch=1, learning_rate_scheduler="exponential",
                final_learning_rate_percent=2.0, weight_averaging="off")


def validate_strategies(options):
    if options.get("capture_combinations_per_batch", 1) not in (1, 2, 4, 8, "max"):
        raise ValueError("Invalid capture combinations per batch")
    if options.get("learning_rate_scheduler", "exponential") not in (
            "exponential", "adaptive_exponential", "cosine", "constant"):
        raise ValueError("Invalid learning rate scheduler")
    final = options.get("final_learning_rate_percent", 2.)
    if not math.isfinite(final) or not 0 < final <= 100:
        raise ValueError("Final learning rate must be in (0, 100]")
    if options.get("weight_averaging", "off") not in ("off", "ema", "swa"):
        raise ValueError("Invalid weight averaging")


def combination_count(options, batch):
    value = options.get("capture_combinations_per_batch", 1)
    return batch if value == "max" else min(batch, value)


def mix_batches(batches, combinations, batch):
    """Redistribute complete batches without dropping/duplicating any windows.

    Rotate assignment of windows from distinct captures across equally sized
    output batches. Keep original short batches and clock count intact.
    """
    if combinations <= 1:
        return batches
    queues = defaultdict(deque)
    partial = []
    for windows in batches:
        if len(windows) == batch:
            queues[windows[0][0]].append(windows)
        else:
            partial.append(windows)
    result = []
    while queues:
        keys = list(queues)[:combinations]
        groups = [queues[key].popleft() for key in keys]
        for key in keys:
            if queues[key]:
                queues[key] = queues.pop(key)  # round-robin captures
            else:
                del queues[key]
        mixed = [[] for _ in keys]
        for i, group in enumerate(groups):
            for j, window in enumerate(group):
                mixed[(i*batch+j) % len(keys)].append(window)
        result.extend(mixed)
    return result + partial


def schedule_factor(kind, final, fraction):
    fraction = min(1., max(0., fraction))
    if kind == "constant":
        return 1.
    if kind == "adaptive_exponential":
        return final ** fraction
    if kind == "cosine":
        return final + (1.-final)*.5*(1.+math.cos(math.pi*fraction))
    raise ValueError("Invalid duration-based scheduler")


class WeightAverage:
    """Epoch snapshots, independent of the live Adam weights and moments."""
    def __init__(self, mode, epochs):
        self.mode = mode
        self.start = 1 if mode == "ema" else max(1, epochs//2+1)
        self.count = 0
        self.weights = []

    def update(self, epoch, params):
        if self.mode == "off" or epoch < self.start:
            return
        self.count += 1
        if self.count == 1:
            self.weights = [p.copy() for p in params]
        else:
            rate = .1 if self.mode == "ema" else 1./self.count
            for avg, param in zip(self.weights, params):
                avg += rate*(param-avg)

    def state(self):
        if self.mode == "off":
            return {}
        return dict(average_count=self.count,
                    **{f"average_w{i}": w for i, w in enumerate(self.weights)})

    def restore(self, state, params, epoch):
        if self.mode == "off":
            return
        if epoch and "average_count" not in state:
            raise ValueError("Missing weight averaging checkpoint state")
        self.count = int(state.get("average_count", 0))
        if self.count:
            self.weights = [np.array(state[f"average_w{i}"], dtype=np.float32, copy=True)
                            for i in range(len(params))]
            if any(w.shape != p.shape for w, p in zip(self.weights, params)):
                raise ValueError("Invalid weight averaging checkpoint shape")
