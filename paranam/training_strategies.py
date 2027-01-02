"""Opt-in training policy; native PNAM-Engine executes the mixed gradient update."""
from collections import defaultdict, deque
import math

import numpy as np

DEFAULTS = dict(capture_combinations_per_batch=1, learning_rate_scheduler="exponential",
                final_learning_rate_percent=2.0, weight_averaging="off",
                learning_rate_warmup_percent=3.0, adaptive_gradient_clipping=False)


def validate_strategies(options):
    if options.get("capture_combinations_per_batch", 1) not in (1, 2, 4, 8, "max"):
        raise ValueError("Invalid capture combinations per batch")
    if options.get("learning_rate_scheduler", "exponential") not in (
            "exponential", "adaptive_exponential", "cosine", "constant"):
        raise ValueError("Invalid learning rate scheduler")
    final = options.get("final_learning_rate_percent", 2.)
    if not math.isfinite(final) or not 0 < final <= 100:
        raise ValueError("Final learning rate must be in (0, 100]")
    warmup = options.get("learning_rate_warmup_percent", 3.)
    if not math.isfinite(warmup) or not 0 <= warmup <= 50:
        raise ValueError("Invalid LR warm-up percentage")
    if not isinstance(options.get("adaptive_gradient_clipping", False), bool):
        raise ValueError("Invalid adaptive gradient clipping")
    if options.get("weight_averaging", "off") not in ("off", "ema", "swa"):
        raise ValueError("Invalid weight averaging")


def combination_count(options, batch):
    value = options.get("capture_combinations_per_batch", 1)
    return batch if value == "max" else min(batch, value)


def mix_batches(batches, combinations, batch, rng=None, synthetic_indices=()):
    """Redistribute complete batches without dropping/duplicating any windows.

    Rotate assignment of windows from distinct captures across equally sized
    output batches. Keep original short batches and clock count intact.
    """
    if combinations <= 1:
        return batches
    queues = defaultdict(deque)
    partial = []
    for windows in batches:
        if len(windows) == batch and windows[0][0] not in synthetic_indices:
            queues[windows[0][0]].append(windows)
        else:
            partial.append(windows)
    result = []
    while queues:
        keys = list(queues)
        if rng is not None:
            rng.shuffle(keys)
            keys.sort(key=lambda i: len(queues[i]), reverse=True)
        keys = keys[:combinations]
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
    result += partial
    if rng is not None:
        rng.shuffle(result)
    return result


def step_schedule_factor(kind, final, index, total, warmup_percent):
    if kind == "constant" or total <= 1:
        return 1.
    warmup = min(total//2, max(20, min(2000, round(total*warmup_percent/100)))) if warmup_percent else 0
    index = min(total-1, max(0, index))
    if index == total-1:
        return final
    if index < warmup:
        return (index+1)/warmup
    return schedule_factor(kind, final, (index-warmup)/max(1, total-1-warmup))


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
    def __init__(self, mode, epochs, step_ema=False, *, library=None):
        self.mode = mode
        self.library = library
        self.start = 1 if mode == "ema" else max(1, epochs//2+1)
        self.step_ema = step_ema and mode == "ema"
        self.counter = np.zeros(1, np.uintp)
        self.count = 0
        self.weights = []

    def update(self, epoch, params):
        if self.step_ema:
            self.count = int(self.counter[0])
            return
        if self.mode == "off" or epoch < self.start:
            return
        self.count += 1
        if self.count == 1:
            self.weights = [p.copy() for p in params]
        else:
            rate = .1 if self.mode == "ema" else 1./self.count
            for avg, param in zip(self.weights, params):
                if self.library is None:  # standalone reference/legacy test helper
                    avg += rate*(param-avg)
                else:
                    from .native_training_state import update_average
                    update_average(self.library, avg, param, rate)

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
        from .native_training_state import uint64
        self.count = uint64(state.get("average_count", 0), "averaging clock")
        if not self.step_ema and self.count > epoch:
            raise ValueError("Averaging clock exceeds completed epochs")
        self.counter[0] = self.count
        if self.count:
            self.weights = [np.array(state[f"average_w{i}"], dtype=np.float32, copy=True)
                            for i in range(len(params))]
            if any(w.shape != p.shape for w, p in zip(self.weights, params)):
                raise ValueError("Invalid weight averaging checkpoint shape")
            if self.library is not None:
                from .native_training_state import validate_weights
                validate_weights(self.library, self.weights)

    def initialize_step(self, params):
        if self.step_ema and not self.weights:
            self.weights = [p.copy() for p in params]


class GradientGuard:
    def __init__(self, enabled):
        self.enabled = enabled
        self.typical = np.zeros(2, np.float64)
        self.seen = np.zeros(2, np.uintp)

    def state(self):
        return dict(guard_typical=self.typical, guard_seen=self.seen) if self.enabled else {}

    def restore(self, state, epoch):
        if self.enabled and epoch:
            typical, seen = np.asarray(state["guard_typical"]), np.asarray(state["guard_seen"])
            if (typical.shape != self.typical.shape or seen.shape != self.seen.shape
                    or typical.dtype.kind not in "fi" or seen.dtype.kind not in "iu"
                    or not np.all(np.isfinite(typical)) or np.any(typical < 0)
                    or np.any(seen < 0) or np.any(seen > np.iinfo(np.uintp).max)):
                raise ValueError("Invalid adaptive clipping checkpoint state")
            self.typical[:] = typical
            self.seen[:] = seen
