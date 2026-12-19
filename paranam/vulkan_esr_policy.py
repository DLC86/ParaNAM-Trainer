"""Adaptive ESR placement for Vulkan training (no GPU or torch dependency)."""
from dataclasses import dataclass


@dataclass
class _Timing:
    gpu: bool = False
    cpu_wait: float = 0.0
    slow: int = 0
    gpu_runs: int = 0
    cooldown: int = 0
    gpu_seconds: float | None = None


class ESRPlacement:
    """Compare *unhidden* CPU wait with GPU evaluation wall time.

    Maintain separate estimates for validation-only and validation + Train ESR.
    Only record waits following a full overlapping training epoch, never the
    final drain or a pause. Probe GPU after repeated significant waits, then
    re-probe the CPU periodically. No in-flight evaluation is abandoned.
    """

    def __init__(self):
        self._timings = {False: _Timing(), True: _Timing()}

    def use_cpu(self, train_esr):
        state = self._timings[train_esr]
        return not state.gpu or state.gpu_runs >= 5

    def observe_cpu(self, train_esr, wait, training_seconds):
        state = self._timings[train_esr]
        wait = max(0.0, wait)
        if state.gpu:  # CPU re-probe after several GPU evaluations
            state.cpu_wait = wait
            state.gpu_runs = 0
            if wait <= .8 * (state.gpu_seconds if state.gpu_seconds is not None else float("inf")):
                state.gpu = False
                state.slow = 0
                state.cooldown = 2
                return "CPU"
            return None
        if state.cooldown:
            state.cooldown -= 1
            return None
        # Ignore scheduler jitter and small waits relative to the epoch.
        if wait < max(.05, .1 * training_seconds):
            state.slow = 0
            state.cpu_wait = 0.0
            return None
        state.cpu_wait = wait if state.slow == 0 else .5 * (state.cpu_wait + wait)
        state.slow += 1
        if state.slow >= 2 or wait >= max(.25, training_seconds):
            state.gpu = True
            state.gpu_runs = 0
            return "GPU probe"
        return None

    def observe_gpu(self, train_esr, elapsed):
        state = self._timings[train_esr]
        state.gpu_seconds = elapsed if state.gpu_seconds is None else .5 * (elapsed + state.gpu_seconds)
        state.gpu_runs += 1
        # Keep the GPU only when its fully exposed cost beats the CPU's
        # exposed wait by a meaningful margin. Otherwise retry CPU.
        if state.gpu_runs == 1 and state.gpu_seconds >= .85 * state.cpu_wait:
            state.gpu = False
            state.slow = 0
            state.cooldown = 5
            return "CPU"
        return None
