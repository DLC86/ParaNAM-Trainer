"""A monotonic display clock, independent of worker-report delivery intervals."""

import time


class ElapsedClock:
    def __init__(self):
        self.key = None
        self.running = False
        self.base = self.started = 0.0
        self._running_clocks = {}

    def update(self, key, elapsed, running, now=None, *, sample_time=None):
        now = time.monotonic() if now is None else now
        elapsed = float(elapsed or 0)
        # Native/cloud workers publish a monotonic timestamp from this machine.
        # It is valid across processes, not across a machine reboot.
        if running and isinstance(sample_time, (int, float)) and 0 <= sample_time <= now:
            elapsed += now-sample_time
        if key != self.key or running != self.running:
            previous = self._running_clocks.get(key) if running else None
            if previous is not None:
                base, started = previous
                elapsed = max(elapsed, base+now-started)
            self.key, self.running = key, running
            self.base, self.started = elapsed, now
        elif not running:
            self.base, self.started = elapsed, now
        elif elapsed > self.value(now):
            self.base, self.started = elapsed, now
        if running:
            self._running_clocks[key] = (self.base, self.started)
        else:
            self._running_clocks.pop(key, None)
        return self.value(now)

    def value(self, now=None):
        now = time.monotonic() if now is None else now
        return max(0, self.base + (now - self.started if self.running else 0))
