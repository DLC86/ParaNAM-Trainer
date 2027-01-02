"""Wall-clock batch throughput and remaining work, excluding pause downtime."""

from collections import deque
import math


class BatchTiming:
    def __init__(self, previous_batches=0, previous_seconds=0.):
        # Only the last committed epoch contributes after pause/resume.
        valid = previous_batches > 0 and math.isfinite(previous_seconds) and previous_seconds > 0
        self.previous_batches = int(previous_batches) if valid else 0
        self.previous_seconds = float(previous_seconds) if valid else 0.
        self.durations = deque()
        self.validation_times = deque()

    def record(self, seconds):
        if math.isfinite(seconds) and seconds > 0:
            self.durations.append(seconds)

    @property
    def seconds_per_batch(self):
        count, seconds = self.snapshot()
        return seconds / count if count else None

    def snapshot(self):
        return self.previous_batches + len(self.durations), self.previous_seconds + sum(self.durations)

    @property
    def iterations_per_second(self):
        return 1 / self.seconds_per_batch if self.seconds_per_batch else None

    def remaining(self, batches, validation_passes=0):
        if self.seconds_per_batch is None:
            return None
        validation = (
            sum(self.validation_times) / len(self.validation_times)
            if self.validation_times
            else 0
        )
        return (
            max(0, batches) * self.seconds_per_batch
            + max(0, validation_passes) * validation
        )
