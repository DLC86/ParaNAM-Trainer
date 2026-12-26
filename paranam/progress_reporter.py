"""Local elapsed heartbeat for native and remote training workers.

Telemetry writes are serialized with the heartbeat. Sharing violations must
not interrupt a batch, and remote elapsed time never replaces the local clock.
"""
from pathlib import Path
import threading
import time

class ProgressReporter:
    def __init__(self, job, reader, writer, warn):
        self.path = Path(job) / "progress.json"
        # Always ask the reader, even when the file is missing: a
        # recovery-aware reader rebuilds progress from a surviving
        # checkpoint in that case too. Plain readers raise
        # FileNotFoundError (or return None) for a fresh job.
        try:
            self.data = reader(self.path) or {}
        except FileNotFoundError:
            self.data = {}
        # progress.json schema invariant: consumers (validator, queue UI,
        # device transfer) read completed_epoch unconditionally; a fresh
        # or pre-epoch paused job has completed zero epochs.
        self.data.setdefault("completed_epoch", 0)
        self.writer = writer
        self.warn = warn
        self.start = time.monotonic() - float(self.data.get("elapsed") or 0)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.warned = False

    def write(self, **changes):
        with self.lock:
            now = time.monotonic()
            self.data.update(changes, elapsed=now-self.start, elapsed_sample_time=now)
            try:
                self.writer(self.path, self.data)
                self.warned = False
            except PermissionError:
                # The next heartbeat or batch retries the complete document.
                if not self.warned:
                    self.warn("Progress file temporarily locked; retrying without stopping training.")
                    self.warned = True

    def _heartbeat(self):
        while not self.stop_event.wait(1.):
            try:
                self.write()
            except OSError as error:
                self.warn(f"Progress heartbeat: {type(error).__name__}")

    def __enter__(self):
        self.write()
        self.thread.start()
        return self

    def __exit__(self, exc_type, *_):
        self.stop_event.set()
        self.thread.join()
        # Persist the terminal state, but never mask the original exception.
        if exc_type is None:
            with self.lock:
                self.writer(self.path, self.data)
        return False
