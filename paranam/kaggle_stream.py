"""Read the pinned official Kaggle SSE API without blocking the queue worker."""
import json
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time


def event_text(data):
    return data if data.endswith("\n") else data + "\n"


def decode_log_blob(content):
    """Kaggle's persisted logs can be a JSON array of SSE-shaped events."""
    if not content.lstrip().startswith(("[", "{")):
        return content
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return content
    entries = payload if isinstance(payload, list) else [payload]
    if not entries or not all(isinstance(item, dict) and "data" in item for item in entries):
        return content
    return "".join(event_text(item["data"]) for item in entries if isinstance(item["data"], str))


def _events(reference):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    yield from api.kernels_logs_stream(reference)


class KaggleLogStream:
    def __init__(self, reference, source=_events):
        self.reference = reference
        self.source = source
        self.pending = Queue(maxsize=1024)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.last_data = time.monotonic()
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.cursor = 0
        self.previous = None
        self.replay_prefix = ""
        self.snapshot = None

    def start(self):
        self.thread.start()

    def _receive(self):
        # The official endpoint replays events from the beginning on reconnect.
        # Count all events, including those without a data field.
        seen = failures = 0
        try:
            while not self.stop.is_set() and failures < 3:
                before = seen
                try:
                    for index, event in enumerate(self.source(self.reference)):
                        if self.stop.is_set():
                            return
                        if index < seen:
                            continue
                        data = event.get("data")
                        if isinstance(data, str):
                            while not self.stop.is_set():
                                try:
                                    self.pending.put(data, timeout=.2)
                                    break
                                except Full:
                                    pass
                            self.last_data = time.monotonic()
                        seen = index + 1
                    return
                except (Exception, SystemExit):
                    failures = failures + 1 if seen == before else 0
                    if self.stop.wait(2):
                        return
        finally:
            self.done.set()

    def drain(self, job):
        from .remote_training import PROGRESS_LINE, _append_log, _read_kaggle_metrics
        import re
        job = Path(job)
        if self.snapshot is None:
            self.snapshot = job / "remote-output.log"
            self.previous = self.snapshot.read_bytes().decode("utf-8", errors="replace") if self.snapshot.exists() else ""
        data = []
        while True:
            try:
                item = self.pending.get_nowait()
            except Empty:
                break
            data.append(event_text(item))
        if not data:
            return
        tail = "".join(data)
        # On app retry, suppress the already persisted prefix of the replay.
        if self.previous:
            self.replay_prefix += tail
            if self.previous.startswith(self.replay_prefix):
                return
            if self.replay_prefix.startswith(self.previous):
                tail = self.replay_prefix[len(self.previous):]
            else:
                # The log representation changed (e.g. polling to SSE).
                # Prefer the live progress and avoid replaying the old history.
                tail = "".join(data)
            self.previous = ""
            self.replay_prefix = ""
        if tail:
            try:
                with self.snapshot.open("ab") as stream:
                    stream.write(tail.encode("utf-8"))
            except OSError:
                pass
            visible = re.sub(r"PARANAM_PROGRESS [^\r\n]*(?:\r?\n|$)", "", tail)
            if visible:
                _append_log(job, visible)
            _read_kaggle_metrics(job, tail)

    def unavailable(self):
        # No SDK network timeout is imposed by v2.2.5. A silent or blocked
        # stream cannot prevent periodic status and fallback log requests.
        return (self.done.is_set() and self.pending.empty()
                or time.monotonic()-self.last_data > 25.)

    def close(self):
        self.stop.set()
        # A blocked SSE HTTP read must not delay worker termination.
        # The daemon has no access to the job files or queue state.
