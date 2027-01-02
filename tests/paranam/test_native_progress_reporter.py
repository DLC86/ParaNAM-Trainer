"""Native heartbeat keeps the existing worker progress protocol."""
import json
import time
import pytest
from paranam import gpugrad_model as gm
from paranam.native_progress_reporter import NativeProgressReporter


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def test_heartbeat_resume_and_terminal(library, tmp_path):
    path = tmp_path / "progress.json"
    calls = []
    def reader(p):
        calls.append(p)
        return {"elapsed": "12.5", "nested": {"a": 1, "b": 2}}
    reporter = NativeProgressReporter(library, tmp_path, reader, pytest.fail)
    assert calls == [path] and not path.exists()
    assert reporter.data["completed_epoch"] == 0
    assert "absent" not in reporter.data
    with reporter:
        reporter.write(status="running", nested={"b": 3}, eta=None)
        assert reporter.data["nested"] == {"b": 3}
        assert reporter.data["eta"] is None
        before = json.loads(path.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            time.sleep(.1)
            after = json.loads(path.read_text(encoding="utf-8"))
            if after["elapsed"] > before["elapsed"] + .5:
                break
        assert after["elapsed"] > before["elapsed"] + .5
        assert after["elapsed"] >= 13
        assert abs(after["elapsed_sample_time"] - time.monotonic()) < 2
        reporter.write(status="paused", completed_epoch=2)
    terminal = path.read_bytes()
    time.sleep(1.1)
    assert path.read_bytes() == terminal
    assert json.loads(terminal)["status"] == "paused"


def test_recovery_reader_and_exception_shutdown(library, tmp_path):
    path = tmp_path / "progress.json"
    def missing(p):
        assert p == path
        raise FileNotFoundError(p)
    reporter = NativeProgressReporter(library, tmp_path, missing, pytest.fail)
    with pytest.raises(RuntimeError, match="training exception"):
        with reporter:
            reporter.write(status="running")
            raise RuntimeError("training exception")
    terminal = path.read_bytes()
    time.sleep(1.1)
    assert path.read_bytes() == terminal
    assert json.loads(terminal)["completed_epoch"] == 0
