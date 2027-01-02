"""Worker control safe points and intermediate export request correlation."""
import json
import pytest
from paranam import gpugrad_model as gm
from paranam.native_training_control import TrainingControl
from paranam.native_training_state import TrainingSession


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_control_safe_points(library, tmp_path):
    control = TrainingControl(library, tmp_path)
    session = TrainingSession(library, 0, 0, 0, True)
    path = tmp_path / "command.json"
    for action, code in (("pause", 1), ("stop", 2)):
        write(path, {"action": action})
        foreground = control.decide(0, "foreground")
        assert (foreground.action, foreground.interrupt, foreground.drain) == (code, 1, 0)
        batch = control.decide(0, "batch", session=session)
        assert (batch.action, batch.interrupt, batch.drain) == (code, 1, 0)
    write(path, {"action": "switch_device"})
    assert not control.decide(0, "foreground").switch_device
    assert not control.decide(0, "batch", session=session).switch_device
    session.begin(0, 2)
    session.progress(2, 2, 0)
    session.finish()
    session.begin(1, 2)
    session.progress(1, 1, 0)  # newer epoch still uncommitted
    for action, code in (("pause", 1), ("stop", 2), ("switch_device", 3)):
        write(path, {"action": action})
        decision = control.decide(0, "batch", session=session)
        assert (decision.action, decision.drain, decision.interrupt, decision.switch_device) == (code, 1, int(code != 3), int(code == 3))
    assert control.decide(0, "boundary", session=session, limit=1).drain
    assert not control.decide(0, "boundary", session=session, limit=1).switch_device
    # Drain the previous validated snapshot, not the current partial epoch.
    session.commit(1, 2, 2)
    assert not control.decide(0, "batch", session=session).switch_device
    assert control.decide(0, "boundary", session=session, limit=2).switch_device
    assert control.decide(0, "between").switch_device
    write(path, {})
    assert control.epoch_target(17) == 17
    write(tmp_path / "epoch-target.json", {"epochs": 30})
    assert control.epoch_target(17) == 30


def test_control_static_recovery_and_precedence(library, tmp_path):
    calls = []
    documents = {"command.json": {}, "member-control.json": {"0": "paused", "1": "stopped"}}
    def reader(path, default):
        calls.append(path.name)
        return documents.get(path.name, default)
    control = TrainingControl(library, tmp_path, True, recovery_reader=reader)
    assert control.decide(0, "foreground").action == 1
    assert control.decide(1, "foreground").action == 2
    assert not control.decide(2, "foreground").interrupt
    documents["command.json"] = {"action": "stop"}
    calls.clear()
    assert control.decide(0, "foreground").action == 2
    assert calls == ["command.json"]
    documents["command.json"] = {"action": "other"}
    assert not control.decide(0, "foreground").interrupt


def test_control_export_request_identity(library, tmp_path):
    control = TrainingControl(library, tmp_path)
    request = tmp_path / "export-request.json"
    result = tmp_path / "export-result.json"
    first = str(tmp_path / "Carmelò 🎸.pnam")
    assert control.export_request() is None
    write(request, {"id": "first", "path": first})
    assert control.export_request() == first
    # UI can replace the request before the older export completes.
    second = str(tmp_path / "second.pnam")
    write(request, {"id": "second", "path": second})
    control.export_result(True)
    assert json.loads(result.read_text(encoding="utf-8")) == {"id": "first", "ok": True, "path": first}
    assert control.export_request() == second
    control.export_result(False, "unavailable")
    assert json.loads(result.read_text(encoding="utf-8")) == {"id": "second", "ok": False, "error": "unavailable"}
    assert control.export_request() is None
