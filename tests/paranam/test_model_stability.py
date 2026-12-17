import json
import numpy as np
import pytest

from paranam.model_stability import control_points, make_signal, measure, run_stability, signal_specs


def test_corner_and_switch_sampling_is_deterministic():
    controls = [dict(name=f"K{i}", min=0, max=10, default=5) for i in range(6)]
    points,count = control_points(controls,"Standard")
    assert count == 64 and len(points) == 81
    assert (0,)*6 in points and (10,)*6 in points and (5,)*6 in points
    assert points == control_points(controls,"Standard")[0]
    controls.append(dict(name="Mode",min=0,max=2,default=1,positions=["A","B","C"],position_values=[0,1,2]))
    controls.append(dict(name="Volume",min=0,max=10,default=0))
    points,count = control_points(controls,"Quick","Volume")
    assert count == 192 and len(points) < 25
    assert {p[-2] for p in points} == {0,1,2}
    assert (5,5,5,5,5,5,1,0) in points


def test_signal_and_classification():
    specs = signal_specs(48000,"Standard")
    assert len(specs) == 25
    for spec in specs:
        signal = make_signal(spec,48000,7000)
        assert signal.shape == (11096,) and signal.dtype == np.float32
        assert np.isfinite(signal).all() and np.abs(signal).max() <= 1
    assert measure([1.1])["status"] == "High output level"
    assert measure([3])["status"] == "Potential instability"
    assert measure([12])["status"] == "Severe instability"
    assert measure([float("nan"),1])["status"] == "Numerical failure"


class FakeModel:
    instances = []
    def __init__(self,path,sample_rate,block_size,lite=False):
        self.lite = lite
        self.info = dict(size_selection=True,sample_rate=48000,controls=[
            dict(name="Gain",min=0,max=10,default=5)])
        self.reset_count = 0
        self.closed = False
        self.instances.append(self)

    def parameters(self,values):
        self.values = values

    def reset(self):
        self.reset_count += 1

    def process(self,x):
        return x * (1 if self.lite else 30 if self.values[0]==10 else .5)

    def close(self):
        self.closed = True


def test_offline_stress_reports_both_sizes_and_preserves_source(tmp_path):
    path = tmp_path/"test.pnam"
    original = json.dumps(dict(architecture="Test",config=dict(receptive_field=6347),weights=[1]))
    path.write_text(original)
    FakeModel.instances.clear()
    result = run_stability(path,"Quick",factory=FakeModel)
    full,lite = result["branches"]
    assert full["status"] == "Severe instability"
    assert full["counts"]["above_severe"] > 0
    assert lite["status"] == "Passed"
    assert full["worst"][0]["controls"][0]["value"] == 10
    assert len(full["worst"][0]["output_waveform"]) == 4096
    assert result["preroll_samples"] >= 6346
    assert all(m.closed for m in FakeModel.instances)
    assert FakeModel.instances[1].reset_count == full["counts"]["tests"]
    assert path.read_text() == original
    json.dumps(result,allow_nan=False)


def test_native_stability_linear(tmp_path):
    from paranam.playback import runtime_path
    try:
        runtime_path()
    except RuntimeError:
        pytest.skip("Build the native playback engine first")
    path = tmp_path/"linear.nam"
    path.write_text(json.dumps(dict(version="0.5.4",architecture="Linear",sample_rate=48000,
                                    config=dict(receptive_field=1,bias=False),weights=[32.])))
    result = run_stability(path,"Quick")
    branch = result["branches"][0]
    assert branch["status"] == "Severe instability"
    assert branch["counts"]["tests"] == 7
    assert branch["worst"][0]["peak_dbfs"] == pytest.approx(20*np.log10(32),abs=.01)


def test_progress_reserves_completion_until_report_written(tmp_path, monkeypatch):
    from paranam import model_stability as stability
    path = tmp_path / "test.pnam"
    path.write_text(json.dumps(dict(architecture="Test", config=dict(receptive_field=1), weights=[1])))
    request = tmp_path / "request.json"
    request.write_text(json.dumps(dict(path=str(path), mode="Quick", warning=6, severe=20)))
    real_run = stability.run_stability
    monkeypatch.setattr(stability, "run_stability", lambda *args: real_run(*args, factory=FakeModel))
    assert stability.worker(request, tmp_path) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["ok"] and len(report["branches"]) == 2
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["done"] == 99 and progress["total"] == 100


def test_progress_write_retries_windows_sharing_violation(tmp_path, monkeypatch):
    from pathlib import Path
    from paranam.model_stability import _write_json
    original = Path.replace
    calls = []
    def replace(path, target):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError("sharing violation")
        return original(path, target)
    monkeypatch.setattr(Path, "replace", replace)
    target = tmp_path / "progress.json"
    _write_json(target, {"done": 1})
    assert json.loads(target.read_text()) == {"done": 1}
    assert len(calls) == 2


def test_dialog_displays_completed_worker_report_and_enables_export(qapp, tmp_path):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PySide6.QtCore import QProcess
    from paranam.model_stability_ui import StabilityDialog
    path = tmp_path / "test.pnam"
    path.write_text(json.dumps(dict(architecture="Test", config=dict(receptive_field=1), weights=[1])))
    result = run_stability(path, "Quick", factory=FakeModel)
    dialog = StabilityDialog(path)
    try:
        dialog.folder = TemporaryDirectory()
        (Path(dialog.folder.name) / "report.json").write_text(json.dumps(result, allow_nan=False))
        dialog.finished(0, QProcess.ExitStatus.NormalExit)
        assert dialog.report == result
        assert dialog.status.text().startswith("Check complete")
        assert "Full: Severe instability" in dialog.details.toPlainText()
        assert "Lite: Passed" in dialog.details.toPlainText()
        assert dialog.cases.count() > 0
        assert dialog.export_button.isEnabled()
        assert dialog.progress.value() == dialog.progress.maximum()
    finally:
        dialog.cleanup()


def test_dialog_missing_report_is_explicit_failure(qapp, tmp_path):
    from tempfile import TemporaryDirectory
    from PySide6.QtCore import QProcess
    from paranam.model_stability_ui import StabilityDialog
    dialog = StabilityDialog(tmp_path / "test.nam")
    try:
        dialog.folder = TemporaryDirectory()
        dialog.finished(1, QProcess.ExitStatus.CrashExit)
        assert dialog.report is None
        assert not dialog.export_button.isEnabled()
        assert "No report was written" in dialog.details.toPlainText()
        assert dialog.progress.value() == 0
    finally:
        dialog.cleanup()


@pytest.mark.parametrize("deliver_finished_signal", [True, False])
def test_dialog_delivers_report_before_worker_exit(qapp, tmp_path, deliver_finished_signal):
    import sys
    import time
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PySide6.QtCore import QProcess
    from PySide6.QtTest import QTest
    from paranam.model_stability_ui import StabilityDialog
    path = tmp_path / "test.pnam"
    path.write_text(json.dumps(dict(architecture="Test", config=dict(receptive_field=1), weights=[1])))
    result = run_stability(path, "Quick", factory=FakeModel)
    dialog = StabilityDialog(path)
    try:
        dialog.folder = TemporaryDirectory()
        dialog.process = QProcess(dialog)
        if deliver_finished_signal:
            dialog.process.finished.connect(dialog.finished)
        dialog.start_button.setEnabled(False)
        for field in (dialog.mode, dialog.warning, dialog.severe):
            field.setEnabled(False)
        dialog.process.start(sys.executable, ["-c", "import time; time.sleep(60)"])
        assert dialog.process.waitForStarted(5000)
        (Path(dialog.folder.name) / "report.json").write_text(json.dumps(result, allow_nan=False))
        dialog.poll()
        assert dialog.process.state() != QProcess.ProcessState.NotRunning
        assert dialog.report == result
        assert dialog.export_button.isEnabled()
        assert dialog.progress.value() == dialog.progress.maximum()
        assert not dialog.start_button.isEnabled()
        count = dialog.cases.count()
        dialog.poll()
        assert dialog.cases.count() == count
        dialog.report_received_at -= dialog.REPORT_EXIT_GRACE_SECONDS + 1
        dialog.poll()
        assert dialog.exit_kill_requested
        # Unlike waitForFinished(), the GUI event loop delivers queued Qt
        # signals and timer events. Exercise both normal signal delivery and
        # the timer fallback rather than assuming a synchronous UI update.
        dialog.timer.start()
        deadline = time.monotonic() + 5
        while (dialog.process.state() != QProcess.ProcessState.NotRunning
               or not dialog.start_button.isEnabled()) and time.monotonic() < deadline:
            QTest.qWait(20)
        assert dialog.process.state() == QProcess.ProcessState.NotRunning
        assert dialog.report == result
        assert dialog.start_button.isEnabled()
        assert all(field.isEnabled() for field in (dialog.mode, dialog.warning, dialog.severe))
        assert dialog.export_button.isEnabled()
        assert dialog.progress.value() == dialog.progress.maximum()
        assert dialog.cases.count() == count
        assert not dialog.timer.isActive()
    finally:
        dialog.cleanup()


def test_dialog_terminal_error_before_worker_exit(qapp, tmp_path):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PySide6.QtCore import QProcess
    from paranam.model_stability_ui import StabilityDialog
    dialog = StabilityDialog(tmp_path / "test.nam")
    try:
        dialog.folder = TemporaryDirectory()
        (Path(dialog.folder.name) / "report.json").write_text(json.dumps(dict(ok=False, error="native failure")))
        dialog.poll()
        assert dialog.report is None
        assert dialog.report_received_at is not None
        assert "native failure" in dialog.details.toPlainText()
        dialog.finished(1, QProcess.ExitStatus.CrashExit)
        assert "native failure" in dialog.details.toPlainText()
        assert not dialog.export_button.isEnabled()
    finally:
        dialog.cleanup()


def test_stability_cli_skips_interpreter_shutdown():
    import subprocess
    import sys
    script = """
import atexit
import sys
import time
from paranam import model_stability
from paranam.__main__ import main
model_stability.worker = lambda request, folder: 0
atexit.register(lambda: time.sleep(60))
sys.argv = ["paranam", "--model-stability", "request.json", "."]
main()
"""
    completed = subprocess.run([sys.executable, "-c", script], timeout=30)
    assert completed.returncode == 0
