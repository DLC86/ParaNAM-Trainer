import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PARANAM_DISABLE_UPDATE_CHECK", "1")

import pytest

from nam.capture.params import KnobSpec
from paranam.workspace import Workspace


@pytest.fixture
def workspace(tmp_path):
    ws = Workspace.create(tmp_path / "My rig", "My rig")
    ws.draft_controls = [KnobSpec("Gain", 0, 10).to_dict()]
    # Most existing regression tests target the historical Standard recording
    # window; test the new fresh-project Truncated default separately.
    ws.preferences.update(
        input_mode="standard",
        n_train=2,
        n_validation=1,
        corners=False,
        epochs=2,
        batch_size=1,
        device="cpu",
        cloud_training_engine="vulkan",  # Cloud always runs the cpugrad GPU backend.
        advanced_parametric={},
    )
    ws.generate_plan()
    return ws


@pytest.fixture
def cloud_cpugrad_library(tmp_path, monkeypatch):
    """Placeholder Linux cpugrad DSO for cloud bundle-preparation tests.

    The tests job builds no Linux GPU DSO: only the cloud-runtime /
    installer builds stage build/cloud-vulkan/libparanam_cpugrad.so
    (packaging/build_cpugrad.stage_cloud_library, chained from
    build_vulkan_a2) for source_bundle() to ship to Kaggle/Colab.
    prepare() must keep hard-failing without that library, so a cloud
    job is never uploaded only to die in the notebook; tests that
    exercise packaging, layout or submission therefore stage a
    non-empty placeholder through the library_files() seam
    source_bundle() already uses. The placeholder is never loaded:
    tests that run the worker stub the GPU probe/engine separately.
    """
    from paranam import cloud_vulkan

    library = tmp_path / cloud_vulkan.CPUGRAD_LIBRARY
    library.write_bytes(b"test placeholder: not a loadable cpugrad DSO")
    monkeypatch.setattr(cloud_vulkan, "library_files", lambda root: (library,))
    return library


@pytest.fixture(scope="session", autouse=True)
def cpugrad_cpu_engine_in_ci():
    """Build the cpugrad CPU DSO in CI when the job did not stage one.

    Queue-worker tests train on the real CPU backend, which is cpugrad;
    the tests job builds no DSO, so build CPU-only once per session
    (compat <format> shim covers older runner compilers). Local runs
    are untouched: developers use their installed bundle library.
    """
    if os.environ.get("CI") != "true":
        return
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if any((root / "paranam").glob("libparanam_cpugrad.*")):
        return
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "packaging/build_cpugrad.py", "--gpu", "OFF"],
        cwd=root,
        check=True,
    )


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings, QObject, Signal
    from paranam import wizard
    from paranam import settings_audio

    class FakeSettingsAudio(QObject):
        metered = Signal(float, float, float, float)
        input_metered = Signal(object)
        output_metered = Signal(object)
        failed = Signal(str)
        finished = Signal()

        def __init__(self, device, audio, rate, parent):
            super().__init__(parent)
            self.device, self.audio, self.rate = device, audio, rate
            self.test_signal = (False, 0.0)
            self.stopped = False

        def start(self):
            pass

        def idle_callback(self):
            return (lambda *_: None), []

        def set_test_signal(self, enabled, level):
            self.test_signal = (enabled, level)

        def stop(self):
            self.stopped = True
            self.test_signal = (False, 0.0)

        def wait(self, timeout):
            return True

    # GUI tests use synthetic interface indices; never open the user's hardware.
    monkeypatch.setattr(settings_audio, "SettingsAudioWorker", FakeSettingsAudio)
    monkeypatch.setattr(wizard.SounddeviceRecorder, "reserve", lambda *_args, **_kw: None)

    monkeypatch.setattr(wizard, "list_devices", lambda **kwargs: [])
    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(wizard, "QSettings", lambda *args: settings)
    instance = wizard.WizardWindow()
    yield instance
    instance.close()


@pytest.fixture(autouse=True)
def clear_recovery_events():
    from paranam.recovery import reset_session

    reset_session()
    yield
    reset_session()
