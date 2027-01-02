import pytest

from paranam import gpu_runtime, legacy_gpu_cleanup
from paranam.installer_gpu import configure


# GPU support is the bundled cpugrad backend: there is no downloadable
# torch/CUDA runtime to reuse, fetch, cancel or fail on, and no setup
# choice to remember (nothing reads gpu_runtime.choice_made() any more;
# the training device is chosen per project). The installer cleans up
# obsolete runtimes and reports ready without downloading a replacement.
@pytest.fixture(autouse=True)
def legacy_runtime_must_not_be_touched(monkeypatch):
    monkeypatch.setattr(legacy_gpu_cleanup, "remove_legacy_gpu_runtime", lambda: None)
    for name in ("ready", "install", "remember_choice", "cleanup_obsolete"):
        monkeypatch.setattr(
            gpu_runtime,
            name,
            lambda *a, _name=name: pytest.fail(
                f"bundled cpugrad installer must not call gpu_runtime.{_name}"
            ),
        )


@pytest.mark.parametrize("selected", [True, False])
@pytest.mark.parametrize("cancelled", [False, True])
def test_installer_reports_bundled_cpugrad_ready_without_download_or_choice(
    tmp_path, capsys, selected, cancelled
):
    cancel_path = tmp_path / "cancel" if cancelled else None
    if cancelled:
        cancel_path.touch()
    assert configure(selected, cancel_path) == 0
    assert capsys.readouterr().out == (
        "PNGPU|1000|cpugrad GPU/CPU training support is ready\n"
    )


def test_installer_default_invocation_is_ready(capsys):
    assert configure(True) == 0
    assert (
        "PNGPU|1000|cpugrad GPU/CPU training support is ready"
        in capsys.readouterr().out
    )
