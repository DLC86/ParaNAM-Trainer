"""GUI and frozen-worker entry point. No user-facing command line is required."""

import multiprocessing
import os
import sys
from pathlib import Path


def main():
    multiprocessing.freeze_support()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault(
        "NUMBA_CACHE_DIR", str(Path.home() / ".cache" / "paranam" / "numba")
    )
    if sys.platform == "win32":
        os.environ.setdefault("SD_ENABLE_ASIO", "1")
    args = sys.argv[1:]
    if args and args[0] == "--checkpoint-esr":
        from .checkpoint_esr import run
        return run(args[1], args[2])
    if args and args[0] == "--hardware-benchmark":
        from .hardware_optimization import run
        return run(args[1])
    if args and args[0] == "--apply-update":
        from .update_install import apply_update

        return apply_update(args[1])
    if args and args[0] == "--gpu-probe":
        from .gpu_runtime import write_probe

        return write_probe(args[1])
    if args and args[0] == "--install-gpu":
        from .gpu_runtime import install

        result = Path(args[1]) if len(args) > 1 else None
        try:
            data = install()
            if result:
                import json

                result.write_text(json.dumps({**data, "ok": True}), encoding="utf-8")
            return 0
        except Exception as error:
            if result:
                import json
                import traceback

                result.write_text(
                    json.dumps(
                        dict(
                            ok=False, error=str(error), traceback=traceback.format_exc()
                        )
                    ),
                    encoding="utf-8",
                )
            return 1
    if args and args[0] == "--configure-installation":
        from .installer_gpu import configure

        cancel = (
            args[args.index("--cancel-file") + 1] if "--cancel-file" in args else None
        )
        return configure("--with-nvidia" in args, cancel)
    if args and args[0] == "--vulkan-check":
        from .vulkan_driver import main as vulkan_check

        return vulkan_check(args[1:])
    if args and args[0] == "--kaggle-cli":
        from .cloud_accounts import kaggle_cli_worker

        return kaggle_cli_worker(Path(args[1]), args[2:])
    if args and args[0] == "--kaggle-login":
        from .cloud_accounts import kaggle_login_worker

        return kaggle_login_worker(Path(args[1]))
    if args and args[0] == "--remote-training":
        from .cloud_accounts import diagnostic
        from .remote_training import _progress, colab_notebook, prepare, run_kaggle, remote_progress

        provider, job = args[1], Path(args[2]).resolve()
        with remote_progress(job):
            try:
                if provider == "colab":
                    package = prepare(job)
                    colab_notebook(package.with_name("ParaNAM-Colab.ipynb"))
                    _progress(job, status="awaiting_colab",
                              message="Open the Colab package from the queue row and run the notebook.")
                elif provider == "kaggle":
                    run_kaggle(job)
                elif provider == "colab_auto":
                    from .colab_backend import run_colab

                    run_colab(job)
                else:
                    raise ValueError(f"Unknown training provider: {provider}")
                return 0
            except (Exception, SystemExit) as error:
                if provider == "colab_auto":
                    from .colab_backend import ColabJobError

                    message = str(error) if isinstance(error, ColabJobError) else (
                        "Colab: " + diagnostic(error) + ". Retry to reconnect, or "
                        "disconnect the runtime in Colab Manage sessions."
                    )
                elif provider == "kaggle" and isinstance(error, RuntimeError) and str(error).startswith("Kaggle "):
                    # Our bundled adapter already returns a credential-free diagnostic.
                    message = str(error)
                else:
                    message = provider + ": " + diagnostic(error)
                _progress(job, status="failed", message=message)
                return 1
    if args and args[0] == "--train-worker":
        import contextlib
        import traceback

        job = Path(args[1]).resolve()
        with (job / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                from .training_log import member_marker
                print(member_marker(-1), end="", flush=True)
                try:
                    import json
                    preferences = json.loads((job / "spec.json").read_text(encoding="utf-8")).get("preferences", {})
                    from .fast_cpu_options import BOLT_DEVICE, NATIVE_TRAINING_DEVICES, VULKAN_TRAINING_DEVICES
                    if preferences.get("device") == BOLT_DEVICE:
                        from .bolt_training import run as run_bolt
                        run_bolt(job)
                        return 0
                    if preferences.get("device") in NATIVE_TRAINING_DEVICES:
                        from .fast_cpu_training import run, VulkanUnavailable
                        try:
                            if preferences.get("device") in VULKAN_TRAINING_DEVICES:
                                run(job, require_vulkan=True)
                            else:
                                run(job)
                        except VulkanUnavailable as error:
                            if "--automatic-vulkan" in args:
                                print(f"Automatic: {error}; returning to queue for fallback.", flush=True)
                                return 76
                            raise
                        return 0
                    from .training_environment import prepare_worker_environment

                    prepare_worker_environment(job)
                    if "--gpu-runtime" in args:
                        from . import gpu_runtime

                        gpu_runtime.activate()
                        if not gpu_runtime.can_compute()[0]:
                            if "--require-gpu" in args:
                                if preferences.get("device") == "auto":
                                    print("Automatic: GPU startup probe failed; returning to queue.", flush=True)
                                    return 75
                                raise RuntimeError("GPU unavailable. Retry with CPU or restore the GPU runtime.")
                            os.environ["PARANAM_FORCE_CPU"] = "1"
                    if "--require-gpu" in args:
                        import torch
                        if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
                            if preferences.get("device") == "auto":
                                print("Automatic: GPU is unavailable; returning to queue.", flush=True)
                                return 75
                            raise RuntimeError("GPU unavailable. Retry with CPU or restore the GPU runtime.")
                    from .training import run_job

                    run_job(job)
                    return 0
                except Exception as error:
                    traceback.print_exc()
                    from nam.capture.project import atomic_write_json
                    from .training import job_progress

                    from .recovery import is_blocked, RecoveryRequired
                    from filelock import Timeout

                    # A blocked recovery or a competing worker must not be
                    # replaced by a synthetic failure record. Keep the
                    # original damaged bytes and checkpoints for recovery.
                    if not isinstance(error, (RecoveryRequired, Timeout)):
                        progress = job_progress(job)
                        if not progress.get("recovery_required") and not is_blocked(job / "progress.json"):
                            progress.update(status="failed", message=str(error))
                            atomic_write_json(job / "progress.json", progress)
                    return 1
    if args and args[0] == "--queue-check":
        import json
        import time
        from PySide6.QtWidgets import QApplication
        from .queue_controller import QueueController
        from . import training

        app = QApplication.instance() or QApplication([])
        controller = QueueController(args[1])
        controller.start()
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            app.processEvents()
            controller.tick()
            if not controller.active_id and not any(
                e["state"] == "queued" for e in controller.store.entries()
            ):
                break
            time.sleep(0.02)
        if controller.process:
            controller.process.kill()
            controller.process.waitForFinished(10000)
        entries = controller.store.entries()
        result = dict(
            ok=bool(entries) and all(e["state"] == "completed" for e in entries),
            states=[e["state"] for e in entries],
            exports=[training.job_progress(e["job"]).get("export") for e in entries],
        )
        Path(args[2]).write_text(json.dumps(result), encoding="utf-8")
        return 0 if result["ok"] else 1
    if args and args[0] == "--model-stability":
        from .model_stability import worker

        code = worker(Path(args[1]), Path(args[2]))
        # This is an isolated, one-shot process. worker() has closed all
        # native model handles and atomically published its terminal report.
        # Avoid interpreter/atexit shutdown of imported native runtimes,
        # which can hang after the report is already available.
        os._exit(code)
    if args and args[0] == "--playback-check":
        import json
        import numpy as np
        from .playback import NativeModel, runtime_path

        report = Path(args[2])
        result = {"ok": False}
        try:
            for lite in (False, True):
                model = NativeModel(args[1], block_size=128, lite=lite)
                try:
                    values = [p["default"] for p in model.info["controls"]]
                    model.parameters(values)
                    output = model.process(
                        (0.05 * np.sin(np.arange(1024) * 0.03)).astype(np.float32)
                    )
                    if not np.isfinite(output).all():
                        raise ValueError("Native model produced non-finite samples")
                    result["lite" if lite else "full"] = dict(
                        controls=len(values), peak=float(np.abs(output).max())
                    )
                finally:
                    model.close()
            result.update(ok=True, library=runtime_path().name)
        except Exception as error:
            result["error"] = str(error)
        report.write_text(json.dumps(result), encoding="utf-8")
        return 0 if result["ok"] else 1
    if args and args[0] in ("--native-gui-smoke", "--cocoa-smoke"):
        from .native_gui_smoke import run
        return run(Path(args[1]))
    if args and args[0] == "--self-test":
        os.environ["PARANAM_DISABLE_UPDATE_CHECK"] = "1"
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w")
        if sys.stderr is None:
            sys.stderr = sys.stdout
        from .signals import verify_assets

        verify_assets()
        from .ir import verify_bundled_irs

        ir_count = verify_bundled_irs()
        from .preview import verify_bundled_previews

        verify_bundled_previews()
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        import json
        import torch
        import scipy.signal
        import sounddevice
        from nam.capture._native_duplex import capture_runtime
        from PySide6.QtWidgets import QApplication
        from .wizard import WizardWindow
        import paranam.wizard as wizard

        capture_runtime()
        if getattr(sys, "frozen", False):
            from .cloud_accounts import verify_cloud_clients

            assert sys.version_info[:2] == (3, 12)
            verify_cloud_clients()
        wizard.list_devices = lambda **kwargs: []
        os.environ["PARANAM_QUEUE_ROOT"] = str(
            Path(args[1]).resolve().parent / "self-test-queue"
        )
        app = QApplication.instance() or QApplication([])
        window = WizardWindow()
        window.close()
        # Exercise the fractional scheduler in the frozen binary as well as in
        # source tests, including state restoration across an LR boundary.
        import math
        from nam.train._lr_scheduler import UpdateCadenceLR, GroupUpdateCadenceLR

        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.004)
        interval = 62 * 2 / math.sqrt(2)
        scheduler = UpdateCadenceLR(optimizer, step_size=interval)
        for _ in range(math.ceil(interval) - 1):
            optimizer.step()
            scheduler.step()
        state = scheduler.state_dict()
        scheduler = UpdateCadenceLR(optimizer, step_size=1)
        scheduler.load_state_dict(state)
        optimizer.step()
        scheduler.step()
        assert scheduler.get_last_lr() == [0.004 * 0.994]
        parameters = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
        optimizer = torch.optim.Adam(
            [
                {"params": [parameters[0]], "lr": 0.004},
                {"params": [parameters[1]], "lr": 0.0004},
            ]
        )
        schedulers = [
            GroupUpdateCadenceLR(optimizer, 0, 1.5, 0.9),
            GroupUpdateCadenceLR(optimizer, 1, 3, 0.8),
        ]
        for _ in range(3):
            optimizer.step()
            for scheduler in schedulers:
                scheduler.step()
        assert math.isclose(optimizer.param_groups[0]["lr"], 0.004 * 0.9**2)
        assert math.isclose(optimizer.param_groups[1]["lr"], 0.0004 * 0.8)
        from nam.train._samplers import EpochShuffleSampler
        from .training_environment import apply_backend_flags

        sampler = EpochShuffleSampler(range(12), 938)
        sampler.set_epoch(2)
        expected = list(sampler)
        torch.rand(20)
        assert list(sampler) == expected
        apply_backend_flags({"learning": {"trainer": {"deterministic": True}}})
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.benchmark
        apply_backend_flags({"learning": {"trainer": {"benchmark": True}}})
        Path(args[1]).write_text(
            json.dumps(
                {
                    "ok": True,
                    "torch": torch.__version__,
                    "cuda": torch.cuda.is_available(),
                    "mps": torch.backends.mps.is_available(),
                    "architecture": "HyperA2",
                    "bundled_irs": ir_count,
                    "fractional_lr_cadence": True,
                    "independent_lr_cadences": True,
                    "deterministic_training": True,
                    "default_optimizer": window.advanced_fields[
                        "optimizer"
                    ].currentData(),
                    "validation_reference": "full",
                    "pages": window.pages.count(),
                }
            ),
            encoding="utf-8",
        )
        return 0
    # Always acquire before importing Qt, Torch or the training UI. The OS
    # releases the guard automatically after a crash; worker/CLI paths above
    # are intentionally exempt from the single-GUI restriction.
    from .single_instance import GuiInstanceGuard

    gui_guard = GuiInstanceGuard()
    if not gui_guard.acquire():
        return 0

    # The Start-menu shortcut runs the native launcher, while Qt windows
    # belong to the frozen child Core. Match their Windows taskbar identity
    # before creating any Qt windows, including the splash screen.
    from .windows_identity import set_windows_app_user_model_id

    set_windows_app_user_model_id()

    from PySide6.QtCore import Qt, QStandardPaths
    from PySide6.QtGui import QPixmap, QColor, QIcon
    from PySide6.QtWidgets import QApplication, QSplashScreen, QMessageBox

    app = QApplication(sys.argv)
    app.setOrganizationName("DLC86")
    app.setApplicationName("ParaNAM Trainer")
    from .signals import asset_path

    # Match the icon embedded in the Win32 launcher; retain the bundled
    # PNG fallback for other platforms and unfrozen development launches.
    window_icon_path = asset_path("TTSLogo.png")
    if sys.platform == "win32":
        windows_icon = asset_path("paranam.ico")
        if windows_icon.is_file():
            window_icon_path = windows_icon
    window_icon = QIcon(str(window_icon_path))
    if window_icon.isNull():
        window_icon = QIcon(str(asset_path("TTSLogo.png")))
    app.setWindowIcon(window_icon)
    pixmap = QPixmap(520, 230)
    pixmap.fill(QColor("#1b1b1b"))
    splash = QSplashScreen(pixmap)
    splash.showMessage(
        "ParaNAM Trainer\nLoading the capture and training engines…",
        Qt.AlignmentFlag.AlignCenter,
        QColor("#bf0000"),
    )
    splash.show()
    app.processEvents()
    # Windowed frozen apps have no stdout/stderr. Keep libraries that print happy,
    # and retain crash diagnostics in a standard per-user location.
    logs = (
        Path(
            QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.AppLocalDataLocation
            )
        )
        / "logs"
    )
    logs.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None:
        sys.stdout = (logs / "application.log").open("a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = sys.stdout
    try:
        from .wizard import WizardWindow
        from . import gpu_runtime

        if sys.platform != "darwin" and not gpu_runtime.choice_made():
            from .gpu_setup import show_setup

            splash.hide()
            show_setup()
            splash.show()

        window = WizardWindow()
        # Give the actual Qt top-level HWND an explicit taskbar icon too.
        window.setWindowIcon(window_icon)
        window.show()
        splash.finish(window)
        result = app.exec()
        if window._pending_update:
            from .update_install import launch_pending_update

            try:
                launch_pending_update(window._pending_update)
            except Exception as error:
                QMessageBox.critical(None, "Update could not start", str(error))
                return 1
        return result
    except Exception as error:
        import traceback

        traceback.print_exc()
        splash.close()
        QMessageBox.critical(None, "ParaNAM Trainer could not start", str(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
