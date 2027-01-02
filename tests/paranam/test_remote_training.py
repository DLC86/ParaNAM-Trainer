import json
from pathlib import Path
import zipfile

import pytest

from paranam import remote_training as remote
from paranam.training_queue import TrainingQueue
from tests.paranam.test_training import ready


def _result(path, identifier, *, static=False):
    extension = ".nam" if static else ".pnam"
    with zipfile.ZipFile(path, "w") as archive:
        name = f"models/0{extension}"
        archive.writestr(name, json.dumps({
            "architecture": "SlimmableContainer" if static else "ParametricSlimmableContainer",
            "config": {}, "metadata": {"name": "Remote rig"}, "weights": [],
        }))
        archive.writestr("manifest.json", json.dumps({
            "id": identifier, "models": [name], "progress": {"epoch": 2, "resume_available": True},
        }))


def test_colab_package_and_result_are_bound_to_queue_instance(workspace, tmp_path, cloud_cpugrad_library):
    ready(workspace)
    workspace.preferences["device"] = "colab"
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    job = Path(entry["job"])
    bundle = remote.prepare(job)
    with zipfile.ZipFile(bundle) as archive:
        assert archive.read("instance-id.txt").decode() == entry["id"]
        spec = json.loads(archive.read("spec.json"))
        assert spec["project"] == "project"
        assert spec["models_directory"] == "models"
        assert "project/capture_project.json" in archive.namelist()
        for row in spec["data"]["train"]:
            assert f"project/{row['y_path']}" in archive.namelist()
    notebook = job / "remote" / "ParaNAM-Colab.ipynb"
    remote.colab_notebook(notebook)
    code = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][1]["source"])
    compile(code, "<colab>", "exec")
    result = tmp_path / "result.zip"
    _result(result, "someone-else")
    with pytest.raises(ValueError, match="does not belong"):
        remote.import_result(job, result)
    _result(result, entry["id"])
    remote.import_result(job, result)
    progress = remote._read(job / "progress.json")
    assert progress["status"] == "completed" and progress["epoch"] == 2
    assert Path(progress["export"]).suffix == ".pnam"
    assert not progress.get("resume_available")


def test_prepare_refuses_cloud_bundle_without_cpugrad_library(workspace, tmp_path, monkeypatch):
    # The cloud_cpugrad_library fixture is test-only staging: a real
    # installation without the Linux cpugrad GPU library (no staged
    # build/cloud-vulkan DSO and no bundled paranam-source.zip) must
    # hard-fail in prepare(), before anything is uploaded to
    # Kaggle/Colab, with no CPU/PyTorch fallback bundle produced.
    from paranam import cloud_vulkan

    bundled = Path(remote.__file__).with_name("paranam-source.zip")
    if bundled.is_file() and cloud_vulkan.bundle_has_cpugrad(bundled):
        pytest.skip("bundled paranam-source.zip carries the real cloud library")
    monkeypatch.setattr(cloud_vulkan, "library_files", lambda root: ())
    ready(workspace)
    workspace.preferences["device"] = "kaggle"
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    job = Path(entry["job"])
    with pytest.raises(ValueError, match="does not include the Linux cpugrad GPU training library"):
        remote.prepare(job, flat_source=True)
    assert not (job / "remote" / remote.INPUT).exists()


@pytest.mark.parametrize("provider", ["kaggle", "colab_auto", "colab"])
def test_remote_worker_trains_from_relocated_bundle(
        workspace, tmp_path, monkeypatch, provider, cloud_cpugrad_library):
    # The tests job has no Linux cpugrad GPU DSO or GPU, so the engine
    # itself is stubbed at the same seams remote_worker uses; real
    # probe/training coverage lives in the gpugrad tests. What this
    # test owns is the relocated bundle contract: prepare() ships the
    # cloud library, the worker rebases the spec onto the relocated
    # project, probes the GPU before training (never a CPU/PyTorch
    # fallback), and the result zip imports back into the queue job.
    from paranam import cloud_vulkan, fast_cpu_training, remote_worker
    from paranam.a2_flavors import flavor_for
    from paranam.export_metadata import training_provenance
    from tests.paranam.test_training import tiny_job

    job = tiny_job(workspace, monkeypatch)
    instance = {"id": "test-relocation"}
    remote._write(job / "instance.json", instance)
    spec = remote._read(job / "spec.json")
    spec["models_directory"] = str(tmp_path / "imported")
    spec["preferences"]["device"] = provider
    remote._write(job / "spec.json", spec)
    bundle = remote.prepare(job)
    cloud = tmp_path / "relocated"
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(cloud)
        with zipfile.ZipFile(cloud / "source.zip") as source:
            assert f"paranam/{cloud_vulkan.CPUGRAD_LIBRARY}" in source.namelist()

    calls = []

    def probe():
        calls.append("probe")

    def run_engine(worker_job):
        calls.append("train")
        bound_spec = remote._read(worker_job / "spec.json")
        assert Path(bound_spec["project"]) == cloud / "project"
        assert Path(bound_spec["models_directory"]) == cloud / "models"
        # Legacy "colab" (manual notebook) migrates onto the four-device
        # model in the worker: the bound spec carries canonical
        # "colab_auto" (menu label "Colab"), never a fifth device.
        assert bound_spec["preferences"]["device"] == (
            "colab_auto" if provider == "colab" else provider)
        model = {
            "architecture": ("ParametricSlimmableContainer"
                             if flavor_for(bound_spec) == "packed" else "HyperA2"),
            "config": {}, "weights": [],
            "metadata": {"name": "Remote rig",
                         "training": training_provenance(bound_spec)},
        }
        export = cloud / "models" / "0.pnam"
        export.parent.mkdir(parents=True, exist_ok=True)
        remote._write(export, model)
        remote._write(worker_job / "progress.json", {
            "status": "completed", "epoch": 2, "exports": [str(export)],
        })

    monkeypatch.setattr(cloud_vulkan, "probe_compute", probe)
    monkeypatch.setattr(fast_cpu_training, "run", run_engine)
    # Even if the desktop test environment has sounddevice installed, the
    # actual relocated training worker must not attempt to import it.
    import builtins
    original_import = builtins.__import__

    def no_audio_driver(name, *args, **kwargs):
        if name.split(".")[0] == "sounddevice":
            raise ModuleNotFoundError("sounddevice is unavailable in headless training")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", no_audio_driver)
        remote_worker.main(cloud)
    assert calls == ["probe", "train"]
    remote.import_result(job, cloud / remote.RESULT)
    progress = remote._read(job / "progress.json")
    assert progress["status"] == "completed"
    assert Path(progress["export"]).parent == tmp_path / "imported"
    imported = remote._read(Path(progress["export"]))
    with zipfile.ZipFile(cloud / remote.RESULT) as archive:
        original = json.loads(archive.read("models/0.pnam"))
    assert imported["weights"] == original["weights"]
    assert imported["metadata"]["training"] == original["metadata"]["training"]
    summary = imported["metadata"]["training"]
    assert summary["backend"] == ("cpugrad (Kaggle)" if provider == "kaggle" else "cpugrad (Colab)")
    assert {"waveform_loss", "mrstft_weight"} <= summary.keys()


def test_kaggle_private_submit_and_reconnect_reuse_the_same_version(workspace, tmp_path, monkeypatch, cloud_cpugrad_library):
    monkeypatch.setenv("PARANAM_KAGGLE_BATCH", "1")
    ready(workspace)
    workspace.preferences.update(device="kaggle", kaggle_username="test-user")
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    job = Path(entry["job"])
    result = tmp_path / "result.zip"
    _result(result, entry["id"])
    calls = []

    def cli(*args, **kwargs):
        calls.append(args[:2])
        if args[:2] == ("datasets", "create"):
            assert "--public" not in args
            metadata = remote._read(Path(args[3]) / "dataset-metadata.json")
            assert metadata["id"].startswith("test-user/paranam-")
            with zipfile.ZipFile(Path(args[3]) / remote.INPUT) as archive:
                assert "source.zip" not in archive.namelist()
                assert "source/paranam/remote_worker.py" in archive.namelist()
                assert "source/nam/__init__.py" in archive.namelist()
        elif args[:2] == ("datasets", "status"):
            return "ready"
        elif args[:2] == ("kernels", "push"):
            folder = Path(args[3])
            metadata = remote._read(folder / "kernel-metadata.json")
            assert metadata["is_private"] is True
            assert metadata["enable_gpu"] is True and metadata["enable_tpu"] is False
            assert metadata["machine_shape"] == "NvidiaTeslaT4"
            assert metadata["docker_image_pinning_type"] == "latest"
            assert "docker_image" not in metadata
            assert metadata["dataset_sources"][0].startswith("test-user/paranam-")
            assert metadata["id"] != metadata["dataset_sources"][0]
            compile((folder / "train.py").read_text(encoding="utf-8"), "<kaggle>", "exec")
            return "Kernel version 3 successfully pushed."
        elif args[:2] == ("kernels", "status"):
            assert args[2].endswith("/3")
            return f'{args[2]} has status "KernelWorkerStatus.COMPLETE"'
        elif args[:2] == ("kernels", "logs"):
            return ""
        elif args[:2] == ("kernels", "output"):
            assert args[2].endswith("/3")
            (Path(args[4]) / remote.RESULT).write_bytes(result.read_bytes())
        else:
            pytest.fail(f"Unexpected Kaggle call: {args}")

    monkeypatch.setattr(remote, "_cli", cli)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    remote.run_kaggle(job)
    remote.run_kaggle(job)
    assert calls.count(("datasets", "create")) == calls.count(("kernels", "push")) == 1
    assert calls.count(("kernels", "output")) == 2


def test_queue_dispatches_kaggle_while_local_worker_is_running(window, workspace, monkeypatch):
    from paranam import queue_controller

    ready(workspace)
    controller = window.queue_controller
    workspace.preferences["device"] = "cpu"
    local = controller.store.add(workspace)
    workspace.preferences.update(device="kaggle", kaggle_username="test-user")
    cloud = controller.store.add(workspace)
    started = []

    class Process(queue_controller.QProcess):
        def start(self, command, args):
            started.append(list(args))

    monkeypatch.setattr(queue_controller, "QProcess", Process)
    controller.start()
    assert controller.active_id == local["id"]
    assert controller.remote_ids["kaggle"] == cloud["id"]
    assert any("--train-worker" in command for command in started)
    assert any("--remote-training" in command for command in started)
    window.refresh_queue()
    table = window.queue_table
    assert table.horizontalHeaderItem(3).text() == "Device"
    assert [table.item(row, 3).text() for row in range(2)] == ["CPU", "Kaggle"]
    controller._finish_local("cpu", 1, local["id"])
    assert not controller.is_local_active(local["id"])
    assert controller.remote_ids["kaggle"] == cloud["id"]
    controller._finish_remote("kaggle", 1)


@pytest.mark.parametrize("configured,progress,label", [
    # Four-device model: GPU, CPU, Kaggle, Colab.  Legacy values map onto it.
    ("auto", {"device_name": "Vulkan GPU (RTX 4060)"}, "GPU"),
    ("auto", {"device": "cpu"}, "CPU"), ("fast_cpu", {}, "CPU"),
    ("cpu", {}, "CPU"), ("gpu", {}, "GPU"),
    ("colab", {}, "Colab"), ("colab_auto", {}, "Colab"),
    ("kaggle", {"device_name": "Vulkan GPU (Tesla T4)"}, "Kaggle · GPU"),
    ("vulkan", {"device_name": "Vulkan GPU (RTX 4060)"}, "GPU"),
    ("moltenvk", {}, "GPU"), ("kosmickrisp", {}, "GPU"),
    ("gpu", {"device": "cpu"}, "CPU"),
])
def test_device_labels_show_actual_local_device_and_remote_provider(configured, progress, label):
    assert remote.device_label(configured, progress) == label


def test_bundled_kaggle_dispatch_uses_sdk_without_cli_parser():
    from types import SimpleNamespace
    from paranam.cloud_accounts import _kaggle_command
    class Api:
        def dataset_create_new(self, folder, **kwargs):
            assert kwargs == dict(public=False, quiet=True, convert_to_csv=False)
            return SimpleNamespace(status="ok")
        def kernels_push(self, folder, **kwargs):
            assert kwargs == {"acc": "NvidiaTeslaT4"}
            return SimpleNamespace(error=None, versionNumber=2)
    assert _kaggle_command(Api(), ["datasets", "create", "-p", "data"]) == "Private dataset submitted"
    assert _kaggle_command(Api(), ["kernels", "push", "-p", "kernel", "--accelerator", "NvidiaTeslaT4"]) == "Kernel version 2 successfully pushed."


def test_remote_diagnostic_does_not_log_credentials(tmp_path):
    from paranam.cloud_accounts import diagnostic
    from requests import Response, HTTPError
    response = Response()
    response.status_code = 403
    try:
        raise HTTPError("https://example.com/?token=PRIVATE", response=response)
    except HTTPError as error:
        message = diagnostic(error)
    assert "HTTP 403" in message and "PRIVATE" not in message
    remote._progress(tmp_path, status="failed", message=message)
    assert "HTTP 403" in (tmp_path / "worker.log").read_text()


def test_cloud_progress_retains_batch_throughput_and_local_elapsed(tmp_path):
    from paranam.remote_training import remote_progress, report_remote_metrics
    with remote_progress(tmp_path):
        report_remote_metrics(tmp_path, dict(epoch=1, epochs=20, elapsed=400,
                              batch_fraction=.4, iterations_per_second=7.5,
                              train_batches=100, batches_completed=40), "Colab")
    progress = remote._read(tmp_path / "progress.json")
    assert progress["remote_elapsed"] == 400
    assert 0 <= progress["elapsed"] < 400
    assert progress["batch_fraction"] == .4
    assert progress["iterations_per_second"] == 7.5
    assert "7.50 it/s" in (tmp_path / "worker.log").read_text()


def test_remote_log_preserves_local_stages_and_filters_protocol(tmp_path):
    remote._progress(tmp_path, status="running", message="Uploading")
    remote.sync_remote_log(tmp_path, "started\nPARANAM_PROGRESS {}\n")
    remote.sync_remote_log(tmp_path, "started\nPARANAM_PROGRESS {}\nfinished\n")
    log = (tmp_path / "worker.log").read_text()
    assert "Uploading" in log and "finished" in log
    assert log.count("started") == 1 and "PARANAM_PROGRESS" not in log


def test_kaggle_conflict_reconnects_without_second_push(tmp_path, monkeypatch):
    calls = []
    def cli(*args, **kwargs):
        calls.append(args[:2])
        return 'job has status "KernelWorkerStatus.RUNNING"'
    monkeypatch.setattr(remote, "_cli", cli)
    assert remote._reconcile_kernel_conflict(tmp_path, "user/job",
                                             remote.KaggleRequestError("HTTP 409", 409))
    assert calls == [("kernels", "status")]


def test_kaggle_unresolved_conflict_is_not_blindly_resubmitted(tmp_path, monkeypatch):
    calls = []
    def cli(*args, **kwargs):
        calls.append(args[:2])
        raise remote.KaggleRequestError("HTTP 404", 404)
    monkeypatch.setattr(remote, "_cli", cli)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    with pytest.raises(remote.KaggleRequestError, match="No matching active/completed"):
        remote._reconcile_kernel_conflict(tmp_path, "user/job",
                                           remote.KaggleRequestError("HTTP 409", 409))
    assert calls == [("kernels", "status")] * 3


def test_kaggle_conflict_diagnostics_classify_without_logging_http_body():
    from requests import Response, HTTPError
    from paranam.cloud_accounts import kaggle_conflict_reason, http_status
    response = Response()
    response.status_code = 409
    response._content = b"Maximum batch GPU session count of 2 reached. private-token"
    error = HTTPError("conflict", response=response)
    assert http_status(error) == 409
    assert "concurrent-session" in kaggle_conflict_reason(error)
    assert "private-token" not in kaggle_conflict_reason(error)


def test_queue_runs_one_colab_and_one_kaggle_independently(window, workspace, monkeypatch):
    from paranam import queue_controller
    ready(workspace)
    controller = window.queue_controller
    entries = {}
    for provider in ("colab_auto", "kaggle", "colab_auto"):
        workspace.preferences.update(device=provider, kaggle_username="test-user")
        entry = controller.store.add(workspace)
        entries.setdefault(provider, []).append(entry)
    started = []
    class Process(queue_controller.QProcess):
        def start(self, command, args):
            started.append(list(args))
    monkeypatch.setattr(queue_controller, "QProcess", Process)
    controller.start()
    assert controller.remote_ids == {"colab": entries["colab_auto"][0]["id"],
                                     "kaggle": entries["kaggle"][0]["id"]}
    assert len(started) == 2
    assert controller.is_active(entries["kaggle"][0]["id"])
    controller._finish_remote("colab", 1)
    assert controller.remote_ids["kaggle"] == entries["kaggle"][0]["id"]
    controller.tick()
    assert controller.remote_ids["colab"] == entries["colab_auto"][1]["id"]
    controller._finish_remote("colab", 1)
    controller._finish_remote("kaggle", 1)


def test_kaggle_name_conflict_recovers_using_same_dataset(workspace, tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_KAGGLE_BATCH", "1")
    ready(workspace)
    workspace.preferences.update(device="kaggle", kaggle_username="test-user")
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    job = Path(entry["job"])
    dataset = "test-user/paranam-old"
    remote._write(job / remote.REMOTE_METADATA, dict(reference=dataset, title="paranam-old",
                  dataset_requested=True, kernel_requested=True))
    result = tmp_path / "result.zip"
    _result(result, entry["id"])
    pushes = []
    def cli(*args, **kwargs):
        if args[:2] == ("datasets", "status"):
            assert args[2] == dataset
            return "ready"
        if args[:2] == ("kernels", "status"):
            if not args[2].endswith("/4"):
                raise remote.KaggleRequestError("HTTP 404", 404)
            return f'{args[2]} has status "KernelWorkerStatus.COMPLETE"'
        if args[:2] == ("kernels", "list"):
            return "ref,title"
        if args[:2] == ("kernels", "push"):
            meta = remote._read(Path(args[3]) / "kernel-metadata.json")
            pushes.append(meta)
            assert meta["dataset_sources"] == [dataset] and meta["is_private"]
            if len(pushes) == 1:
                raise remote.KaggleRequestError("HTTP 409. Kaggle reports a notebook name or identifier conflict.", 409)
            return "Kernel version 4 successfully pushed."
        if args[:2] == ("kernels", "logs"):
            return ""
        if args[:2] == ("kernels", "output"):
            (Path(args[4]) / remote.RESULT).write_bytes(result.read_bytes())
            return ""
        pytest.fail(str(args))
    monkeypatch.setattr(remote, "_cli", cli)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    remote.run_kaggle(job)
    assert len(pushes) == 2 and pushes[0]["id"] != pushes[1]["id"]
    state = remote._read(job / remote.REMOTE_METADATA)
    assert state["reference"] == dataset and state["kernel_reference"] == pushes[1]["id"]


def test_cloud_log_preserves_carriage_returns_and_coalesces_normalized_epochs(tmp_path):
    from paranam.training_log import TrainingLog, epoch_line
    start = epoch_line(1, 2, "A2", .1, "Training", 9.5)
    middle = epoch_line(1, 2, "A2", .5, "Training", 9.5)
    end = epoch_line(1, 2, "A2", 1, "Validation ESR", 9.5) + " | Full=0.1"
    remote.sync_remote_log(tmp_path, "\r"+start)
    reader = TrainingLog(tmp_path / "worker.log")
    assert start in reader.read()
    remote.sync_remote_log(tmp_path, "\r"+start+"\r"+middle+"\n"+end+"\n")
    remote.report_remote_metrics(tmp_path, dict(epoch=1, epochs=2, batch_fraction=1, iterations_per_second=9.5), "Colab")
    rendered = reader.read()
    assert rendered.count("Epoch 1/2") == 1
    assert end in rendered


def test_kaggle_conflict_classifies_message_not_json_title_key():
    from requests import Response, HTTPError
    from paranam.cloud_accounts import kaggle_conflict_reason
    response = Response()
    response.status_code = 409
    response._content = b'{"title":"Conflict","message":"GPU quota exceeded"}'
    assert "quota limit" in kaggle_conflict_reason(HTTPError(response=response))
    response._content = b'{"title":"Conflict","message":"Unknown service error","slug":"abc"}'
    assert "name or identifier conflict" not in kaggle_conflict_reason(HTTPError(response=response))
    response._content = b'{"title":"Conflict","message":"The requested title is already in use"}'
    assert "name or identifier conflict" in kaggle_conflict_reason(HTTPError(response=response))


def test_kaggle_stream_replay_delivers_progress_without_duplicate_lines(tmp_path):
    from paranam.kaggle_stream import KaggleLogStream
    from paranam.training_log import TrainingLog, epoch_line
    calls = []
    first = epoch_line(1, 2, "A2", .1, "Training", 5.)
    last = epoch_line(1, 2, "A2", 1, "Validation ESR", 5.) + " | Full=0.1"
    def events(reference):
        calls.append(reference)
        yield {"data": first}
        if len(calls) == 1:
            raise ConnectionError("disconnected")
        yield {"data": remote.PROGRESS_LINE + '{"epoch":1,"epochs":2,"batch_fraction":1,"iterations_per_second":5}'}
        yield {"data": last}
    stream = KaggleLogStream("user/rig/1", events)
    stream.stop.wait = lambda timeout: False
    stream.start()
    stream.thread.join(5)
    stream.drain(tmp_path)
    assert len(calls) == 2 and stream.unavailable()
    assert remote._read(tmp_path / "progress.json")["iterations_per_second"] == 5
    log = TrainingLog(tmp_path / "worker.log").read()
    assert log.count("Epoch 1/2") == 1 and last in log
    assert remote.PROGRESS_LINE not in log
    stream.close()


def test_kaggle_existing_private_notebook_recovery_checks_job_dataset(tmp_path, monkeypatch):
    (tmp_path / "remote").mkdir()
    reference, dataset = "user/notebook", "user/data"
    def cli(*args, **kwargs):
        assert args[:2] == ("kernels", "pull")
        folder = Path(args[4])
        remote._write(folder / "kernel-metadata.json", dict(id=reference, id_no=42,
            title="notebook", is_private=True, dataset_sources=[dataset], code_file="train.py"))
        (folder / "train.py").write_text("run_paranam(bundles[0], work)\nparanam-result.zip")
    monkeypatch.setattr(remote, "_cli", cli)
    assert remote._owned_kernel_metadata(tmp_path, reference, dataset)["id_no"] == 42
    assert remote._owned_kernel_metadata(tmp_path, reference, "user/other-data") is None


@pytest.mark.parametrize("missing, engine", [(None, None), ("scipy", None), ("wavio", None), ("torch", None), (None, "pytorch")])
def test_cloud_bootstrap_without_desktop_audio_or_network(tmp_path, missing, engine):
    # Current contract: Kaggle/Colab always run the cpugrad GPU backend
    # through the single paranam.cloud_vulkan entry point, which probes
    # the NVIDIA Vulkan driver and then execs remote_worker, whose
    # probe_compute() hard-fails on a missing/CPU-only library before
    # any training. The model/checkpoint imports still require several
    # Python packages including wavio and CPU Torch if absent, but no
    # desktop audio dependency or CUDA installation; a saved legacy
    # cloud_training_engine="pytorch" migrates to the same entry point
    # instead of selecting a PyTorch worker.
    import subprocess
    from types import SimpleNamespace

    namespace = {}
    exec(compile(remote.BOOTSTRAP, "<cloud-bootstrap>", "exec"), namespace)
    calls = []
    checked = []
    source = tmp_path / "source"
    preferences = {"device": "kaggle"}
    if engine is not None:
        preferences["cloud_training_engine"] = engine
    remote._write(tmp_path / "spec.json", {"preferences": preferences})

    def find_spec(name):
        checked.append(name)
        return None if name in ("sounddevice", missing) else object()

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if "pip" in command:
            raise subprocess.CalledProcessError(1, command)

    namespace["stage_paranam"] = lambda bundle, work: source
    namespace["importlib"] = SimpleNamespace(util=SimpleNamespace(find_spec=find_spec))
    namespace["subprocess"] = SimpleNamespace(
        run=run, CalledProcessError=subprocess.CalledProcessError
    )
    if missing is None:
        namespace["run_paranam"](tmp_path / "bundle", tmp_path)
        assert len(calls) == 1
        command, kwargs = calls[0]
        assert command[1:3] == ["-m", "paranam.cloud_vulkan"]
        assert command[3] == str(tmp_path.resolve())
        assert kwargs["check"] is True
        assert kwargs["cwd"] == str(source)
        assert kwargs["env"]["PYTHONPATH"] == str(source)
    else:
        with pytest.raises(RuntimeError, match="required training dependencies: .*" + missing + ".*PyPI"):
            namespace["run_paranam"](tmp_path / "bundle", tmp_path)
        assert len(calls) == 1
        command, kwargs = calls[0]
        assert command[1:4] == ["-m", "pip", "install"]
        assert command[-1] == {"wavio": "wavio>=0.0.5"}.get(missing, missing)
        if missing == "torch":
            assert "https://download.pytorch.org/whl/cpu" in command
        assert kwargs["check"] is True
    assert "sounddevice" not in checked
    assert all("sounddevice" not in command for command, _ in calls)
    assert "wavio" in checked or missing == "torch"


def test_cloud_bootstrap_installs_wavio_then_launches_native_worker(tmp_path):
    import subprocess
    from types import SimpleNamespace
    namespace = {}
    exec(compile(remote.BOOTSTRAP, "<cloud-bootstrap>", "exec"), namespace)
    remote._write(tmp_path / "spec.json", {"preferences": {"device": "colab_auto"}})
    calls = []
    namespace["stage_paranam"] = lambda bundle, work: tmp_path
    namespace["importlib"] = SimpleNamespace(util=SimpleNamespace(
        find_spec=lambda name: None if name == "wavio" else object()))
    namespace["subprocess"] = SimpleNamespace(run=lambda command, **kw: calls.append(command),
                                               CalledProcessError=subprocess.CalledProcessError)
    namespace["run_paranam"](tmp_path / "bundle", tmp_path)
    assert len(calls) == 2
    assert calls[0][-1] == "wavio>=0.0.5"
    assert calls[1][1:3] == ["-m", "paranam.cloud_vulkan"]


def test_cloud_probe_failure_prevents_cloud_training(tmp_path):
    # The cloud_vulkan entry point is the probe: it verifies the
    # NVIDIA Vulkan runtime and remote_worker verifies the cpugrad
    # GPU library/compute before training. check=True means a probe
    # failure propagates and no training process is ever started as
    # a fallback (no remote_worker, CPU or PyTorch retry).
    import subprocess
    from types import SimpleNamespace

    namespace = {}
    exec(compile(remote.BOOTSTRAP, "<cloud-bootstrap>", "exec"), namespace)
    namespace["stage_paranam"] = lambda bundle, work: tmp_path
    remote._write(tmp_path / "spec.json", {"preferences": {"device": "colab_auto"}})
    namespace["importlib"] = SimpleNamespace(util=SimpleNamespace(find_spec=lambda name: object()))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.CalledProcessError(1, command)

    namespace["subprocess"] = SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError)
    with pytest.raises(subprocess.CalledProcessError):
        namespace["run_paranam"](tmp_path / "bundle", tmp_path)
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[1:3] == ["-m", "paranam.cloud_vulkan"]
    assert kwargs["check"] is True


@pytest.mark.parametrize("layout", ["legacy_zip", "flat_zip", "flat_mount", "legacy_mount", "legacy_nested_mount"])
def test_remote_bootstrap_stages_real_package_layouts(workspace, tmp_path, layout, cloud_cpugrad_library):
    ready(workspace)
    workspace.preferences.update(device="kaggle", kaggle_username="test-user")
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    bundle = remote.prepare(Path(entry["job"]), flat_source=layout.startswith("flat"))
    if layout.endswith("mount"):
        mounted = tmp_path / "mount"
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(mounted)
        if layout.startswith("legacy"):
            inner = mounted / "source.zip"
            dest = mounted if layout == "legacy_mount" else mounted / "nested" / "source"
            with zipfile.ZipFile(inner) as archive:
                archive.extractall(dest)
            inner.unlink()
        bundle = mounted
    namespace = {}
    exec(compile(remote.BOOTSTRAP, "<cloud-bootstrap>", "exec"), namespace)
    work = tmp_path / "runtime"
    source = namespace["stage_paranam"](bundle, work)
    assert (source / "paranam" / "remote_worker.py").is_file()
    assert (source / "nam" / "__init__.py").is_file()
    assert (work / "instance-id.txt").read_text() == entry["id"]
    spec = remote._read(work / "spec.json")
    for row in spec["data"]["train"]:
        assert (work / "project" / row["y_path"]).is_file()


def test_kaggle_failed_legacy_run_retry_updates_dataset_and_notebook(workspace, tmp_path, monkeypatch, cloud_cpugrad_library):
    monkeypatch.setenv("PARANAM_KAGGLE_BATCH", "1")
    ready(workspace)
    workspace.preferences.update(device="kaggle", kaggle_username="test-user")
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    job = Path(entry["job"])
    dataset, kernel = "test-user/paranam-old", "test-user/paranam-train-old"
    remote._write(job / remote.REMOTE_METADATA, dict(reference=dataset, title="paranam-old",
                  kernel_reference=kernel, kernel_title="paranam-train-old",
                  dataset_requested=True, kernel_requested=True, submitted=True, version="1"))
    result = tmp_path / "result.zip"
    _result(result, entry["id"])
    uploaded = []
    calls = []
    def cli(*args, **kwargs):
        calls.append(args[:2])
        if args[:2] == ("kernels", "status"):
            status = "COMPLETE" if args[2].endswith("/2") else "ERROR"
            return f'{args[2]} has status "KernelWorkerStatus.{status}"'
        if args[:2] == ("kernels", "pull"):
            folder = Path(args[4])
            remote._write(folder / "kernel-metadata.json", dict(id=kernel, id_no=42,
                title="paranam-train-old", is_private=True, dataset_sources=[dataset], code_file="train.py"))
            (folder / "train.py").write_text("run_paranam(bundles[0], work)\nparanam-result.zip")
            return ""
        if args[:2] == ("datasets", "status"):
            assert args[2] == dataset
            if "--format" in args:
                return json.dumps(dict(status="ready", current_version_number=2 if uploaded else 1))
            return "ready"
        if args[:2] == ("datasets", "version"):
            folder = Path(args[3])
            assert remote._read(folder / "dataset-metadata.json")["id"] == dataset
            with zipfile.ZipFile(folder / remote.INPUT) as archive:
                assert "source/paranam/remote_worker.py" in archive.namelist()
                assert "source.zip" not in archive.namelist()
            uploaded.append(dataset)
            return "Private dataset version submitted"
        if args[:2] == ("kernels", "push"):
            meta = remote._read(Path(args[3]) / "kernel-metadata.json")
            assert meta["id"] == kernel and meta["id_no"] == 42
            assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["enable_gpu"] is True
            assert meta["docker_image_pinning_type"] == "latest"
            assert "docker_image" not in meta
            assert meta["dataset_sources"] == [dataset]
            return "Kernel version 2 successfully pushed."
        if args[:2] == ("kernels", "logs"):
            return ""
        if args[:2] == ("kernels", "output"):
            assert args[2] == kernel + "/2"
            (Path(args[4]) / remote.RESULT).write_bytes(result.read_bytes())
            return ""
        pytest.fail(str(args))
    monkeypatch.setattr(remote, "_cli", cli)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    remote.run_kaggle(job)
    state = remote._read(job / remote.REMOTE_METADATA)
    assert state["version"] == "2" and state["dataset_layout"] == remote.KAGGLE_DATASET_LAYOUT
    assert calls.count(("datasets", "version")) == calls.count(("kernels", "push")) == 1
    assert ("datasets", "create") not in calls
    assert remote._read(job / "progress.json")["status"] == "completed"


def test_kaggle_fallback_decodes_persisted_json_log_without_replay(tmp_path, monkeypatch):
    from paranam.kaggle_stream import decode_log_blob
    lines = ["Traceback (most recent call last):\n", "FileNotFoundError: source.zip\n"]
    log = json.dumps([dict(stream_name="stderr", time=i, data=line) for i, line in enumerate(lines)])
    assert decode_log_blob(log) == "".join(lines)
    remote.sync_remote_log(tmp_path, "".join(lines))
    monkeypatch.setattr(remote, "_cli", lambda *args, **kwargs: log)
    remote._poll_kaggle_log(tmp_path, "user/rig/1")
    rendered = (tmp_path / "worker.log").read_text()
    assert rendered.count("Traceback") == 1
    assert "stream_name" not in rendered



def test_kaggle_stop_before_submission_keeps_data(tmp_path, monkeypatch):
    remote._write(tmp_path / "command.json", {"action": "stop"})
    remote._write(tmp_path / "instance.json", {"id": "test-instance", "kaggle_username": "test-user"})
    monkeypatch.setattr(remote, "_cli", lambda *a, **k: pytest.fail("No Kaggle request expected"))
    remote.run_kaggle(tmp_path)
    assert remote._read(tmp_path / "progress.json")["status"] == "stopped"


def test_kaggle_cancel_acknowledgement_is_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "_poll_status", lambda *_: "cancel_acknowledged")
    monkeypatch.setattr(remote, "_poll_kaggle_log", lambda *_: None)
    remote.monitor_kaggle(tmp_path, "test-user/test-notebook/1", tmp_path)
    progress = remote._read(tmp_path / "progress.json")
    assert progress["status"] == "stopped"
    assert progress["resume_available"] is False



def test_interactive_operation_parses_wrapped_session_and_redacts_endpoint():
    import json
    from types import SimpleNamespace
    from paranam.kaggle_interactive import _operation_details

    url = "https://kkb-production.jupyter-proxy.kaggle.net/k/example/credential/proxy"
    operation = SimpleNamespace(response=json.dumps({"kernelSession": {
        "id": 123, "tokenizedJupyterUrl": url + "/lab?token=secret"
    }}), metadata=None)
    session_id, candidates = _operation_details(operation)
    assert session_id == 123
    assert (url, "secret") in candidates
    operation = SimpleNamespace(response={"kernelSessionId": 456,
        "jupyterUrl": "https://jupyter-proxy.kaggle.net.evil.example/proxy"}, metadata=None)
    assert _operation_details(operation) == (456, [])


def test_batch_training_log_is_scoped_and_survives_resume(tmp_path):
    from paranam.training_log import TrainingLog, member_marker, epoch_line

    path = tmp_path / "worker.log"
    first = epoch_line(1, 2, "A2 Full + Lite: Clean", .5, "Training")
    second = epoch_line(1, 2, "A2 Full + Lite: Lead", 1, "Validation ESR")
    path.write_text("Preparing\n" + member_marker(0) + first + "\n"
                    + member_marker(1) + second + "\n", encoding="utf-8")
    clean, lead = TrainingLog(path, member=0), TrainingLog(path, member=1)
    assert first in clean.read() and second not in clean.read()
    assert second in lead.read() and first not in lead.read()
    assert "PARANAM_MEMBER" not in TrainingLog(path).read()
    with path.open("a", encoding="utf-8") as log:
        log.write(member_marker(-1) + "Preparing resume\n" + member_marker(0) + "Resumed Clean\n")
    assert "Resumed Clean" in clean.read()
    assert "Preparing resume" not in clean.read() and "Resumed Clean" not in lead.read()



def test_reset_unlaunched_kaggle_keeps_checkpoint(tmp_path, monkeypatch):
    from paranam import kaggle_interactive as interactive

    state = dict(interactive=True, session_requested=True, operation="operations/test",
                 notebook_saved=True, reference="user/private-data")
    remote._write(tmp_path / remote.REMOTE_METADATA, state)
    remote._write(tmp_path / "instance.json", {"id": "a" * 32})
    checkpoint = tmp_path / "resume-0.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(interactive, "_delete_secret", lambda _: None)
    interactive.reset_unlaunched_session(tmp_path)
    saved = remote._read(tmp_path / remote.REMOTE_METADATA)
    assert saved["released"] is True and saved["notebook_saved"] is True
    assert checkpoint.read_bytes() == b"checkpoint"
    state["launch_requested"] = True
    remote._write(tmp_path / remote.REMOTE_METADATA, state)
    with pytest.raises(interactive.KaggleSessionError):
        interactive.reset_unlaunched_session(tmp_path)


def test_batch_legacy_log_recovers_only_matching_epoch(tmp_path):
    from paranam.training_log import TrainingLog, epoch_line

    path = tmp_path / "worker.log"
    first = epoch_line(1, 2, "A2 Full + Lite: Clean", 1, "Validation ESR")
    second = epoch_line(1, 2, "A2 Full + Lite: Lead", 1, "Validation ESR")
    path.write_text(first + "\n" + second + "\n", encoding="utf-8")
    rendered = TrainingLog(path, member=0, legacy_name="Clean").read()
    assert first in rendered and second not in rendered



@pytest.mark.parametrize("wrapped", [True, False])
def test_kaggle_download_accepts_jupyter_base64_and_checksums(tmp_path, wrapped):
    import base64
    from paranam.kaggle_interactive import _download

    directory = tmp_path / "remote"
    directory.mkdir()
    source = directory / "checkpoint.zip"
    payload = bytes(range(256)) * 17000  # two chunks, exercising a partial final chunk
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("resume-0.ckpt", payload)
    class Connection:
        def execute(self, code):
            exec(code, {})
        def json(self, path):
            return json.loads((directory / Path(path).name).read_text())
        def get(self, path, **params):
            data = (directory / Path(path).name).read_bytes()
            encode = base64.encodebytes if wrapped else base64.b64encode
            return {"format": "base64", "content": encode(data).decode("ascii")}

    target = tmp_path / "saved.zip"
    _download(Connection(), "prefix", str(directory), source.name, target)
    assert source.read_bytes() == target.read_bytes()
    with zipfile.ZipFile(target) as archive:
        assert archive.read("resume-0.ckpt") == payload
        assert archive.testzip() is None
    assert not list(directory.glob("download-part-*"))


@pytest.mark.parametrize("fault", ["alphabet", "checksum", "truncated", "missing", "format"])
def test_kaggle_download_rejects_bad_parts_and_keeps_previous_checkpoint(tmp_path, monkeypatch, fault):
    import base64
    from paranam import kaggle_interactive as interactive

    directory = tmp_path / "remote"
    directory.mkdir()
    source = directory / "checkpoint.zip"
    source.write_bytes(b"checkpoint bytes" * 100)
    target = tmp_path / "saved.zip"
    target.write_bytes(b"previous valid checkpoint")
    calls = []
    class Connection:
        def execute(self, code):
            exec(code, {})
        def json(self, path):
            return json.loads((directory / Path(path).name).read_text())
        def get(self, path, **params):
            calls.append(path)
            data = (directory / Path(path).name).read_bytes()
            if fault == "missing":
                return None
            if fault == "checksum":
                data = b"x" + data[1:]
            elif fault == "truncated":
                data = data[:-1]
            encoded = base64.encodebytes(data).decode("ascii")
            if fault == "alphabet":
                encoded = "!" + encoded
            return {"format": "text" if fault == "format" else "base64", "content": encoded}

    monkeypatch.setattr(interactive.time, "sleep", lambda _: None)
    with pytest.raises(interactive.KaggleSessionError, match="remote session was retained"):
        interactive._download(Connection(), "prefix", str(directory), source.name, target)
    assert len(calls) == 3
    assert target.read_bytes() == b"previous valid checkpoint"
    assert not target.with_suffix(".partial").exists()
    assert source.is_file()
    assert list(directory.glob("download-part-*"))


def test_kaggle_download_retries_transient_part_failure(tmp_path, monkeypatch):
    import base64
    from paranam import kaggle_interactive as interactive

    directory = tmp_path / "remote"
    directory.mkdir()
    source = directory / "checkpoint.zip"
    source.write_bytes(b"checkpoint bytes" * 100)
    calls = []
    class Connection:
        def execute(self, code):
            exec(code, {})
        def json(self, path):
            return json.loads((directory / Path(path).name).read_text())
        def get(self, path, **params):
            calls.append(path)
            if len(calls) == 1:
                return None
            data = (directory / Path(path).name).read_bytes()
            return {"format": "base64", "content": base64.encodebytes(data).decode("ascii")}

    monkeypatch.setattr(interactive.time, "sleep", lambda _: None)
    target = tmp_path / "saved.zip"
    interactive._download(Connection(), "prefix", str(directory), source.name, target)
    assert len(calls) == 2
    assert target.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("provider", ["kaggle", "colab", "colab_auto"])
def test_vulkan_remote_bundle_includes_native_template_and_linux_libraries(workspace, tmp_path, monkeypatch, provider):
    from paranam import cloud_vulkan

    ready(workspace)
    libraries = []
    for name in cloud_vulkan.LIBRARIES:
        library = tmp_path / name
        library.write_bytes(b"test artifact")
        libraries.append(library)
    monkeypatch.setattr(cloud_vulkan, "library_files", lambda _: libraries)
    workspace.preferences.update(device=provider, cloud_training_engine="vulkan")
    entry = TrainingQueue(tmp_path / "queue").add(workspace)
    job = Path(entry["job"])
    bundle = remote.prepare(job, flat_source=provider == "kaggle")
    with zipfile.ZipFile(bundle) as archive:
        assert json.loads(archive.read("spec.json"))["preferences"]["cloud_training_engine"] == "vulkan"
        assert json.loads(archive.read("fast-cpu-template.json"))["native_recipe_version"] == 2
        if provider == "kaggle":
            assert all(f"source/paranam/{name}" in archive.namelist() for name in cloud_vulkan.LIBRARIES)
        else:
            import io
            with zipfile.ZipFile(io.BytesIO(archive.read("source.zip"))) as source:
                assert all(f"paranam/{name}" in source.namelist() for name in cloud_vulkan.LIBRARIES)


@pytest.mark.parametrize("provider,names,batch,devices", [
    ("kaggle", ("Tesla T4", "Tesla T4"), 16, "0,1"),
    ("kaggle", ("Tesla T4", "Tesla T4"), 1, None),
    ("colab_auto", ("NVIDIA L4",), 16, None),
    ("colab_auto", ("NVIDIA L4", "NVIDIA L4"), 16, "0,1"),
    ("colab_auto", ("NVIDIA L4", "Tesla T4"), 16, None),
    ("kaggle", ("Tesla T4", "Tesla T4", "Tesla T4"), 2, "0,1"),
])
def test_cloud_vulkan_registers_nvidia_icd(tmp_path, monkeypatch, provider, names, batch, devices):
    import os
    from types import SimpleNamespace
    from paranam import cloud_vulkan

    driver = tmp_path / "libEGL_nvidia.so.0"
    driver.touch()
    (tmp_path / "spec.json").write_text(json.dumps({"preferences": {"device": provider, "batch_size": batch}}), encoding="utf-8")
    monkeypatch.setattr(cloud_vulkan, "NVIDIA_LIBRARIES", (tmp_path,))
    monkeypatch.setattr(cloud_vulkan.shutil, "which", lambda _: "/usr/bin/vulkaninfo")
    monkeypatch.setattr(cloud_vulkan.ctypes.util, "find_library", lambda _: "libvulkan.so.1")
    monkeypatch.delenv("PARANAM_VULKAN_DEVICE", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    monkeypatch.setattr(cloud_vulkan.subprocess, "run", lambda *_, **kw: SimpleNamespace(
        returncode=0, stderr="", stdout="".join(f"deviceName = {name}\n" for name in names)))
    env = cloud_vulkan.runtime_environment(tmp_path)
    assert env.get("PARANAM_VULKAN_DEVICES") == devices
    assert env["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(tmp_path)
    icd = json.loads(Path(env["VK_DRIVER_FILES"]).read_text(encoding="utf-8"))
    assert icd["ICD"]["library_path"] == str(driver)


def test_kaggle_oauth_refreshes_expiring_tokens_before_the_first_request(monkeypatch):
    from datetime import datetime, timedelta, timezone

    kaggle_api = pytest.importorskip("kaggle.api.kaggle_api_extended")
    sdk = pytest.importorskip("kagglesdk")
    from paranam.cloud_accounts import authenticated_kaggle_api

    original = sdk.KaggleCredentials.access_token_has_expired
    monkeypatch.setattr(sdk.KaggleCredentials, "access_token_has_expired", original)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.1.39")

    now = datetime.now(timezone.utc)
    refreshed = []
    for minutes in (-5, 5, 60):
        credentials = sdk.KaggleCredentials(
            client=None, refresh_token="test-refresh", access_token="test-access",
            access_token_expiration=now + timedelta(minutes=minutes),
        )

        def refresh():
            refreshed.append(minutes)
            credentials._access_token = "test-refreshed"

        monkeypatch.setattr(credentials, "refresh_access_token", refresh)
        monkeypatch.setattr(kaggle_api.KaggleApi, "authenticate",
                            lambda api: credentials.get_access_token())
        assert isinstance(authenticated_kaggle_api(), kaggle_api.KaggleApi)

    assert refreshed == [-5, 5]


@pytest.mark.parametrize("status", [401, 404, "not_found"])
@pytest.mark.parametrize("upload_accepted", [False, True])
def test_interactive_kaggle_retry_reconciles_missing_dataset(monkeypatch, tmp_path, status, upload_accepted):
    from paranam import kaggle_interactive as interactive

    state = {"dataset_requested": True, "dataset_upload_accepted": upload_accepted,
             "reference": "test-user/paranam-test"}
    uploads = []

    def poll(noun, reference):
        assert noun == "datasets" and reference == state["reference"]
        if status == "not_found":
            return status
        raise remote.KaggleRequestError("Kaggle dataset status failed", status)

    monkeypatch.setattr(remote, "_poll_status", poll)
    monkeypatch.setattr(remote, "_progress", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(remote, "_upload_kaggle_package", lambda job, state: uploads.append(state["reference"]))
    def stop_after_polling(_):
        actions.append(None)
        return "stop" if uploads or len(actions) == 3 else None

    actions = []
    monkeypatch.setattr(interactive, "_action", stop_after_polling)
    monkeypatch.setattr(interactive.time, "sleep", lambda _: None)
    if status == 401:
        with pytest.raises(remote.KaggleRequestError):
            interactive._ensure_notebook(tmp_path, state)
        assert not uploads
    else:
        assert interactive._ensure_notebook(tmp_path, state) is False
        assert uploads == ([] if upload_accepted else [state["reference"]])


@pytest.mark.parametrize(
    "status_error, private, visible, has_file, expected",
    [
        (403, True, True, True, "ready"),
        (403, True, True, False, "pending"),
        (403, True, 404, False, "not_found"),
        (403, True, 403, False, "not_found"),
        (403, True, 403, True, "ready"),
        (403, False, True, True, "reject"),
        (401, True, True, True, "unauthorized"),
    ],
)
def test_kaggle_private_status_fallback(status_error, private, visible, has_file, expected):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from requests import HTTPError, Response
    from paranam.cloud_accounts import _kaggle_command

    pytest.importorskip("kagglesdk")
    reference = "test-user/paranam-dataset"
    calls = []

    def http_error(status):
        response = Response()
        response.status_code = status
        return HTTPError(response=response)

    class Api:
        def dataset_status(self, dataset, format=None):
            assert dataset == reference
            raise http_error(status_error)

        def split_dataset_string(self, dataset):
            return (*dataset.split("/"), None)

        def get_config_value(self, key):
            assert key == "username"
            return "test-user"

        def build_kaggle_client(self):
            return nullcontext(SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=self)))

        def get_dataset(self, request):
            calls.append("view")
            assert (request.owner_slug, request.dataset_slug) == ("test-user", "paranam-dataset")
            if type(visible) is int:
                raise http_error(visible)
            return SimpleNamespace(ref=reference, is_private=private, current_version_number=1,
                                   files=[], versions=[])

        def dataset_list(self, *, mine, search):
            assert mine and search == "paranam-dataset"
            calls.append("list")
            other = SimpleNamespace(ref="test-user/other-dataset", is_private=True)
            match = SimpleNamespace(ref=reference, is_private=private, current_version_number=1)
            return [other, match] if has_file else [other]

        def dataset_list_files(self, dataset):
            assert dataset == reference + "/1"
            calls.append("files")
            files = [SimpleNamespace(name=remote.INPUT)] if has_file else []
            return SimpleNamespace(error_message="", dataset_files=files)

    args = ["datasets", "status", reference, "--format", "json"]
    if expected == "reject":
        with pytest.raises(ValueError, match="expected private dataset"):
            _kaggle_command(Api(), args)
        assert calls == ["view"]
    elif expected == "unauthorized":
        with pytest.raises(HTTPError) as error:
            _kaggle_command(Api(), args)
        assert error.value.response.status_code == 401
        assert not calls
    else:
        assert json.loads(_kaggle_command(Api(), args)) == {
            "status": expected, "current_version_number": int(expected != "not_found"),
        }
        expected_calls = ["view"] if visible is True else ["view", "list"]
        if expected != "not_found":
            expected_calls.append("files")
        assert calls == expected_calls


def test_kaggle_uses_an_existing_dataset_before_creating_the_private_notebook(tmp_path, monkeypatch):
    from paranam import kaggle_interactive as interactive

    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    state = {"dataset_requested": True, "reference": "test-user/paranam-dataset",
             "kernel_reference": "test-user/paranam-train-job", "kernel_title": "paranam-train-job"}
    monkeypatch.setattr(remote, "_poll_status", lambda *_: "ready")
    monkeypatch.setattr(remote, "_upload_kaggle_package", lambda *_: pytest.fail("Dataset already exists"))
    pushes = []

    def cli(*args):
        assert args[:2] == ("kernels", "push")
        metadata = remote._read(Path(args[3]) / "kernel-metadata.json")
        assert metadata["dataset_sources"] == [state["reference"]]
        assert metadata["is_private"] is True
        pushes.append(metadata["id"])

    monkeypatch.setattr(remote, "_cli", cli)
    assert interactive._ensure_notebook(tmp_path, state)
    assert pushes == [state["kernel_reference"]]
    assert state["notebook_saved"] is True


@pytest.mark.parametrize("provider", ["Colab", "Kaggle"])
def test_remote_epoch_and_cumulative_speed_are_distinct(tmp_path, provider):
    from paranam.training_log import epoch_line, TrainingLog
    metrics = dict(epoch=2, epochs=4, completed_epoch=2, batch_fraction=1,
                   iterations_per_second=40., epoch_iterations_per_second=55.,
                   training_phase="Validation ESR", training_label="ParametricSlimmableContainer",
                   validation_esr_full=.1, validation_esr_lite=.2)
    remote.report_remote_metrics(tmp_path, metrics, provider)
    progress = remote._read(tmp_path / "progress.json")
    assert progress["iterations_per_second"] == 40.
    assert progress["epoch_iterations_per_second"] == 55.
    expected = epoch_line(2, 4, metrics["training_label"], 1, "Validation ESR", 55.) + " | Full=0.1 | Lite=0.2"
    assert expected in TrainingLog(tmp_path / "worker.log").read()


def test_remote_elapsed_does_not_replace_longer_local_clock(tmp_path):
    remote._write(tmp_path / "progress.json", {"elapsed": 125.})
    remote.report_remote_metrics(tmp_path, {"elapsed": 42.}, "Colab")
    assert remote._read(tmp_path / "progress.json")["elapsed"] == 125.


def test_legacy_cloud_epoch_is_presented_in_local_format(tmp_path):
    from paranam.training_log import TrainingLog, epoch_line
    log = tmp_path / "worker.log"
    log.write_text("Epoch 2/10: 936 steps, 117.2 it/s, 8.0 s + validation 1.9 s | ESR Full=0.101114 Lite=0.138966 (best)\n"
                   "  on the training captures: Full=0.134512 Lite=0.177637\n")
    label = "ParametricSlimmableContainer"
    rendered = TrainingLog(log, fallback_label=label).read()
    assert epoch_line(2, 10, label, 1, "Validation ESR", 117.2) + " | Full=0.101114 | Lite=0.138966 | Train ESR Full=0.134512 | Lite=0.177637" in rendered
    assert "936 steps" not in rendered
