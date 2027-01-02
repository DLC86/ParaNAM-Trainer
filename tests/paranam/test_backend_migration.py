"""Exercise the actual epoch migration, not merely tensor layout conversion."""
from pathlib import Path
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from paranam.safe_checkpoint import load_checkpoint

from nam.capture.project import atomic_write_json
from paranam import training, kaggle_interactive as kaggle
from paranam.colab_backend import _checkpoint_code, _checkpoint_entries
from paranam.queue_controller import QueueController
from paranam.workspace import Workspace, read_json
from tests.paranam.test_queue import small_ready


@pytest.mark.parametrize("recipe,method", [
    ("HyperA2", "validation"),
    ("HyperA2", "tolerance"),
    ("FiLMA2 Linear", "validation"),
    ("FiLMA2 Neural", "validation"),
    ("Static", "validation"),
])
def test_real_checkpoint_roundtrip(workspace, tmp_path, monkeypatch, recipe, method):
    from nam.train.parametric import _ParametricLightningModule
    from nam.train.lightning_module import PackedLightningModule
    from paranam import fast_cpu_model
    from paranam.native_transfer import _history

    static = recipe == "Static"
    small_ready(workspace, "static" if static else "parametric")
    workspace.preferences["epochs"] = 3
    if not static:
        workspace.preferences["advanced_parametric"].update(
            hypernetwork_recipe=recipe, checkpoint_method=method)
    workspace.save()
    controller = QueueController(tmp_path / "queue")
    entry = controller.store.add(workspace)
    job = Path(entry["job"])
    spec = read_json(job / "spec.json")
    spec["learning"]["trainer"].update(limit_train_batches=2, limit_val_batches=1)
    spec["data"]["common"]["require_input_pre_silence"] = None
    frozen = Workspace(Path(spec["project"]))
    for split in ("train", "train_evaluation", "validation"):
        for item in spec["data"][split]:
            item.update(start_seconds=0, stop_seconds=None,
                        x_path=frozen.project.train_input)
            if not static:
                item["y_path"] = frozen.project.entries[0].y_path
    config = spec["model"]["net"]["config"]
    if "hypernet" in config:
        config["hypernet"]["hidden_sizes"] = [4]
    atomic_write_json(job / "spec.json", spec)
    module_cls = PackedLightningModule if static else _ParametricLightningModule
    original = module_cls.training_step
    requested = []

    def step(module, batch, batch_idx):
        output = original(module, batch, batch_idx)
        if not requested:
            requested.append(True)
            training.command(job, "switch_device")
        return output

    monkeypatch.setattr(module_cls, "training_step", step)
    monkeypatch.chdir(frozen.directory)
    training.run_job(job)
    assert training.job_progress(job)["status"] == "paused"
    assert read_json(job / "resume-0.json")["completed_epoch"] == 1
    checkpoint = job / "resume-0.ckpt"
    before = load_checkpoint(checkpoint, weights_only=True, map_location="cpu")
    # Conversion itself is platform-independent; do not require a compiled engine.
    monkeypatch.setattr(fast_cpu_model, "available", lambda: True)
    controller.store.update(entry["id"], state="paused")
    controller.store.switch_device(entry["id"], "fast_cpu")
    with np.load(checkpoint, allow_pickle=False) as native:
        assert int(native["epoch"]) == 1
        assert int(native["schedule_step"]) == before["global_step"]
        assert json.loads(str(native["history"])) == _history(before)
        assert json.loads(str(native["frontier"]))["full"]
    assert (job / "member-0" / ("model.nam" if static else "model_parametric.pnam")).is_file()
    # CPU is the cpugrad backend now, not PyTorch: switching to it keeps the
    # native checkpoint. Exercise the reverse conversion directly to verify
    # round-trip fidelity of the legacy checkpoint format.
    controller.store.switch_device(entry["id"], "cpu")
    with np.load(checkpoint, allow_pickle=False) as native:
        assert int(native["epoch"]) == 1
    from paranam.native_transfer import convert_job
    convert_job(job, read_json(job / "spec.json"), native=False)
    after = load_checkpoint(checkpoint, weights_only=True, map_location="cpu")
    assert after["global_step"] == before["global_step"]
    assert _history(after) == _history(before)
    assert after["state_dict"].keys() == before["state_dict"].keys()
    for key in before["state_dict"]:
        assert torch.equal(before["state_dict"][key], after["state_dict"][key]), key
    old_adam = before["optimizer_states"][0]["state"]
    new_adam = after["optimizer_states"][0]["state"]
    assert old_adam.keys() == new_adam.keys()
    for key, moments in old_adam.items():
        for name in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(torch.as_tensor(moments[name]), torch.as_tensor(new_adam[key][name]))
    # Installer CI builds the native library. In that environment exercise
    # a real native epoch and then another real Lightning epoch as well.
    if fast_cpu_model.library_path().is_file() and recipe in ("HyperA2", "Static") and method == "validation":
        from paranam.fast_cpu_training import run
        controller.store.switch_device(entry["id"], "fast_cpu")
        training.command(job, "switch_device")
        run(job)
        assert training.job_progress(job)["status"] == "paused"
        assert read_json(job / "resume-0.json")["completed_epoch"] == 2
        controller.store.switch_device(entry["id"], "cpu")
        convert_job(job, read_json(job / "spec.json"), native=False)
    training.run_job(job)
    assert training.job_progress(job)["status"] == "completed"
    assert read_json(job / "resume-0.json")["completed_epoch"] == 3


def test_checkpoint_code_preserves_kaggle_root(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    identifier = "a" * 32
    (work / "instance-id.txt").write_text(identifier)
    (work / "resume-0.ckpt").write_bytes(b"checkpoint")
    atomic_write_json(work / "progress.json", {"status": "paused", "completed_epoch": 2})
    exec(_checkpoint_code(str(tmp_path)), {})
    with zipfile.ZipFile(tmp_path / "colab-checkpoint.zip") as archive:
        assert "transfer-paths.json" in _checkpoint_entries(archive, identifier)
        assert json.loads(archive.read("transfer-paths.json")) == {
            "job": str(work), "models": str(work / "models")}


def test_session_response_does_not_accept_foreign_proxy():
    operation = SimpleNamespace(response={
        "kernelSessionId": 123,
        "jupyterUrl": "https://abc.jupyter-proxy.kaggle.net/session",
        "tokenizedJupyterUrl": "https://evil.invalid/?token=do-not-use",
    }, metadata={})
    assert kaggle._operation_details(operation) == (
        123, [("https://abc.jupyter-proxy.kaggle.net/session", "")])


@pytest.mark.parametrize("action", ["pause", "switch_device", "stop"])
def test_reconnected_kaggle_switch_downloads_before_release(tmp_path, monkeypatch, action):
    identifier = "a" * 32
    job = tmp_path / "job"
    local = job / "remote"
    local.mkdir(parents=True)
    atomic_write_json(job / "instance.json", {"id": identifier})
    atomic_write_json(job / "command.json", {"action": action})
    state = {"interactive": True, "notebook_saved": True,
             "session_requested": True, "session_id": 123,
             "contents_prefix": "test", "launched": True}
    events = []

    class Connection:
        def json(self, name):
            if name.endswith("launched.json"):
                return {"pid": 42}
            if name.endswith("progress.json"):
                return {"status": "paused" if "switch" in events else "running",
                        "completed_epoch": 2}
            if name.endswith("exit.json"):
                return {"code": 0} if "switch" in events else None
            if name.endswith("command.json"):
                return {"action": "switch_device"} if "switch" in events else None
        def get(self, *args, **kwargs):
            return None
        def put(self, name, data):
            assert name == "test/work/command.json"
            assert json.loads(data) == {"action": "switch_device"}
            events.append("switch")
        def execute(self, code, *, timeout=300):
            compile(code, "<remote>", "exec")
            assert timeout == 900
            events.append("package")
        def close(self):
            events.append("close")

    def download(connection, prefix, directory, source, target):
        events.append("download")
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr("instance-id.txt", identifier)
            archive.writestr("progress.json", json.dumps({"status": "paused", "completed_epoch": 2}))
            archive.writestr("resume-0.ckpt", b"checkpoint")

    def release(job, state, identifier):
        assert (local / "paranam-checkpoint.zip").is_file()
        assert state["checkpoint_downloaded"]
        events.append("release")
        state["released"] = True

    monkeypatch.setattr(kaggle, "_create_session", lambda *args: None)
    monkeypatch.setattr(kaggle, "_connect", lambda *args: Connection())
    monkeypatch.setattr(kaggle, "_download", download)
    monkeypatch.setattr(kaggle, "_release", release)
    monkeypatch.setattr(kaggle.time, "sleep", lambda _: None)
    monkeypatch.setattr(kaggle.remote, "report_remote_metrics", lambda *args: None)
    monkeypatch.setattr(kaggle.remote, "_progress", lambda *args, **kwargs: None)
    kaggle.run(job, state)
    assert events == ["switch", "package", "download", "release", "close"]
    assert state["boundary_status"] == ("stopped" if action == "stop" else "paused")


@pytest.mark.parametrize("failure", ["put", "lost_reply", "unconfirmed"])
def test_kaggle_boundary_request_uses_atomic_fallback_or_readback(tmp_path, failure):
    work = tmp_path / "work"
    work.mkdir()
    target = work / "command.json"

    class Connection:
        def put(self, name, data):
            assert name == "prefix/work/command.json"
            raise kaggle.KaggleSessionError("Kaggle Jupyter HTTP 403")
        def json(self, name):
            return json.loads(target.read_text()) if target.exists() else None
        def execute(self, code):
            if failure == "unconfirmed":
                raise kaggle.KaggleSessionError("Kaggle Jupyter cell failed (TimeoutError)")
            exec(code, {})
            if failure == "lost_reply":
                raise kaggle.KaggleSessionError("Kaggle Jupyter cell failed (TimeoutError)")

    if failure == "unconfirmed":
        with pytest.raises(kaggle.KaggleSessionError, match="epoch-boundary pause request failed"):
            kaggle._send_boundary_command(Connection(), "prefix", str(tmp_path))
        assert not target.exists()
    else:
        kaggle._send_boundary_command(Connection(), "prefix", str(tmp_path))
        assert json.loads(target.read_text()) == {"action": "switch_device"}
        assert not list(work.glob("*.tmp"))


def test_kaggle_cell_failure_reports_safe_error_type_without_credentials():
    class Kernel:
        def execute(self, *args, **kwargs):
            return {"status": "error", "ename": "PermissionError",
                    "evalue": "secret-proxy-token", "traceback": ["secret-proxy-token"]}

    connection = kaggle.Jupyter("https://abc.jupyter-proxy.kaggle.net/session", "secret-proxy-token")
    try:
        connection.kernel = Kernel()
        with pytest.raises(kaggle.KaggleSessionError, match="PermissionError") as error:
            connection.execute("pass")
        assert "secret-proxy-token" not in str(error.value)
    finally:
        connection.close()


def test_interactive_runner_source_compiles():
    import ast
    code = kaggle._launch("/kaggle/working/job", "a" * 32, 3)
    compile(code, "<launch>", "exec")
    runner = next(node.value for node in ast.walk(ast.parse(code))
                  if isinstance(node, ast.Constant) and isinstance(node.value, str)
                  and "run_paranam(bundles[0]" in node.value)
    compile(runner, "<runner>", "exec")


def test_kaggle_kernel_client_matches_pinned_dependency(monkeypatch):
    # Exercise the actual pinned API contract, including the public .id
    # property, rather than a mock exposing the newer 1.x class name.
    import jupyter_kernel_client
    from paranam.cloud_accounts import verify_cloud_clients
    verify_cloud_clients()
    monkeypatch.delenv("PARANAM_KAGGLE_CLI", raising=False)
    monkeypatch.delenv("PARANAM_KAGGLE_BATCH", raising=False)
    assert kaggle.supported()
    events = []

    class FakeKernel:
        def __init__(self, *, server_url, token, kernel_id, log):
            assert server_url == "https://abc.jupyter-proxy.kaggle.net/session"
            assert token == "test-token"
            assert kernel_id == "old-id"
            self.id = "old-id"
            self._own_kernel = True

        def start(self, *, timeout):
            events.append("start")

        def execute(self, code, *, timeout, stop_on_error):
            assert code == "x = 1"
            events.append("execute")
            return {"status": "ok"}

        def stop(self, *, shutdown_kernel):
            assert shutdown_kernel is False
            events.append("detach")

    monkeypatch.setattr(jupyter_kernel_client, "KernelClient", FakeKernel)
    connection = kaggle.Jupyter("https://abc.jupyter-proxy.kaggle.net/session", "test-token")
    try:
        assert connection.start("old-id") == "old-id"
        assert not connection.kernel._own_kernel
        connection.execute("x = 1")
    finally:
        connection.close()
    assert events == ["start", "execute", "detach"]
