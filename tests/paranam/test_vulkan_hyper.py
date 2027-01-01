"""The Vulkan conditioner prototype against the NumPy HyperBranch (needs the library and a Vulkan device)."""
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from paranam import vulkan_model
from paranam.fast_cpu_model import Conditioner, HyperBranch

pytestmark = pytest.mark.skipif(not vulkan_model.available(), reason="Vulkan library not built")


@pytest.mark.parametrize("slope", [0.0, 0.01])
@pytest.mark.parametrize("dense_shared", [0,1])
def test_conditioner_matches_numpy(slope, dense_shared, monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_DENSE_SHARED",str(dense_shared))
    from paranam.vulkan_hyper import VulkanHyper

    rng = np.random.default_rng(3)
    # One full target and two low-rank ones (out, rank, rest); some base weights are not targets.
    targets, pos, outputs = [], 5, 0
    for mode, out, rank, rest in (("full", 90, 0, 0), ("low", 8, 4, 8), ("low", 3, 3, 3)):
        numel = out if mode == "full" else out*rest
        targets.append(dict(mode=mode, export_offset=pos, numel=numel, out_features=out, rank=rank, rest_features=rest))
        pos += numel + 2
        outputs += numel if mode == "full" else rank*(out + rest)
    shapes = [(32, 9), (32,), (32, 32), (32,), (outputs, 32), (outputs,)]
    size = sum(int(np.prod(s)) for s in shapes)
    state = rng.normal(0, .3, size + outputs).astype(np.float32)
    branch = HyperBranch(rng.normal(0, .3, pos).astype(np.float32), Conditioner(state, shapes, slope), targets)
    gpu = VulkanHyper(branch)
    for step in range(2):
        controls = rng.uniform(0, 1, 9).astype(np.float32)
        gradient = rng.normal(0, 1, pos).astype(np.float32)
        weights = branch.forward(controls)
        expected = branch.backward(gradient)
        np.testing.assert_allclose(gpu.forward(controls), weights, rtol=0, atol=1e-5)
        got = gpu.backward(gradient)
        assert [g.shape for g in got] == [e.shape for e in expected]
        for g, e in zip(got, expected):
            np.testing.assert_allclose(g, e, rtol=0, atol=2e-5*max(1., np.abs(e).max()))
        for p in branch.net.params:  # new parameters reach the device
            p += .01
        gpu.update()


def _train(root, monkeypatch, *, device, data=False, epochs=2, resume_after=None, optimizer="Adam", mute=False, batch=1, residual=False, flavor="packed", double_buffer=False):
    """A small HyperA2 job through the real worker; returns the checkpoint arrays."""
    from paranam import fast_cpu_training as T
    from tests.paranam.test_vulkan_a2 import _parametric_job, read, save

    monkeypatch.setattr("paranam.workspace.Workspace", lambda _: SimpleNamespace(fingerprint=lambda: "test"))
    monkeypatch.setenv("PARANAM_VULKAN_HYPER", "1" if device else "0")
    monkeypatch.setenv("PARANAM_VULKAN_DATA", "1" if data else "0")
    job = _parametric_job(root, ny=2048, batch=batch, epochs=resume_after or epochs, vulkan=True)
    spec = read(job / "spec.json")
    spec["model"]["optimizer"]["class"] = optimizer
    spec["preferences"]["advanced_training"]["a2_flavor"] = flavor
    if flavor != "packed":  # same frozen network config as a real queued job
        spec["model"]["net"]["config"].update(sizes=[flavor], size=flavor)
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan_double_buffer"] = double_buffer
    spec["preferences"]["advanced_training"]["fast_cpu_vulkan_mrstft_residual"] = residual
    if mute:  # a second capture that the device step leaves to the CPU path, in the middle of the epoch
        spec["data"]["train"] = spec["data"]["train"]*2
        spec["data"]["train_evaluation"] = spec["data"]["train_evaluation"]*2
        spec["learning"]["synthetic_mute_train_indices"] = [1]
    save(job / "spec.json", spec)
    T.run(job, require_vulkan=True)
    if resume_after:
        spec["preferences"]["epochs"] = epochs
        save(job / "spec.json", spec)
        T.run(job, require_vulkan=True)
    with np.load(job / "resume-0.ckpt", allow_pickle=False) as state:
        return {key: state[key] for key in state.files}


def _close(a, b):
    """Same training: step count, Adam moments and validation error (the weights of the first Adam steps flip on
    rounding, so they are not compared one by one)."""
    assert int(a["step"]) == int(b["step"])
    for key in a:
        if key[0] in "mv" and key[1:].isdigit():
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-1*max(np.abs(a[key]).max(), 1e-12))
    first, second = (json.loads(str(s["history"]))[-1] for s in (a, b))
    assert first["full"] == pytest.approx(second["full"], rel=1e-2)
    assert first["lite"] == pytest.approx(second["lite"], rel=1e-2)


def _equal(a, b):
    for key in a:
        if key[0] in "wmv" and key[1:].isdigit():
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("data", [False, True])
@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
def test_device_training_matches_cpu(tmp_path, monkeypatch, capsys, data, optimizer):
    cpu = _train(tmp_path / "cpu", monkeypatch, device=False, optimizer=optimizer)
    device = _train(tmp_path / "device", monkeypatch, device=True, data=data, optimizer=optimizer)
    out = capsys.readouterr().out
    # cpugrad keeps the conditioner and Adam on the host. The explicit DATA
    # switch may cache audio on the GPU without changing the trained result.
    assert out.count("GPU: A2 on cpugrad/gpugrad") == 2
    assert "hypernetwork and Adam on Vulkan" not in out
    if data:
        assert "training audio resident on cpugrad" in out
    else:
        assert "training audio resident on cpugrad" not in out
    # Residual is never default-on; spectral convergence defaults on.
    assert out.count("MRSTFT residual FFT: off") == 4  # logged at job start and at attach, per run
    assert out.count("MRSTFT spectral convergence: on") == 2
    _close(cpu, device)


@pytest.mark.parametrize("data", [False, True])
def test_device_training_resumes(tmp_path, monkeypatch, data):
    straight = _train(tmp_path / "straight", monkeypatch, device=True, data=data)
    resumed = _train(tmp_path / "resumed", monkeypatch, device=True, data=data, resume_after=1)
    _equal(straight, resumed)


def test_batches_left_to_the_cpu_in_the_middle_of_an_epoch(tmp_path, monkeypatch):
    cpu = _train(tmp_path / "cpu", monkeypatch, device=False, mute=True)
    device = _train(tmp_path / "device", monkeypatch, device=True, data=True, mute=True)
    _close(cpu, device)


@pytest.mark.parametrize("failing", ["data", "everything"])
def test_device_training_falls_back(tmp_path, monkeypatch, capsys, failing):
    from paranam import vulkan_hyper

    create = vulkan_hyper.VulkanHyperEngine.__init__

    def no_room(self, engine_args, branch, data=None, peer=None):
        if failing == "everything" or data is not None:
            raise RuntimeError("not enough device memory")
        create(self, engine_args, branch, data, peer=peer)

    monkeypatch.setattr(vulkan_hyper.VulkanHyperEngine, "__init__", no_room)
    # Simulate resident-audio allocation failure too, independently of Hyper.
    def no_data(self, block):
        raise RuntimeError("not enough device memory")
    monkeypatch.setattr(vulkan_model.VulkanPair, "attach_data", no_data)
    from paranam import gpugrad_model
    monkeypatch.setattr(gpugrad_model.GpugradPair, "attach_data", no_data)
    result = _train(tmp_path / "failing", monkeypatch, device=True, data=True)
    out = capsys.readouterr().out
    # cpugrad does not attempt the legacy conditioner. Resident audio
    # allocation can fail independently and falls back to streamed host data.
    assert "GPU: A2 on cpugrad/gpugrad" in out
    assert "training audio stays in system memory" in out
    assert "hypernetwork and Adam stay on the CPU" not in out
    monkeypatch.setattr(vulkan_hyper.VulkanHyperEngine, "__init__", create)
    _equal(result, _train(tmp_path / "plain", monkeypatch, device=True, data=True))


@pytest.mark.parametrize("legacy", [None, False, True])
def test_device_path_is_automatic_for_old_jobs(tmp_path, monkeypatch, capsys, legacy):
    from paranam import fast_cpu_training as T
    from tests.paranam.test_vulkan_a2 import _parametric_job, read, save

    monkeypatch.setattr("paranam.workspace.Workspace", lambda _: SimpleNamespace(fingerprint=lambda: "test"))
    monkeypatch.delenv("PARANAM_VULKAN_HYPER", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_DATA", raising=False)
    job = _parametric_job(tmp_path, ny=2048, batch=1, epochs=1, vulkan=True)
    spec = read(job / "spec.json")
    if legacy is None:
        spec["preferences"]["advanced_training"].pop("fast_cpu_vulkan_on_device", None)
    else:
        spec["preferences"]["advanced_training"]["fast_cpu_vulkan_on_device"] = legacy
    save(job / "spec.json", spec)
    T.run(job, require_vulkan=True)
    out = capsys.readouterr().out
    # The legacy preference does not enable the GPU conditioner. Audio
    # residency remains controlled by the separate data setting.
    assert "GPU: A2 on cpugrad/gpugrad" in out
    assert "hypernetwork and Adam on Vulkan" not in out

@pytest.mark.parametrize("data", [False, True])
@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
def test_split_device_conditioner(tmp_path, monkeypatch, capsys, data, optimizer, residual=False):
    from tests.paranam.test_vulkan_a2 import _default_device_index

    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SINGLE_SUBMIT", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SPLIT_SUBMIT", raising=False)
    one = _train(tmp_path / "one", monkeypatch, device=True, data=data, batch=3,
                 optimizer=optimizer, epochs=1, residual=residual)
    device = _default_device_index()
    # Unequal shares, 2+1; a single physical Vulkan GPU is sufficient for the
    # mathematical synchronization test, but not a performance benchmark.
    monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{device},{device}")
    split = _train(tmp_path / "split", monkeypatch, device=True, data=data, batch=3,
                   optimizer=optimizer, epochs=1, residual=residual)
    out = capsys.readouterr().out
    # cpugrad splits the batch across devices inside GpugradPair. Audio
    # residency can be enabled independently of the host conditioner/Adam.
    assert "two submissions per device" not in out
    assert out.count("GPU: A2 on cpugrad/gpugrad") == 2
    assert "hypernetwork and Adam on Vulkan" not in out
    assert ("training audio resident on cpugrad" in out) == data
    assert out.count("MRSTFT spectral convergence: on") == 2
    if residual:
        assert out.count("MRSTFT residual FFT: requested and active") == 2
    else:
        assert out.count("MRSTFT residual FFT: off") == 4  # logged at job start and at attach, per run
    _close(one, split)


def test_split_device_conditioner_resume(tmp_path, monkeypatch):
    from tests.paranam.test_vulkan_a2 import _default_device_index

    device = _default_device_index()
    monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{device},{device}")
    monkeypatch.delenv("PARANAM_VULKAN_SINGLE_SUBMIT", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SPLIT_SUBMIT", raising=False)
    straight = _train(tmp_path / "straight", monkeypatch, device=True, data=True, batch=3)
    resumed = _train(tmp_path / "resume", monkeypatch, device=True, data=True, batch=3, resume_after=1)
    _equal(straight, resumed)

@pytest.mark.parametrize("split", [False, True])
def test_audio_residency_without_device_optimizer(tmp_path, monkeypatch, capsys, split):
    from tests.paranam.test_vulkan_a2 import _default_device_index

    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    if split:
        index = _default_device_index()
        monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{index},{index}")
    reference = _train(tmp_path / "reference", monkeypatch, device=False, data=False, batch=3, epochs=1)
    resident = _train(tmp_path / "resident", monkeypatch, device=False, data=True, batch=3, epochs=1)
    out = capsys.readouterr().out
    # Audio can stay resident without moving the optimizer off the host,
    # and training is unchanged (also across a device split).
    assert out.count("GPU: A2 on cpugrad/gpugrad") == 2
    assert "training audio resident on cpugrad" in out
    assert "hypernetwork and Adam on Vulkan" not in out
    _close(reference, resident)

def test_partial_audio_cache_keeps_complete_capture_pairs(monkeypatch):
    from paranam.vulkan_hyper import training_data, cache_offsets, audio_cache_candidates
    x = np.arange(20, dtype=np.float32)
    y = np.arange(10, dtype=np.float32)
    captures = [(x, y), (x, y+1), (x+1, y+2)]
    block, inputs, targets = training_data(captures, max_samples=40)
    assert block.size == 40
    np.testing.assert_array_equal(inputs, [0, 0, -1])
    np.testing.assert_array_equal(targets, [20, 30, -1])
    np.testing.assert_array_equal(cache_offsets((inputs, targets), 1, [(1, 2)], 3), [[2, 35]])
    assert cache_offsets((inputs, targets), 2, [(2, 0)], 3) is None
    monkeypatch.delenv("PARANAM_VULKAN_AUDIO_CACHE_MB", raising=False)
    candidates = list(audio_cache_candidates(captures))
    assert candidates[0][0].size == 70
    assert candidates[1][0].size == 30


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_resident_widths_share_physical_audio_allocation(dtype):
    from paranam.vulkan_model import VulkanA2, RECEPTIVE_FIELD
    frames = 2048
    block = np.linspace(-.1, .1, frames+RECEPTIVE_FIELD+frames, dtype=dtype)
    first = VulkanA2(3, frames, 1, .01, single_submit=True, data=block)
    with pytest.raises(RuntimeError, match="same Vulkan device"):
        VulkanA2(8, frames, 1, .01, device=999, single_submit=True, data=block, peer=first)
    second = VulkanA2(8, frames, 1, .01, single_submit=True, data=block, peer=first)
    assert second.lib.vk_a2_shares_audio(first.handle, second.handle)
    del first
    # The physical allocation and logical device must survive destruction of the owner.
    weights = np.zeros((1, second.count), np.float32)
    offsets = np.array([[0, frames+RECEPTIVE_FIELD]], np.uint32)
    coefficients = np.zeros((1, 8), np.float32)
    coefficients[:, 0] = 1.
    coefficients[:, 6] = 1.
    got = second.resident_step(weights, offsets, coefficients)
    target = block[frames+RECEPTIVE_FIELD:].astype(np.float32)[None, :]
    inputs = block[:frames+RECEPTIVE_FIELD].astype(np.float32)[None, :]
    expected = second.step(weights, inputs, target, coefficients)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("data", [False, True])
def test_split_device_conditioner_residual_fft(tmp_path, monkeypatch, capsys, data):
    """Exercise the actual device Adam/conditioner with cached spectra, both streamed and resident."""
    monkeypatch.delenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "8")
    test_split_device_conditioner(tmp_path, monkeypatch, capsys, data, "Adam", residual=True)


@pytest.mark.parametrize("flavor", ["full", "lite"])
@pytest.mark.parametrize("data", [False, True])
def test_single_width_device_conditioner(tmp_path, monkeypatch, capsys, flavor, data):
    from paranam.fast_cpu_training import Model, read
    from tests.paranam.test_vulkan_a2 import _default_device_index

    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SINGLE_SUBMIT", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SPLIT_SUBMIT", raising=False)
    kwargs = dict(flavor=flavor, data=data, batch=3, epochs=1, optimizer="AdamW")
    reference = _train(tmp_path / "cpu", monkeypatch, device=False, **kwargs)
    one = _train(tmp_path / "one", monkeypatch, device=True, **kwargs)
    index = _default_device_index()
    monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{index},{index}")
    split = _train(tmp_path / "split", monkeypatch, device=True, **kwargs)
    out = capsys.readouterr().out
    # All three runs are cpugrad GPU jobs; the legacy device/data switches
    # and the device split do not move the conditioner onto the GPU.
    assert out.count("GPU: A2 on cpugrad/gpugrad") == 3
    assert "hypernetwork and Adam on Vulkan" not in out
    assert "two submissions per device" not in out
    _close(reference, one)
    _close(one, split)
    # Verify both the real export and the same snapshot with a legacy packed
    # network config (only the flavor was stored by older/native test jobs).
    from paranam.export_metadata import finalize_native_export
    job = tmp_path / "one" / "job"
    spec = read(job / "spec.json")
    legacy = spec["model"]["net"]["config"]
    legacy.pop("sizes")
    legacy.pop("size")
    checkpoint_model = read(job / "member-0" / "model_parametric.pnam")
    progress = read(job / "progress.json")
    exported = read(Path(progress["export"]))
    from paranam.native_export_metrics import read_export_template
    recovered = finalize_native_export(checkpoint_model, spec, template=read_export_template(job, 0))
    assert exported["architecture"] == recovered["architecture"] == "HyperWaveNet"
    child = next(c for c in checkpoint_model["config"]["submodels"] if c["name"] == flavor)
    assert len(exported["weights"]) == len(recovered["weights"]) == child["weight_count"]
    np.testing.assert_array_equal(exported["weights"], recovered["weights"])

    for name, result in (("cpu", reference), ("one", one), ("split", split)):
        initial = Model(read(tmp_path / name / "job" / "fast-cpu-template.json"))
        boundary = len(initial.groups[0])
        inactive = range(boundary) if flavor == "full" else range(boundary, len(initial.params))
        for i in inactive:
            np.testing.assert_array_equal(result[f"w{i}"], initial.params[i])
            assert not np.any(result[f"m{i}"])
            assert not np.any(result[f"v{i}"])


@pytest.mark.parametrize("flavor", ["full", "lite"])
def test_single_width_device_resume_with_fallback(tmp_path, monkeypatch, flavor):
    kwargs = dict(device=True, data=True, mute=True, flavor=flavor, optimizer="AdamW")
    straight = _train(tmp_path / "straight", monkeypatch, **kwargs)
    resumed = _train(tmp_path / "resumed", monkeypatch, resume_after=1, **kwargs)
    _equal(straight, resumed)


@pytest.mark.parametrize("flavor, data, split, device", [
    ("packed", False, False, True), ("full", True, False, True),
    ("lite", True, True, True), ("packed", True, False, False),
])
def test_prefetch_preserves_training(tmp_path, monkeypatch, capsys, flavor, data, split, device):
    """Same shuffled batches, loss and Adam state with or without host overlap."""
    from tests.paranam.test_vulkan_a2 import _default_device_index

    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SINGLE_SUBMIT", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_SPLIT_SUBMIT", raising=False)
    if split:
        index = _default_device_index()
        monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{index},{index}")
    kwargs = dict(device=device, data=data, flavor=flavor, batch=2 if split else 1,
                  epochs=1, mute=True, optimizer="AdamW")
    monkeypatch.setenv("PARANAM_VULKAN_PREFETCH", "0")
    sequential = _train(tmp_path / "sequential", monkeypatch, **kwargs)
    monkeypatch.setenv("PARANAM_VULKAN_PREFETCH", "1")
    overlapped = _train(tmp_path / "prefetched", monkeypatch, **kwargs)
    out = capsys.readouterr().out
    # Host batch-preparation prefetch still exists on cpugrad; only the
    # resident conditioner/transfer-slot machinery is gone.
    assert out.count("asynchronous batch preparation") == 1
    assert out.count("GPU: A2 on cpugrad/gpugrad") == 2
    assert "hypernetwork and Adam on Vulkan" not in out
    _equal(sequential, overlapped)


def test_prefetch_prepares_next_batch_before_gpu_step_returns(tmp_path, monkeypatch, capsys):
    import threading
    from paranam import fast_cpu_training, gpugrad_model

    ready = threading.Event()
    calls = []
    prepare = fast_cpu_training.prepare_training_batch
    # cpugrad has no resident DeviceConditioner; the GPU step whose
    # execution host preparation must overlap is GpugradPair.step.
    step = gpugrad_model.GpugradPair.step

    def observed_prepare(*args, **kwargs):
        result = prepare(*args, **kwargs)
        calls.append(threading.current_thread().name)
        if len(calls) == 2:
            ready.set()
        return result

    def observed_step(self, *args, **kwargs):
        assert ready.wait(10), "next host batch must be prepared while current GPU step is in flight"
        return step(self, *args, **kwargs)

    monkeypatch.setenv("PARANAM_VULKAN_PREFETCH", "1")
    monkeypatch.setattr(fast_cpu_training, "prepare_training_batch", observed_prepare)
    monkeypatch.setattr(gpugrad_model.GpugradPair, "step", observed_step)
    _train(tmp_path, monkeypatch, device=True, data=False, epochs=1)
    assert len(calls) == 3
    assert all(name.startswith("vulkan-prefetch") for name in calls)
    out = capsys.readouterr().out
    assert "GPU: A2 on cpugrad/gpugrad" in out
    assert "hypernetwork and Adam on Vulkan" not in out


@pytest.mark.parametrize("flavor, split", [("packed", False), ("full", False), ("lite", True)])
def test_vram_double_buffer_preserves_device_adam(tmp_path, monkeypatch, capsys, flavor, split):
    from tests.paranam.test_vulkan_a2 import _default_device_index

    monkeypatch.delenv("PARANAM_VULKAN_DOUBLE_BUFFER", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_TEST_UPLOAD_QUEUE", "1")
    monkeypatch.setenv("PARANAM_VULKAN_PREFETCH", "1")
    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    if split:
        index = _default_device_index()
        monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{index},{index}")
    kwargs = dict(device=True, data=False, flavor=flavor, batch=2 if split else 1, epochs=1,
                  optimizer="AdamW", residual=True)
    monkeypatch.setenv("PARANAM_VULKAN_DOUBLE_BUFFER", "0")
    baseline = _train(tmp_path / "baseline", monkeypatch, **kwargs)
    monkeypatch.delenv("PARANAM_VULKAN_DOUBLE_BUFFER")
    buffered = _train(tmp_path / "buffered", monkeypatch, double_buffer=False, **kwargs)
    out = capsys.readouterr().out
    # cpugrad declares prefetch=False (no transfer slots), so the legacy
    # VRAM double-buffer option/env is a no-op: host prefetch only, and
    # training (host Adam included) is bit-identical either way.
    assert "Vulkan VRAM double buffering" not in out
    assert out.count("asynchronous batch preparation") == 2
    assert out.count("GPU: A2 on cpugrad/gpugrad") == 2
    assert "hypernetwork and Adam on Vulkan" not in out
    _equal(baseline, buffered)



@pytest.mark.parametrize("data,split,flavor", [(False, False, "packed"), (True, False, "full"),
                                              (True, True, "lite"), (False, True, "packed")])
def test_waveform_only_resident_batches(tmp_path, monkeypatch, data, split, flavor):
    """MSE shares use local gradients, not an unnecessary spectral exchange or CPU Adam."""
    from paranam.vulkan_hyper import DeviceConditioner
    from tests.paranam.test_vulkan_a2 import _default_device_index

    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    if split:
        index = _default_device_index()
        monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{index},{index}")
    kwargs = dict(device=True, data=data, mute=True, flavor=flavor, batch=3 if split else 1,
                  optimizer="AdamW", epochs=1)
    monkeypatch.setenv("PARANAM_VULKAN_RESIDENT_MSE", "0")
    old = _train(tmp_path / "old", monkeypatch, **kwargs)
    monkeypatch.setenv("PARANAM_VULKAN_RESIDENT_MSE", "1")
    calls = []
    original = DeviceConditioner.waveform_step

    def observed(self, controls, samples, targets, offsets, coefficients):
        assert not np.any(coefficients[:, 3])
        calls.append(offsets is not None)
        return original(self, controls, samples, targets, offsets, coefficients)

    monkeypatch.setattr(DeviceConditioner, "waveform_step", observed)
    new = _train(tmp_path / "new", monkeypatch, **kwargs)
    # cpugrad runs the resident waveform step directly without creating a
    # legacy DeviceConditioner.
    assert calls == []
    _close(old, new)


def test_compact_conditioner_norm_matches_legacy(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_COMPACT_NORM", "0")
    kwargs = dict(device=True, data=True, mute=True, epochs=1)
    reference = _train(tmp_path / "legacy", monkeypatch, **kwargs)
    monkeypatch.setenv("PARANAM_VULKAN_COMPACT_NORM", "1")
    compact = _train(tmp_path / "compact", monkeypatch, **kwargs)
    _close(reference, compact)



def test_shared_film_conditioner_matches_numpy():
    from paranam.fast_cpu_model import FilmBranch
    from paranam.vulkan_hyper import VulkanFilm
    rng = np.random.default_rng(4)
    layout = [("a._layers.0._conv.weight", (8, 8, 6)),
              ("a._layers.0._input_mixer.weight", (8, 1, 1)),
              ("a._layers.0._conv.bias", (8,)),
              ("a._layers.0._1x1.weight", (8, 8, 1))]
    shapes = [(16, 3), (16,), (16, 16), (16,)]
    n = sum(int(np.prod(s)) for s in shapes)
    state = rng.normal(0, .1, n+16).astype(np.float32)
    base = rng.normal(0, .1, sum(int(np.prod(s)) for _, s in layout)).astype(np.float32)
    branch = FilmBranch(base, Conditioner(state, shapes), layout)
    gpu = VulkanFilm(branch)
    for _ in range(2):
        controls = rng.normal(0, .1, 3).astype(np.float32)
        expected = branch.forward(controls)
        grads = [rng.normal(0, .1, w.shape).astype(np.float32) for w in expected]
        reference = branch.backward(*grads)
        observed = gpu.forward(controls)
        for actual, ref in zip(observed, expected):
            np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-6)
        for actual, ref in zip(gpu.backward(*grads), reference):
            np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=2e-6)
        for param in [base, *branch.net.params]:
            param += .005


@pytest.mark.parametrize("half", [False, True])
def test_audio_cache_budget_uses_smallest_gpu_and_actual_precision(monkeypatch, half):
    from paranam.vulkan_hyper import audio_cache_candidates
    from paranam.vulkan_model import resident_audio_budget, resident_audio_dtype
    MiB = 1 << 20
    # 2 devices, 2 widths; each old engine needs 32 MiB to replace.
    lib = SimpleNamespace(vk_a2_audio_budget=lambda h: h,
                          vk_a2_engine_bytes=lambda h: 32*MiB,
                          vk_a2_audio_range=lambda h: 1024*MiB)
    parts = [[SimpleNamespace(lib=lib, handle=b*MiB, precision_flags=4 if half else 0)
              for b in (512, 132)] for _ in range(2)]
    pair = SimpleNamespace(active_sides=(0, 1), devices=[0, 1], _side_engines=lambda side: parts[side])
    assert resident_audio_budget(pair) == 4*MiB
    assert resident_audio_dtype(pair) == np.dtype(np.float16 if half else np.float32)
    monkeypatch.setenv("PARANAM_VULKAN_AUDIO_CACHE_MB", "4096")
    # Use small captures with a diagnostic limit; the budget is in bytes,
    # and FP32 must preserve values that cannot be represented in FP16.
    monkeypatch.setenv("PARANAM_VULKAN_AUDIO_CACHE_MB", str(80/MiB))
    x = np.linspace(.00123456, .02345678, 10, dtype=np.float32)
    captures = [(x, x), (x, x*2)]
    block, inputs, targets = next(audio_cache_candidates(captures, pair=pair))
    assert block.nbytes <= 80
    assert block.dtype == resident_audio_dtype(pair)
    np.testing.assert_array_equal(block[:10], x.astype(block.dtype))
    assert (inputs >= 0).sum() == (2 if half else 1)
    parts[0][1].handle = 128*MiB
    assert list(audio_cache_candidates(captures, pair=pair)) == []


@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
@pytest.mark.parametrize("active", [(0,), (1,), (0,1)])
def test_film_resident_adam_shared_state(optimizer, active):
    import copy
    from paranam.fast_cpu_model import FilmBranch
    from paranam.fast_cpu_training import optimize
    from paranam.vulkan_hyper import VulkanFilm
    rng = np.random.default_rng(745)
    layout = [("a._layers.0._conv.weight",(8,8,6)),
              ("a._layers.0._conv.bias",(8,))]
    shapes = [(16,3),(16,),(16,16),(16,)]
    branch = FilmBranch(rng.normal(0,.1,392).astype(np.float32),
        Conditioner(rng.normal(0,.1,sum(int(np.prod(s)) for s in shapes)+16).astype(np.float32),shapes),layout)
    ref = copy.deepcopy(branch)
    params = [branch.base,*branch.net.params]
    expected = [ref.base,*ref.net.params]
    moments = [(np.zeros_like(p),np.zeros_like(p)) for p in params]
    reference = [(m.copy(),v.copy()) for m,v in moments]
    opt = dict(class_=optimizer,weight_decay=.00004)
    opt["class"] = optimizer
    gpu = VulkanFilm(branch)
    gpu.configure_optimizer(params,moments,opt,.3)
    for step in range(1,5):
        controls = rng.uniform(0,1,3).astype(np.float32)
        weights = ref.forward(controls)
        grads = [rng.normal(0,.02,w.shape).astype(np.float32) if i in active
                 else np.zeros_like(w) for i,w in enumerate(weights)]
        for got,w in zip(gpu.forward(controls),weights):
            np.testing.assert_allclose(got,w,rtol=3e-5,atol=3e-6)
        g = ref.backward(*grads)
        norm = sum(np.sum(x.astype(np.float64)**2) for x in g)
        observed = gpu.backward(*grads)
        assert observed == pytest.approx(norm,rel=3e-5)
        optimize(expected,g,reference,step,[1e-4]+[2e-4]*(len(params)-1),opt,.3)
        gpu.update(observed,step,1e-4,2e-4)
        if step == 2:
            gpu.release()  # checkpoint/restore with the shared moment layout
            gpu = VulkanFilm(branch)
            gpu.configure_optimizer(params,moments,opt,.3)
    gpu.release()
    for a,b in zip(params,expected):
        np.testing.assert_allclose(a,b,rtol=3e-4,atol=3e-6)
    for av,bv in zip(moments,reference):
        for a,b in zip(av,bv):
            np.testing.assert_allclose(a,b,rtol=3e-4,atol=3e-7)


@pytest.mark.parametrize("split,active,residual", [(False,(0,1),False),(False,(1,),True),(True,(0,),False)])
def test_resident_joined_preserves_loss_and_pending_adam(tmp_path,monkeypatch,split,active,residual):
    from paranam.fast_cpu_training import Model
    from paranam.fast_cpu_loss import waveform_coefficients
    from paranam.vulkan_hyper import DeviceConditioner
    from tests.paranam.test_vulkan_a2 import _parametric_job,read,_default_device_index
    for name in ("FP16","PACKED","COOP","AUTOTUNE"):
        monkeypatch.setenv("PARANAM_VULKAN_"+name,"0")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL",str(int(residual)))
    n,batch=1153,4
    job=_parametric_job(tmp_path,n,batch,1,vulkan=True)
    template=read(job/"fast-cpu-template.json")
    rng=np.random.default_rng(489)
    size=6346+n*6
    capture=rng.normal(0,.08,size).astype(np.float32)
    target=rng.normal(0,.08,size).astype(np.float32)
    data=np.concatenate([capture,target])
    offsets=np.array([[i*n,size+6346+i*n] for i in range(batch)],np.uint32)
    odd=np.array([[i*n,size+6346+i*n] for i in (0,1,2,4)],np.uint32)
    opt={"class":"AdamW","weight_decay":.00004}
    device=_default_device_index()
    def run(reuse):
        model=Model(template)
        moments=[(np.zeros_like(p),np.zeros_like(p)) for p in model.params]
        pair=vulkan_model.VulkanPair(n,batch,model.scales,active_sides=active,
            devices=[device,device] if split else [device],channels=model.channels)
        trainer=DeviceConditioner(pair,model,moments,opt,.3,-60.,data)
        controls=np.array([.25],np.float32)
        norms=[]
        for step,off in enumerate((odd,offsets[[2,0,3,1]],offsets,odd),1):
            monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS",str(int(reuse)))
            t=np.stack([data[int(i):int(i)+n] for i in off[:,1]])
            settings=dict(waveform_loss="dual_file_esr_level",dual_raw_weight=.5,
                dual_pre_emphasis=.85,rms_level_weight=.1,rms_level_min_rms_dbfs=-70.)
            co=waveform_coefficients(t,settings,(.01,.02),False,.7)
            co[:,3]=0 if step==3 else .0005
            if step==3:
                squares=trainer.waveform_step(controls,None,None,off,co)
            else:
                squares=trainer.step_data(controls,off,co)
            if reuse:
                assert trainer.active_joined is (step in (2,3))
            norms.append(squares)
            trainer.update(squares,step,1e-4,2e-4)
        trainer.release()
        return norms, model.params, moments
    a,b=run(False),run(True)
    np.testing.assert_allclose(a[0],b[0],rtol=5e-3,atol=1e-9)
    for x,y in zip(a[1],b[1]):
        np.testing.assert_allclose(x,y,rtol=3e-3,atol=1e-4)
    for av,bv in zip(a[2],b[2]):
        for x,y in zip(av,bv):
            assert np.linalg.norm(x-y)<.02*max(np.linalg.norm(x),1e-9)


def test_mixed_resident_partition_keeps_every_loss_row():
    from paranam.vulkan_hyper import mixed_resident_groups
    n=1153
    rows=np.array([(i*n,8000+i*n) for i in (0,1,2,4,7,8,8,11)],np.uint32)
    plan=mixed_resident_groups(rows,n,[(0,4),(4,8)])
    assert sorted(i for _,_,g in plan for i in g.ravel())==list(range(8))
    assert [(d,n,len(g)) for d,n,g in plan]==[(0,1,1),(0,3,1),(1,1,4)]
    for _,segments,g in plan:
        if segments>1:
            assert np.all(np.diff(rows[g],axis=1)==n)


@pytest.mark.parametrize("waveform", [False, True])
def test_mixed_and_async_resident_preserve_optimizer(tmp_path,monkeypatch,waveform):
    from paranam.fast_cpu_training import Model
    from paranam.fast_cpu_loss import waveform_coefficients
    from paranam.vulkan_hyper import DeviceConditioner
    from paranam import native_autotune
    from tests.paranam.test_vulkan_a2 import _parametric_job,read,_default_device_index
    for name in ("FP16","PACKED","COOP","AUTOTUNE"):
        monkeypatch.setenv("PARANAM_VULKAN_"+name,"0")
    monkeypatch.setenv("PARANAM_NATIVE_AUTOTUNE","1")
    monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS","auto")
    monkeypatch.setattr(vulkan_model,"physical_engine",lambda e: True)
    n,batch=1153,4
    job=_parametric_job(tmp_path,n,batch,1,vulkan=True)
    template=read(job/"fast-cpu-template.json")
    rng=np.random.default_rng(945)
    size=6346+n*6
    data=rng.normal(0,.08,size*2).astype(np.float32)
    offsets=np.array([[i*n,size+6346+i*n] for i in (0,1,2,4)],np.uint32)
    targets=np.stack([data[int(i):int(i)+n] for i in offsets[:,1]])
    settings=dict(waveform_loss="dual_file_esr",dual_raw_weight=.5,dual_pre_emphasis=.85)
    co=waveform_coefficients(targets,settings,(.01,.02),False,.7)
    co[:,3]=0 if waveform else .0005
    def choose(kind,key,reference,candidates,trial,**kwargs):
        # Exercise candidate on software Vulkan regardless of its speed.
        a,_=trial(reference)
        b,_=trial(candidates[0])
        assert native_autotune.equivalent(a,b,kwargs["tolerance"])
        return candidates[0],{}
    monkeypatch.setattr(native_autotune,"choose",choose)
    monkeypatch.setattr(native_autotune,"measure",lambda call:(call(),1.))
    def run(mode):
        model=Model(template)
        moments=[(np.zeros_like(p),np.zeros_like(p)) for p in model.params]
        pair=vulkan_model.VulkanPair(n,batch,model.scales,active_sides=(0,),
            devices=[_default_device_index()],channels=model.channels)
        trainer=DeviceConditioner(pair,model,moments,{"class":"AdamW","weight_decay":.00004},None,-60.,data)
        controls=np.array([.25],np.float32)
        if mode=="probe":
            arrays=[*model.params,*(a for mv in moments for a in mv)]
            initial=[a.copy() for a in arrays]
            def probe_steps():
                for step in (1,2):
                    squares=trainer._raw_resident(controls,offsets,co,waveform)
                    trainer.update(squares,step,1e-4,2e-4)
            measured=native_autotune.isolated_optimizer_probe(arrays,probe_steps,trainer.release)
            assert any(not np.array_equal(a,b) for a,b in zip(measured,initial))
            for a,b in zip(arrays,initial):
                np.testing.assert_array_equal(a,b)
        if mode=="mixed":
            # A rare shuffled geometry must not allocate or tune anything.
            for _ in range(2):
                assert trainer._mixed_resident(controls,offsets,co,waveform) is None
                assert not hasattr(trainer,"mixed_engines")
        for step in (1,2):
            if mode=="mixed":
                squares=trainer._mixed_resident(controls,offsets,co,waveform)
                assert squares is not None
            else:
                squares=trainer._raw_resident(controls,offsets,co,waveform,async_submit=mode=="async")
            trainer.update(squares,step,1e-4,2e-4)
        trainer.release()
        return [*model.params,*[x for mv in moments for x in mv]]
    reference=run("normal")
    for mode in ("mixed","async","probe"):
        actual=run(mode)
        for a,b in zip(reference,actual):
            np.testing.assert_allclose(a,b,rtol=3e-3,atol=2e-5)
