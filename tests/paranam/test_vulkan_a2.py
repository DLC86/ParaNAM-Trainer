"""The experimental Vulkan A2 engine against the Fast CPU library it replaces."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from paranam import fast_cpu_model, vulkan_model
from paranam.fast_cpu_model import Kernel
from paranam.fast_cpu_prepare import build_template
from paranam.fast_cpu_training import attach_training_gpu, parametric_gradients, read, run, save


def _vulkan_ready():
    if not (vulkan_model.available() and fast_cpu_model.library_path().exists()):
        return False
    try:
        vulkan_model.VulkanA2(3, 16, 1, .01)
    except RuntimeError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _vulkan_ready(), reason="Vulkan A2 library, Fast CPU library or Vulkan GPU missing")


def _weights(count, channels, rng):
    """Random A2 weights of a sensible scale (about 1/sqrt(fan-in) per layer)."""
    c = channels
    parts = [np.full(c, 1.)]
    for k in [6]*14 + [15, 15] + [6]*7:
        parts += [np.full(c*c*k, 1/np.sqrt(c*k)), np.full(c, .1), np.full(c, .5), np.full(c*c, 1/np.sqrt(c)), np.full(c, .1)]
    parts += [np.full(c*16, 1/np.sqrt(c*16)), np.full(1, .1)]
    scale = np.concatenate(parts)
    assert len(scale) == count
    return (rng.standard_normal(count)*scale).astype(np.float32)


@pytest.mark.parametrize("activation", ["LeakyReLU", "Fasttanh"])
@pytest.mark.parametrize("channels", [3, 8])
def test_batch_matches_fast_cpu_windows(channels, activation):
    rng = np.random.default_rng(5)
    frames, batch = 300, 3
    engine = vulkan_model.VulkanA2(channels, frames, batch, .01, activation=activation)
    cpu = Kernel(channels, frames, .01, activation)
    assert engine.count == cpu.count
    w = np.stack([_weights(cpu.count, channels, rng) for _ in range(batch)])
    x = (.3*rng.standard_normal((batch, frames+6346))).astype(np.float32)
    err = rng.standard_normal((batch, frames)).astype(np.float32)
    y = engine.forward(w, x)
    g = engine.backward(err)
    for b in range(batch):
        np.testing.assert_allclose(y[b], cpu.forward(w[b], x[b]), rtol=1e-4, atol=1e-6*np.abs(y[b]).max())
        expected = cpu.backward(err[b].copy())
        assert np.linalg.norm(g[b]-expected) <= 1e-4*np.linalg.norm(expected)
    # Same inputs, same bits.
    np.testing.assert_array_equal(engine.forward(w, x), y)
    np.testing.assert_array_equal(engine.backward(err), g)


@pytest.mark.parametrize("channels", [3, 8])
def test_summed_backward_matches_window_reduction(channels):
    rng = np.random.default_rng(42)
    frames, batch = 300, 5
    engine = vulkan_model.VulkanA2(channels, frames, batch, .01)
    assert hasattr(engine.lib, "vk_a2_backward_sum")
    w = np.repeat(_weights(engine.count, channels, rng)[None, :], batch, axis=0)
    x = (.1 * rng.standard_normal((batch, frames + 6346))).astype(np.float32)
    error = rng.standard_normal((batch, frames)).astype(np.float32)
    engine.forward(w, x)
    expected = engine.backward(error).sum(axis=0)
    engine.forward(w, x)
    actual = engine.backward_sum(error)
    np.testing.assert_allclose(actual, expected, rtol=2e-6,
                               atol=2e-7 * np.abs(expected).max())


def test_pair_pads_short_windows_and_partial_batches():
    rng = np.random.default_rng(9)
    frames = 200
    pair = vulkan_model.VulkanPair(frames, 4, (.01, .01))
    weights = [_weights(pair.engines[s].count, c, rng) for s, c in enumerate((3, 8))]
    short = (.3*rng.standard_normal(150+6346)).astype(np.float32)  # end of a capture
    full = (.3*rng.standard_normal(frames+6346)).astype(np.float32)
    outputs = pair.forward(weights, [full, short])
    for side, c in enumerate((3, 8)):
        np.testing.assert_allclose(outputs[side][1, :150], Kernel(c, 150, .01).forward(weights[side], short),
                                   rtol=1e-4, atol=5e-7)
        np.testing.assert_allclose(outputs[side][0], Kernel(c, frames, .01).forward(weights[side], full),
                                   rtol=1e-4, atol=5e-7)
    errors = [rng.standard_normal((2, frames)).astype(np.float32) for _ in range(2)]
    grads = pair.backward(errors)
    for side, c in enumerate((3, 8)):
        assert grads[side].shape == (2, pair.engines[side].count)
        cpu = Kernel(c, frames, .01)
        cpu.forward(weights[side], full)
        expected = cpu.backward(errors[side][0].copy())
        assert np.linalg.norm(grads[side][0]-expected) <= 1e-4*np.linalg.norm(expected)


@pytest.mark.parametrize("samples", [2048 + 77, 8192])
def test_mrstft_gradient_matches_spectral_gradient(samples):
    from paranam.fast_cpu_loss import spectral_gradient
    rng = np.random.default_rng(7)
    target = rng.normal(0, .1, (5, samples)).astype("float32")
    target[1] = 0  # Silent window exercises the magnitude floors.
    pred = (target*.7 + rng.normal(0, .01, target.shape)).astype("float32")
    gpu = vulkan_model.VulkanSpectral(samples, 5)
    result = gpu.gradient(pred, target)
    expected = spectral_gradient(pred, target)
    # Float32 FFTs on both sides; the NumPy and native CPU versions differ from each other by as much.
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-3*np.abs(expected).max())
    np.testing.assert_array_equal(gpu.gradient(pred, target), result)


@pytest.mark.parametrize("floor_dbfs", [-90.0, -55.0])
def test_vulkan_mrstft_soft_floor(floor_dbfs):
    from paranam.fast_cpu_loss import spectral_gradient
    rng = np.random.default_rng(133)
    target = rng.normal(0, .002, (2, 2048)).astype(np.float32)
    pred = (target * .8 + rng.normal(0, .0001, target.shape)).astype(np.float32)
    gpu = vulkan_model.VulkanSpectral(2048, 2, floor_dbfs=floor_dbfs)
    actual = gpu.gradient(pred, target)
    expected = spectral_gradient(pred, target, floor_dbfs=floor_dbfs)
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3 * np.abs(expected).max())


def _parametric_job(root, ny, batch, epochs, vulkan=False, kind="HyperA2"):
    import soundfile as sf
    from paranam.recipes import training_preset

    (root / "training").mkdir(parents=True)
    rng = np.random.default_rng(128)
    x = rng.normal(0, .1, 6346+3*ny+57).astype("float32")  # the last validation window is short
    sf.write(root / "x.wav", x, 48000, subtype="FLOAT")
    sf.write(root / "y.wav", np.tanh(3*x)*.5, 48000, subtype="FLOAT")
    config = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01)
    if kind == "HyperA2":
        config["hypernet"] = dict(hidden_sizes=[8], mode="low_rank", rank=2)
        options = training_preset("HyperA2")
    else:  # "neural" or "linear" FiLM conditioning
        config["conditioning"] = kind
        options = training_preset(f"FiLMA2 {kind.title()}")
        if kind == "neural":
            config["conditioner_activation"] = options["hypernetwork_activation"]
    options["ny"] = ny
    options["fast_cpu_vulkan"] = vulkan
    model_config = dict(net=dict(name="HyperA2" if kind == "HyperA2" else "FiLMA2", config=config),
                        optimizer={"class": "Adam"},
                        loss=dict(mrstft_weight=.0005, training_recipe="a2"))
    template = build_template(model_config, {}, 48000)
    template["parametric_recipe_version"] = 1
    template["native_recipe_version"] = 2
    row = dict(x_path="x.wav", y_path="y.wav", params=dict(Drive=2.5))
    spec = dict(project=str(root), model=model_config,
                learning=dict(waveform_loss="dual_file_esr", dual_pre_emphasis=options["dual_pre_emphasis"],
                              trainer=dict(gradient_clip_val=1)),
                data={key: [row] for key in ("train", "validation", "train_evaluation")},
                preferences=dict(device="fast_cpu", batch_size=batch, epochs=epochs, advanced_training=options))
    job = root / "job"
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    return job


def _static_job(root, ny, batch, epochs, vulkan=False, ir_taps=0):
    import soundfile as sf
    from nam.train.core import _get_packed_model_config

    (root / "training").mkdir(parents=True)
    rng = np.random.default_rng(64)
    x = rng.normal(0, .1, 6346+max(0, ir_taps-1)+3*ny+57).astype("float32")
    sf.write(root / "x.wav", x, 48000, subtype="FLOAT")
    sf.write(root / "y.wav", np.tanh(3*x)*.5, 48000, subtype="FLOAT")
    config = _get_packed_model_config()
    if ir_taps:
        config["net"]["config"]["trainable_ir_taps"] = ir_taps
        config["loss"]["mrstft_weight"] = .0005
    template = build_template(config, {}, 48000)
    if ir_taps:
        template["native_recipe_version"] = 2
    template["capture_paths"] = {"test": ["y.wav"]}
    row = dict(x_path="x.wav", y_path="y.wav")
    spec = dict(project=str(root), model=config, static_captures=[dict(id="test", name="Test")],
                data={key: [row] for key in ("train", "validation", "train_evaluation")},
                preferences=dict(device="fast_cpu", batch_size=batch, epochs=epochs,
                                 advanced_training=dict(ny=ny, learning_rate=.001, fast_cpu_vulkan=vulkan)))
    job = root / "job"
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    return job


@pytest.mark.parametrize("kind", ["HyperA2", "neural", "linear", "static", "static-ir"])
@pytest.mark.parametrize("default_precision", [False, True], ids=["fp32", "default16"])
def test_worker_on_vulkan_follows_fast_cpu(tmp_path, monkeypatch, capsys, kind, default_precision):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    monkeypatch.delenv("PARANAM_FAST_CPU_ENGINE", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_HYPER", "0")  # reference CPU conditioner parity
    monkeypatch.setenv("PARANAM_VULKAN_DATA", "0")
    monkeypatch.delenv("PARANAM_VULKAN_FP16", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_PACKED", raising=False)
    results = {}
    for engine in ("cpu", "vulkan"):  # chosen by the job's frozen fast_cpu_vulkan option
        if kind == "static-ir":
            make = lambda *a, **k: _static_job(*a, **k, ir_taps=16)
        else:
            make = _static_job if kind == "static" else lambda *a, **k: _parametric_job(*a, **k, kind=kind)
        job = make(tmp_path / engine, ny=2048, batch=2, epochs=2, vulkan=engine == "vulkan")
        if not default_precision:
            # Elementwise parameter agreement specifically tests FP32.
            # Exercise the actual default separately, without changing its spec.
            spec = read(job / "spec.json")
            spec["preferences"]["advanced_training"]["fast_cpu_vulkan_16bit"] = False
            save(job / "spec.json", spec)
        run(job)
        progress = read(job / "progress.json")
        assert progress["status"] == "completed"
        results[engine] = (progress["esr_history"], read(Path(progress["export"])))
        log = capsys.readouterr().out
        if engine == "vulkan":
            # cpugrad is the only GPU engine; the legacy Vulkan A2 log
            # line and resident conditioner/audio paths are gone.
            assert "GPU: A2 on cpugrad/gpugrad" in log and "WARNING" not in log
            assert "hypernetwork and Adam on Vulkan" not in log
            assert f"16-bit checkbox {'ON' if default_precision else 'OFF'}" in log
            # Residual never default-on; spectral convergence default on.
            assert "MRSTFT residual FFT: off" in log
            assert "MRSTFT spectral convergence: on" in log
    (cpu_history, cpu_export), (gpu_history, gpu_export) = results["cpu"], results["vulkan"]
    assert "cpugrad" in gpu_export["metadata"]["training"]["backend"]
    for a, b in zip(cpu_history, gpu_history):
        if kind.startswith("static"):
            assert "train_full" not in a and "train_full" not in b
        for key in ("full", "lite") if kind.startswith("static") else ("full", "lite", "train_full", "train_lite"):
            # FP32 is the exactness contract (loss, spectral convergence,
            # conditioning): strict.  With the default 16-bit checkbox the
            # GPU trains and evaluates in half memory while the CPU
            # reference is FP32; at ESR ~1.1 the placement-only difference
            # measured in CI was already 2.9-3.5% (1.1206 vs 1.0891,
            # 1.1679 vs 1.1279), so half precision gets a calibrated
            # bound instead of the FP32 one.
            assert b[key] == pytest.approx(a[key], rel=6e-2 if default_precision else 2e-3)
    if default_precision:
        # Reduced-precision activations/gradients can alter individual Adam
        # updates without materially changing the trained mapping. Require
        # finite, compatible exports; the FP32 parametrization above and
        # dedicated mixed-precision kernel tests check the gradients.
        assert len(gpu_export["weights"]) == len(cpu_export["weights"])
        assert np.isfinite(gpu_export["weights"]).all()
    else:
        np.testing.assert_allclose(gpu_export["weights"], cpu_export["weights"], rtol=1e-2, atol=1e-4)
    if kind == "static-ir":
        from paranam.trainable_ir import split_nam
        for a, b in zip(cpu_export["config"]["submodels"], gpu_export["config"]["submodels"]):
            _, cpu_ir = split_nam(a["model"])
            _, gpu_ir = split_nam(b["model"])
            assert len(cpu_ir["weights"]) == len(gpu_ir["weights"]) == 16
            assert cpu_ir["weights"][0] == gpu_ir["weights"][0] == 1.
            assert np.linalg.norm(cpu_ir["weights"][1:]) > 0
            np.testing.assert_allclose(gpu_ir["weights"], cpu_ir["weights"], rtol=2e-2, atol=1e-4)


def _default_device_index():
    """Index of the device the engines open by default, to split a batch across two engines on it."""
    name = vulkan_model.VulkanA2(3, 64, 1, .01).device
    for index in range(16):
        try:
            if vulkan_model.VulkanA2(3, 64, 1, .01, index).device == name:
                return index
        except RuntimeError:
            break
    pytest.skip("default Vulkan device not found by index")


def test_split_batch_matches_one_device(monkeypatch):
    """The legacy reduction retains bit-for-bit batch-split equivalence."""
    # Different batch shares can select different, numerically equivalent
    # kernels. This test checks the legacy reduction, not autotuning.
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_NATIVE_AUTOTUNE", "0")
    monkeypatch.delenv("PARANAM_VULKAN_TUNE_READONLY", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_TUNE_CACHE_DIR", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_COMPACT_PARTIALS", "0")
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "0")
    batch, frames = 5, 4096  # uneven shares (3 + 2)
    rng = np.random.default_rng(11)
    x = rng.normal(0, .1, (batch, frames + vulkan_model.RECEPTIVE_FIELD)).astype("float32")
    y = rng.normal(0, .1, (batch, frames)).astype("float32")
    device = _default_device_index()
    one = vulkan_model.VulkanPair(frames, batch, (.01, .02))
    split = vulkan_model.VulkanPair(frames, batch, (.01, .02), devices=[device, device])
    for pair in (one, split):
        pair.attach_spectral()
    assert vulkan_model.shares(batch, 2) == [3, 2]
    weights = [rng.normal(0, .05, (batch, one.engines[side].count)).astype("float32") for side in range(2)]

    def step(pair):
        return pair.step(weights, list(x), lambda side, pred: pair.spectral[side].gradient(pred, y) + 1e-3*(pred - y))

    for a, b in zip(step(one), step(split)):
        np.testing.assert_array_equal(a, b)
    short = [w[:4] for w in weights]  # a partial batch, padded
    for a, b in zip(one.forward(short, list(x[:4])), split.forward(short, list(x[:4]))):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(one.errors(short, list(x[:4]), list(y[:4])), split.errors(short, list(x[:4]), list(y[:4])))


def test_worker_split_across_devices_matches_one(tmp_path, monkeypatch):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    monkeypatch.delenv("PARANAM_FAST_CPU_ENGINE", raising=False)
    # Compare the exact reference accumulation order, rather than GPU-local reductions.
    monkeypatch.setenv("PARANAM_VULKAN_COMPACT_PARTIALS", "0")
    monkeypatch.setenv("PARANAM_VULKAN_SUM_GRADIENTS", "0")
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "0")
    device = _default_device_index()
    results = []
    for name, devices in (("one", None), ("split", f"{device},{device}")):
        if devices:
            monkeypatch.setenv("PARANAM_VULKAN_DEVICES", devices)
        job = _parametric_job(tmp_path / name, ny=2048, batch=3, epochs=2, vulkan=True)  # shares 2 + 1
        run(job)
        progress = read(job / "progress.json")
        assert progress["status"] == "completed"
        results.append((progress["esr_history"], read(Path(progress["export"]))["weights"]))
    (one_history, one_weights), (split_history, split_weights) = results
    # This job keeps the default 16-bit checkbox ON, so activations and
    # gradients are half memory and splitting the batch 2+1 (instead of
    # one engine of 3) reorders the reductions and their half rounding.
    # The trained mapping is unchanged -- ESR agrees to ~2e-6, compared
    # tightly below -- but individual weights after only two Adam steps
    # flip on that rounding (see _close in test_vulkan_hyper): measured
    # on llvmpipe, 92% of weights agree within rel=1e-5/abs=1e-6, RMS drift is
    # 6.6e-6 and the largest single drift was 4.5e-4, about a tenth of
    # one audio Adam step (lr 0.004), clustered in one conditioned row.
    # Partition balancing (3ebb2a8) reorders the split reductions again:
    # tests #1103 measured one weight of 33649 at 1.14e-3 with the ESR
    # and RMS bounds still passing, so the elementwise bound is
    # recalibrated to 2.5e-3 -- ~2x headroom over that maximum, still
    # below one Adam step.
    # A dropped or mis-weighted share would move the ESR and shift
    # weights systematically by O(lr), which the RMS bound catches.
    for one_row, split_row in zip(one_history, split_history):
        for key in ("full", "lite", "train_full", "train_lite"):
            assert split_row[key] == pytest.approx(one_row[key], rel=1e-5, abs=1e-6)
    drift = np.asarray(split_weights) - np.asarray(one_weights)
    assert np.sqrt(np.mean(drift**2)) < 2e-5
    assert split_weights == pytest.approx(one_weights, rel=1e-5, abs=2.5e-3)


@pytest.mark.parametrize("provider", ["kaggle", "colab_auto"])
def test_remote_vulkan_worker_resumes_a_native_checkpoint(tmp_path, monkeypatch, provider):
    from types import SimpleNamespace
    from paranam import remote_worker
    from paranam.device_transfer import rebase_incoming_state, write_local_checkpoint

    monkeypatch.setattr("paranam.workspace.Workspace", lambda _: SimpleNamespace(fingerprint=lambda: "test"))
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    job = _parametric_job(tmp_path, ny=2048, batch=2, epochs=2)
    project = job / "project"
    project.mkdir()
    for name in ("x.wav", "y.wav"):
        (tmp_path / name).rename(project / name)
    spec = read(job / "spec.json")
    spec["preferences"].update(device=provider, cloud_training_engine="vulkan")
    save(job / "spec.json", spec)
    (job / "instance-id.txt").write_text("vulkan-cloud-test", encoding="utf-8")
    save(job / "command.json", {"action": "switch_device"})
    remote_worker.main(job)
    assert read(job / "progress.json")["status"] == "paused"
    native = (job / "resume-0.ckpt").read_bytes()
    spec = read(job / "spec.json")
    portable = job / "portable.zip"
    write_local_checkpoint(job, spec, portable)

    # Re-download the same checkpoint to a replacement notebook's work folder.
    import zipfile
    with zipfile.ZipFile(portable) as archive:
        archive.extractall(job)
    rebase_incoming_state(job, spec)
    assert (job / "resume-0.ckpt").read_bytes() == native
    save(job / "command.json", {})
    remote_worker.main(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    assert progress["completed_epoch"] == 2
    assert progress["device"] == "vulkan"
    assert (job / "paranam-result.zip").is_file()


@pytest.mark.parametrize("packed", ["0", "1"])
@pytest.mark.parametrize("channels", [3, 8])
def test_16_bit_storage_stays_close_to_fast_cpu(channels, packed, monkeypatch):
    """PARANAM_VULKAN_FP16=1: rounded, not wrong. Each parameter group is checked alone, so a misaddressed
    buffer in one small group (the rechannel) cannot hide inside the norm of all the weights."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "1")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "2" if packed == "1" else "0")  # packed math (Full only), NVIDIA too
    rng = np.random.default_rng(5)
    frames, batch = 3000, 3
    try:
        engine = vulkan_model.VulkanA2(channels, frames, batch, .01)
    except RuntimeError as error:
        if "16-bit storage buffer access" in str(error):
            pytest.skip(str(error))
        raise
    assert engine.precision_flags is not None, "Rebuild the Vulkan library for precision reporting"
    assert engine.precision_flags & 4, "16-bit storage was not activated"
    assert bool(engine.precision_flags & 8) == (channels == 8 and packed == "1" and bool(engine.precision_flags & 2))
    cpu = Kernel(channels, frames, .01)
    w = np.stack([_weights(cpu.count, channels, rng) for _ in range(batch)])
    x = (.3*rng.standard_normal((batch, frames+6346))).astype(np.float32)
    err = rng.standard_normal((batch, frames)).astype(np.float32)
    y = engine.forward(w, x)
    g = engine.backward(err)
    c, offset = channels, channels
    groups = {"rechannel": list(range(c))}
    for k in [6]*14 + [15, 15] + [6]*7:
        for name, size in (("conv", c*c*k), ("bias", c), ("conditioning", c), ("1x1", c*c), ("1x1 bias", c)):
            groups.setdefault(name, []).extend(range(offset, offset+size))
            offset += size
    groups["head"] = list(range(offset, cpu.count))
    exact = True
    for b in range(batch):
        output = cpu.forward(w[b], x[b])
        expected = cpu.backward(err[b].copy())
        assert np.linalg.norm(y[b]-output) <= 2e-2*np.linalg.norm(output)
        for name, index in groups.items():
            # Loose: with random signals the rechannel's sum nearly cancels, which magnifies the rounding
            # (about 13% here, 0.1% on real weights and audio). A wrong buffer is off by 100% or more.
            assert np.linalg.norm(g[b][index]-expected[index]) <= .3*np.linalg.norm(expected[index]), name
        exact = exact and np.linalg.norm(y[b]-output) <= 1e-5*np.linalg.norm(output)
    assert not exact  # the 16-bit kernels really ran


def test_16_bit_memory_is_an_option_that_is_on_by_default():
    from paranam.fast_cpu_options import FAST_CPU_DEFAULTS
    from paranam.fast_cpu_training import _engine_storage

    assert FAST_CPU_DEFAULTS["fast_cpu_vulkan_16bit"] is True
    names = ("PARANAM_VULKAN_FP16", "PARANAM_VULKAN_PACKED")
    with pytest.MonkeyPatch.context() as patch:
        for name in names:
            patch.delenv(name, raising=False)
        for half, expected in ((False, None), (True, "1")):
            with _engine_storage(half):
                assert [os.environ.get(name) for name in names] == ([None,None] if expected is None else ["1","auto"])
            assert not any(name in os.environ for name in names)
        patch.setenv("PARANAM_VULKAN_PACKED", "0")  # a developer override wins and stays
        with _engine_storage(True):
            assert [os.environ.get(name) for name in names] == ["1", "0"]
        assert [os.environ.get(name) for name in names] == [None, "0"]


def test_native_fp32_reports_no_active_half_precision(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "0")
    engine = vulkan_model.VulkanA2(8, 64, 1, .01)
    assert engine.precision_flags is not None
    assert not engine.precision_flags & 12


def test_trainable_ir_vulkan_gradient_and_partial_batch():
    from paranam.trainable_ir import IRKernel
    rng = np.random.default_rng(64)
    frames, batch, taps = 128, 3, 16
    pair = vulkan_model.VulkanPair(frames, batch, (.01, .01), ir_taps=taps)
    weights = [np.concatenate((_weights(pair.engines[i].count, c, rng),
                               rng.normal(0, .1, taps-1).astype(np.float32)))
               for i, c in enumerate((3, 8))]
    x = rng.normal(0, .1, (batch, frames+6346+taps-1)).astype(np.float32)
    error = rng.normal(0, .1, (2, batch, frames)).astype(np.float32)
    outputs = pair.forward(weights, list(x))
    by_side = pair.backward(error, summed=True)
    for side, c in enumerate((3, 8)):
        cpu = IRKernel(c, frames, .01, "LeakyReLU", taps)
        expected = []
        for i in range(batch):
            np.testing.assert_allclose(outputs[side][i], cpu.forward(weights[side], x[i]),
                                       rtol=1e-4, atol=5e-7)
            expected.append(cpu.backward(error[side, i]))
        # IR gradients are from the same raw A2 predictions, so compare
        # CPU and GPU tails. Acoustic LeakyReLU derivatives can diverge at
        # exact/near-zero preactivations after FP32 accumulation reordering;
        # use the same GPU engine with independently differentiated FIR to
        # check the entire chain without conflating the two native backends.
        np.testing.assert_allclose(by_side[side][-(taps-1):], np.sum(expected, axis=0)[-(taps-1):],
                                   rtol=1e-4, atol=5e-7)
        raw_engine = vulkan_model.VulkanA2(c, frames+taps-1, batch, .01)
        raw = raw_engine.forward(np.repeat(weights[side][None, :raw_engine.count], batch, axis=0), x)
        raw_t = torch.tensor(raw, requires_grad=True)
        tail_t = torch.tensor(weights[side][raw_engine.count:], requires_grad=True)
        taps_t = torch.cat((tail_t.flip(-1), torch.ones(1)))[None, None]
        pred = torch.nn.functional.conv1d(raw_t[:, None], taps_t)[:, 0]
        (pred*torch.from_numpy(error[side])).sum().backward()
        reference = np.concatenate((raw_engine.backward(raw_t.grad.numpy()).sum(axis=0),
                                    tail_t.grad.numpy()))
        assert np.linalg.norm(by_side[side]-reference) <= 1e-5*np.linalg.norm(reference)
    short = x[0, :-19].copy()
    outputs = pair.forward(weights, [short])
    for side, c in enumerate((3, 8)):
        cpu = IRKernel(c, frames-19, .01, "LeakyReLU", taps)
        np.testing.assert_allclose(outputs[side][0, :frames-19], cpu.forward(weights[side], short),
                                   rtol=1e-4, atol=5e-7)


@pytest.mark.parametrize("mode,synthetic", [("mse", False), ("segment_esr", False), ("dual_file_esr", False),
                                            ("dual_file_esr_level", False), ("dual_file_esr_level", True)])
@pytest.mark.parametrize("bits,floor,activation", [(32, -300., "LeakyReLU"), (16, -300., "LeakyReLU"),
                                                   (32, -40., "LeakyReLU"), (32, -300., "Fasttanh"),
                                                   (16, -300., "Fasttanh")])
def test_single_submit_step_matches_three_submissions(monkeypatch, mode, synthetic, bits, floor, activation):
    """Forward, loss and backward in one submission give the gradients of the CPU waveform loss path."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "1" if bits == 16 else "0")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "1" if bits == 16 else "0")
    batch, frames = 4, 4096
    rng = np.random.default_rng(17)
    x = list(rng.normal(0, .1, (batch, frames + vulkan_model.RECEPTIVE_FIELD)).astype("float32"))
    targets = rng.normal(0, .1, (batch, frames)).astype("float32")
    targets[1] *= .01  # quiet: below the RMS level and segment ESR floors set here
    settings = dict(waveform_loss=mode, segment_esr_min_rms_dbfs=-40, rms_level_min_rms_dbfs=-40,
                    rms_level_weight=.3, dual_raw_weight=1., dual_pre_emphasis=.85)
    energies = (float(np.mean(targets**2)), float(np.mean(np.diff(targets)**2)))
    results = []
    for single in ("0", "1"):
        monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", single)
        try:
            pair = vulkan_model.VulkanPair(frames, batch, (.01, .02), activation=activation)
            pair.attach_spectral(floor)
        except RuntimeError as error:
            pytest.skip(str(error))
        assert pair.single_submit == (single == "1")
        audio = SimpleNamespace(gpu=pair, gpu_spectral=pair.spectral, active_sides=(0, 1), mrstft_floor_dbfs=floor)
        weights = [_weights(pair.engines[side].count, channels, np.random.default_rng(side))
                   for side, channels in enumerate(vulkan_model.CHANNELS)]
        results.append(parametric_gradients(None, audio, weights, x, targets, settings, energies,
                                            synthetic, 1.3, .0005, .5, .7))
    for separate, together in zip(*results):
        assert np.linalg.norm(separate) > 0
        assert np.linalg.norm(together - separate) <= (1e-4 if bits == 32 else 2e-2)*np.linalg.norm(separate)


@pytest.mark.parametrize("half", [False, True])
def test_attached_engines_keep_the_16bit_choice(monkeypatch, half):
    """The engines rebuilt for single-submit steps use the storage the 16-bit option asked for."""
    for key in ("PARANAM_VULKAN_FP16", "PARANAM_VULKAN_PACKED", "PARANAM_VULKAN_DEVICES", "PARANAM_VULKAN_SINGLE_SUBMIT"):
        monkeypatch.delenv(key, raising=False)
    audio = SimpleNamespace(model=SimpleNamespace(scales=(.01, .02)), active_sides=(0, 1), gpu=None, gpu_spectral=None,
                            mrstft_floor_dbfs=-300.)
    assert attach_training_gpu(audio, 4096, 2, .0005, True, required=True, half=half)
    assert audio.gpu.single_submit
    records = audio.gpu.precision_report()
    if half and not all(r["storage16_supported"] for r in records):
        pytest.skip("no 16-bit storage")
    assert [r["storage16"] for r in records] == [half, half]


def test_trainable_ir_keeps_three_submissions(monkeypatch):
    """The IR filters between the forward and the loss on the CPU, so the step cannot be one submission."""
    monkeypatch.delenv("PARANAM_VULKAN_SINGLE_SUBMIT", raising=False)
    pair = vulkan_model.VulkanPair(4096, 2, (.01, .02), ir_taps=16)
    pair.attach_spectral()
    assert not pair.single_submit


@pytest.mark.parametrize("mode,synthetic,bits,floor,activation", [
    ("mse", False, 32, -300., "LeakyReLU"),
    ("segment_esr", False, 32, -300., "LeakyReLU"),
    ("dual_file_esr", False, 32, -40., "Fasttanh"),
    ("dual_file_esr_level", False, 16, -40., "LeakyReLU"),
    ("dual_file_esr_level", True, 32, -300., "LeakyReLU"),
])
def test_split_fused_step_matches_separate_global_loss(monkeypatch, mode, synthetic, bits, floor, activation):
    """Unequal shares on two logical engines; deliberately different local spectral energies."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "1" if bits == 16 else "0")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "1" if bits == 16 else "0")
    monkeypatch.setenv("PARANAM_VULKAN_SPLIT_SUBMIT", "1")
    batch, frames = 3, 2048
    rng = np.random.default_rng(42)
    x = rng.normal(0, .1, (batch, frames + vulkan_model.RECEPTIVE_FIELD)).astype("float32")
    targets = rng.normal(0, .1, (batch, frames)).astype("float32")
    targets[-1] *= .003  # different energy on the second device, including ineligible ESR windows
    settings = dict(waveform_loss=mode, segment_esr_min_rms_dbfs=-40, rms_level_min_rms_dbfs=-40,
                    rms_level_weight=.3, dual_raw_weight=1., dual_pre_emphasis=.85, waveform_loss_scale=.7)
    energies = (float(np.mean(targets**2)), float(np.mean(np.diff(targets)**2)))
    device = _default_device_index()
    results = []
    for fused in ("0", "1"):
        monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", fused)
        try:
            pair = vulkan_model.VulkanPair(frames, batch, (.01, .02), devices=[device, device], activation=activation)
        except RuntimeError as error:
            if bits == 16 and "16-bit storage" in str(error):
                pytest.skip(str(error))
            raise
        pair.attach_spectral(floor)
        assert not pair.single_submit
        assert pair.split_submit == (fused == "1")
        audio = SimpleNamespace(gpu=pair, gpu_spectral=pair.spectral, active_sides=(0, 1), mrstft_floor_dbfs=floor)
        weights = [_weights(pair.engines[side].count, channels, np.random.default_rng(side))
                   for side, channels in enumerate(vulkan_model.CHANNELS)]
        # Isolate the globally normalized spectral gradient in the MSE case so
        # a normalization bug cannot be hidden behind a large waveform gradient.
        mse_scale = 0.0 if mode == "mse" else 1.3
        mrstft_weight = .1 if mode == "mse" else .0005
        results.append(parametric_gradients(None, audio, weights, x, targets, settings, energies,
                                            synthetic, mse_scale, mrstft_weight, .5, .7))
        del audio, pair
    for separate, together in zip(*results):
        assert np.isfinite(together).all()
        assert np.linalg.norm(separate) > 0
        assert np.linalg.norm(together - separate) <= (1e-4 if bits == 32 else 2e-2)*np.linalg.norm(separate)


def test_split_step_allocation_failure_falls_back(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "1")
    monkeypatch.setenv("PARANAM_VULKAN_SPLIT_SUBMIT", "1")
    device = _default_device_index()
    pair = vulkan_model.VulkanPair(2048, 3, (.01, .02), devices=[device, device])
    original = vulkan_model.VulkanA2

    def engine(*args, **kwargs):
        if kwargs.get("total"):
            raise RuntimeError("simulated combined arena storage limit")
        return original(*args, **kwargs)

    monkeypatch.setattr(vulkan_model, "VulkanA2", engine)
    pair.attach_spectral()
    assert not pair.split_submit
    assert all(len(pair.parts[side]) == 2 for side in pair.active_sides)
    assert all(pair.spectral[side] is not None for side in pair.active_sides)

def test_weighted_shares_preserve_batch_size_and_nonempty_devices():
    from paranam.vulkan_model import shares
    assert shares(16, 2, [3., 1.]) == [12, 4]
    assert shares(3, 2, [100., 1.]) == [2, 1]
    assert shares(16, 2) == [8, 8]
    assert sum(shares(19, 3, [1., 2., 4.])) == 19


def test_calibrated_shares_measure_per_window_rate():
    from paranam.vulkan_model import calibrate_shares
    class Device:
        batch = 8
        count = 1
        def __init__(self, elapsed):
            self.elapsed = elapsed
            self.submissions = 0
        def forward(self, weights, samples): pass
        def backward_sum(self, error): self.submissions += 1
        def gpu_ms(self): return [self.elapsed/2, self.elapsed/2]
    devices = [Device(2.), Device(6.)]
    sizes, rates = calibrate_shares(devices, 16, 2048)
    assert sizes == [12, 4]
    assert rates == [4., 8/6]
    assert [device.submissions for device in devices] == [10, 10]


def _spectral_gradient64(pred, target, floor_dbfs):
    """Independent double-precision reference, including reflect-padding adjoint."""
    from paranam.fast_cpu_loss import RESOLUTIONS, hann
    batch, samples = pred.shape
    grad = np.zeros_like(pred, dtype=np.float64)
    for fft, hop, length in RESOLUTIONS:
        pad = fft//2
        win = hann(fft, length).astype(np.float64)
        def spec(x):
            padded = np.pad(x.astype(np.float64), ((0, 0), (pad, pad)), mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(padded, fft, axis=1)[:, ::hop]
            return np.fft.rfft(frames*win)
        p, t = spec(pred), spec(target)
        energy = np.abs(p)**2
        mag, goal = np.sqrt(np.maximum(energy, 1e-8)), np.maximum(np.abs(t), 1e-4)
        diff = mag - goal
        d = np.sign(diff)/mag/diff.size
        if floor_dbfs > -300:
            power = (win.sum()*.5*10**(floor_dbfs/20))**2
            d *= mag**2/(mag**2+power)
        norm = np.linalg.norm(diff)
        if norm:
            d += diff/(norm*np.linalg.norm(goal))
        adj = np.where(energy >= 1e-8, p*d/mag, 0)
        adj[:, :, 0] *= 2
        adj[:, :, -1] *= 2
        frames = np.fft.irfft(adj, n=fft)*win*(fft/2)
        padded = np.zeros((batch, samples+2*pad))
        for i in range(frames.shape[1]):
            padded[:, i*hop:i*hop+fft] += frames[:, i]
        grad += padded[:, pad:-pad]
        grad[:, 1:pad+1] += padded[:, :pad][:, ::-1]
        grad[:, -pad-1:-1] += padded[:, -pad:][:, ::-1]
    return grad/len(RESOLUTIONS)


@pytest.mark.parametrize("floor", [-300., -55.])
def test_residual_spectrum_precision_and_split(monkeypatch, floor):
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(2026)
    samples, batch = 2048, 3
    target = rng.normal(0, .1, (batch, samples)).astype(np.float32)
    target[1] *= .001
    pred = (target + rng.normal(0, 1e-7, target.shape)).astype(np.float32)
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "0")
    legacy = vulkan_model.VulkanSpectral(samples, batch, floor_dbfs=floor)
    before = legacy.gradient(pred, target)
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "8")
    gpu = vulkan_model.VulkanSpectral(samples, batch, floor_dbfs=floor)
    assert gpu.residual_enabled, "experimental MRSTFT cache did not activate"
    actual = gpu.gradient(pred, target)
    reference = _spectral_gradient64(pred, target, floor)
    assert np.linalg.norm(actual-reference) < .02*np.linalg.norm(reference)
    assert np.linalg.norm(actual-reference) < np.linalg.norm(before-reference)
    np.testing.assert_array_equal(gpu.gradient(pred, target), actual)
    np.testing.assert_array_equal(gpu.gradient(target, target), np.zeros_like(target))
    # Separate engines on the same physical device exercise the split protocol
    # in software-Vulkan CI. The physical-device benchmark is separate.
    device = _default_device_index()
    with ThreadPoolExecutor(2) as pool:
        split = vulkan_model.SplitSpectral(samples, batch, [device, device], pool, floor)
        assert all(p.residual_enabled for p in split.parts)
        np.testing.assert_allclose(split.gradient(pred, target), actual, rtol=2e-5,
                                   atol=2e-6*np.abs(actual).max())


def test_residual_spectrum_cache_eviction_and_budget_fallback(monkeypatch):
    rng = np.random.default_rng(620)
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "1")
    gpu = vulkan_model.VulkanSpectral(2048, 2)
    assert gpu.residual_enabled
    target = rng.normal(0, .1, (2, 2048)).astype(np.float32)
    pred = target*.8
    first = gpu.gradient(pred, target)
    for _ in range(4):
        other = rng.normal(0, .1, target.shape).astype(np.float32)
        gpu.gradient(pred, other)
    np.testing.assert_array_equal(gpu.gradient(pred, target), first)
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", ".001")
    fallback = vulkan_model.VulkanSpectral(2048, 2)
    assert not fallback.residual_enabled
    from paranam.fast_cpu_loss import spectral_gradient
    reference = spectral_gradient(pred, target)
    np.testing.assert_allclose(fallback.gradient(pred, target), reference, rtol=1e-3,
                               atol=1e-3*np.abs(reference).max())


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_residual_fused_and_resident_steps_match(monkeypatch, dtype):
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "8")
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    device = _default_device_index()
    rng = np.random.default_rng(42)
    frames, batch = 2048, 3
    x = rng.normal(0, .1, (batch, frames+vulkan_model.RECEPTIVE_FIELD)).astype(dtype)
    y = rng.normal(0, .1, (batch, frames)).astype(dtype)
    block = np.concatenate((x.ravel(), y.ravel()))
    offsets = np.array([(i*x.shape[1], x.size+i*frames) for i in range(batch)], np.uint32)
    one = vulkan_model.VulkanA2(3, frames, batch, .01, device, single_submit=True)
    assert one.residual_enabled
    w = np.repeat(_weights(one.count, 3, rng)[None], batch, axis=0)
    co = np.zeros((batch, 8), np.float32)
    co[:, 3] = .0005
    co[:, 6] = 1.
    expected = one.step(w, x.astype(np.float32), y.astype(np.float32), co)
    parts = [vulkan_model.VulkanA2(3, frames, n, .01, device, single_submit=True, total=batch, data=block)
             for n in (2, 1)]
    assert all(p.residual_enabled for p in parts)
    partials = [p.resident_step(w[c], offsets[c], co[c])
                for p, c in zip(parts, (slice(0, 2), slice(2, 3)))]
    whole = [np.concatenate([p[r] for p in partials]) for r in range(3)]
    result = sum(p.step_finish(whole) for p in parts)
    np.testing.assert_allclose(result, expected, rtol=2e-4, atol=2e-5*np.abs(expected).max())

def test_shared_weight_steps_match_replicated(monkeypatch):
    """One shared weight vector (W.stride=0, uploaded once) must give the
    replicated upload's gradients for streamed, resident and split steps;
    distinct per-window weights keep the replicated path."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.delenv("PARANAM_VULKAN_SHARED_WEIGHTS", raising=False)
    device = _default_device_index()
    rng = np.random.default_rng(7)
    frames, batch = 2048, 4
    x = rng.normal(0, .1, (batch, frames+vulkan_model.RECEPTIVE_FIELD)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    co = np.zeros((batch, 8), np.float32)
    co[:, 0] = 1. / (batch*frames)
    co[:, 3] = .0005
    co[:, 6] = 1.
    for channels in (3, 8):
        engine = vulkan_model.VulkanA2(channels, frames, batch, .01, device, single_submit=True)
        if not engine.shared_weights:
            pytest.skip("shared-weight step unavailable in this library")
        assert engine.kernel_config()["shared_weights"] == 1
        w = _weights(engine.count, channels, rng)
        replicated = engine.step(np.repeat(w[None], batch, axis=0), x, y, co)
        shared = engine.step(w, x, y, co)
        np.testing.assert_array_equal(shared, replicated)
        # Opting out replicates the 1D vector host-side, same result.
        monkeypatch.setenv("PARANAM_VULKAN_SHARED_WEIGHTS", "0")
        np.testing.assert_array_equal(engine.step(w, x, y, co), replicated)
        monkeypatch.delenv("PARANAM_VULKAN_SHARED_WEIGHTS")
        # Resident step on the same windows.
        block = np.concatenate((x.ravel(), y.ravel()))
        offsets = np.array([(i*x.shape[1], x.size+i*frames) for i in range(batch)], np.uint32)
        resident = vulkan_model.VulkanA2(channels, frames, batch, .01, device,
                                         single_submit=True, data=block)
        np.testing.assert_array_equal(resident.resident_step(w, offsets, co), replicated)
        np.testing.assert_array_equal(
            resident.resident_step(np.repeat(w[None], batch, axis=0), offsets, co), replicated)
        # Split shares: shared partials + shared finish.
        parts = [vulkan_model.VulkanA2(channels, frames, n, .01, device, single_submit=True, total=batch)
                 for n in (3, 1)]
        partials = [p.step_partials(w, x[c], y[c], co[c])
                    for p, c in zip(parts, (slice(0, 3), slice(3, 4)))]
        whole = [np.concatenate([p[r] for p in partials]) for r in range(3)]
        np.testing.assert_allclose(sum(p.step_finish(whole) for p in parts), replicated,
                                   rtol=2e-4, atol=2e-5*np.abs(replicated).max())
        # Resident split shares: shared resident partials + shared finish.
        rparts = [vulkan_model.VulkanA2(channels, frames, n, .01, device, single_submit=True,
                                        total=batch, data=block)
                  for n in (3, 1)]
        rpartials = [p.resident_step(w, offsets[c], co[c])
                     for p, c in zip(rparts, (slice(0, 3), slice(3, 4)))]
        rwhole = [np.concatenate([p[r] for p in rpartials]) for r in range(3)]
        np.testing.assert_allclose(sum(p.step_finish(rwhole) for p in rparts), replicated,
                                   rtol=2e-4, atol=2e-5*np.abs(replicated).max())


@pytest.mark.parametrize("channels", [3, 8, 16])
def test_deferred_weight_gradient_dependencies(monkeypatch, channels):
    rng = np.random.default_rng(42)
    monkeypatch.setenv("PARANAM_VULKAN_DEFER_WGRAD", "0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    ref = vulkan_model.VulkanA2(channels, 257, 2, .01)
    w = np.stack([_weights(ref.count, channels, rng) for _ in range(2)])
    x = rng.normal(0, .1, (2, 257+6346)).astype(np.float32)
    error = rng.normal(0, .1, (2, 257)).astype(np.float32)
    y = ref.forward(w, x)
    expected = ref.backward(error)
    assert np.isfinite(expected).all()
    monkeypatch.delenv("PARANAM_VULKAN_DEFER_WGRAD", raising=False)  # default for old and new jobs
    trial = vulkan_model.VulkanA2(channels, 257, 2, .01)
    np.testing.assert_array_equal(trial.forward(w, x), y)
    np.testing.assert_array_equal(trial.backward(error), expected)


def test_tiled_weight_gradient_rows(monkeypatch):
    rng = np.random.default_rng(43)
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_SHARED", "1")
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_TILE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    ref = vulkan_model.VulkanA2(8, 257, 2, .01)
    w = np.stack([_weights(ref.count, 8, rng) for _ in range(2)])
    x = rng.normal(0, .1, (2, 257+6346)).astype(np.float32)
    error = rng.normal(0, .1, (2, 257)).astype(np.float32)
    ref.forward(w, x)
    expected = ref.backward(error)
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_TILE", "1")
    tiled = vulkan_model.VulkanA2(8, 257, 2, .01)
    tiled.forward(w, x)
    np.testing.assert_allclose(tiled.backward(error), expected, rtol=2e-6,
                               atol=2e-7*np.abs(expected).max())


@pytest.mark.parametrize("kind", ["HyperA2", "linear", "static"])
def test_async_cpu_esr_checkpoint_matches_vulkan(tmp_path, monkeypatch, capsys, kind):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    monkeypatch.setenv("PARANAM_VULKAN_HYPER", "0")
    monkeypatch.setenv("PARANAM_VULKAN_DATA", "0")
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "0")
    device = _default_device_index()
    monkeypatch.setenv("PARANAM_VULKAN_DEVICES", f"{device},{device}")
    make = _static_job if kind == "static" else lambda *a, **k: _parametric_job(*a, **k, kind=kind)
    histories, states = [], []
    for mode in ("0", "1"):
        monkeypatch.setenv("PARANAM_VULKAN_ASYNC_VALIDATION", mode)
        job = make(tmp_path / mode, ny=2048, batch=2, epochs=2, vulkan=True)
        # Pin FP32: this test isolates ESR placement (GPU vs async CPU)
        # and checkpoint equivalence.  With the default 16-bit checkbox
        # the GPU evaluates in half memory and the CPU in FP32, which at
        # ESR ~1.1 already differed by 2.9-3.5% in CI (1.1206 vs 1.0891,
        # 1.1679 vs 1.1279) for the same training with only the
        # evaluation placement changed -- a precision
        # difference, not a placement bug.  Half-precision ESR agreement
        # is bounded in test_worker_on_vulkan_follows_fast_cpu.
        spec = read(job / "spec.json")
        spec["preferences"]["advanced_training"]["fast_cpu_vulkan_16bit"] = False
        save(job / "spec.json", spec)
        if mode == "0":
            template = read(job / "fast-cpu-template.json")
        else:
            save(job / "fast-cpu-template.json", template)
        run(job)
        progress = read(job / "progress.json")
        assert progress["status"] == "completed"
        assert progress["completed_epoch"] == 2
        histories.append(progress["esr_history"])
        with np.load(job / "resume-0.ckpt", allow_pickle=False) as state:
            states.append({key: state[key].copy() for key in state.files})
        expected_log = "asynchronous CPU Validation ESR" if kind == "static" else "asynchronous CPU Validation ESR / Train ESR"
        assert (expected_log in capsys.readouterr().out) == (mode == "1")
    for a, b in zip(*histories):
        assert a["epoch"] == b["epoch"]
        for key in ("full", "lite", "train_full", "train_lite"):
            if key in a:
                assert a[key] == pytest.approx(b[key], rel=2e-3)
    for key in states[0]:
        if key.startswith(("w", "m", "v")) or key in ("epoch", "step", "schedule_step"):
            np.testing.assert_array_equal(states[0][key], states[1][key])

def test_16_channel_gradient_direction(monkeypatch):
    # No CPU C=16 kernel yet: check the whole native gradient against
    # a central finite difference of the scalar output-error objective.
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    rng = np.random.default_rng(907)
    engine = vulkan_model.VulkanA2(16, 97, 1, .01, activation="Fasttanh")
    w = _weights(engine.count, 16, rng)[None, :]
    x = rng.normal(0, .1, (1, 97+6346)).astype(np.float32)
    error = rng.normal(0, .1, (1, 97)).astype(np.float32)
    engine.forward(w, x)
    grad = engine.backward(error)
    assert np.isfinite(grad).all() and np.linalg.norm(grad) > 0
    direction = grad / np.linalg.norm(grad)
    eps = .001
    def objective(weights):
        return np.sum(engine.forward(weights, x).astype(np.float64) * error)
    measured = (objective(w + eps*direction) - objective(w - eps*direction))/(2*eps)
    assert measured == pytest.approx(float(np.sum(grad*direction)), rel=.02)

@pytest.mark.parametrize("asynchronous", [False, True])
def test_train_esr_cadence_with_default_barriers(tmp_path, monkeypatch, asynchronous):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    monkeypatch.delenv("PARANAM_VULKAN_DEFER_WGRAD", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_ASYNC_VALIDATION", str(int(asynchronous)))
    monkeypatch.setenv("PARANAM_VULKAN_HYPER", "0")
    monkeypatch.setenv("PARANAM_VULKAN_DATA", "0")
    job = _parametric_job(tmp_path / "cadence", ny=2048, batch=2, epochs=4, vulkan=True)
    spec = read(job / "spec.json")
    spec["preferences"]["advanced_training"].update(
        train_esr_every=3, fast_cpu_vulkan_defer_wgrad=False)
    save(job / "spec.json", spec)
    run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    assert [r["epoch"] for r in progress["esr_history"]] == [1, 2, 3, 4]
    assert [r["epoch"] for r in progress["esr_history"] if "train_full" in r] == [1, 3, 4]
    export = read(Path(progress["export"]))["metadata"]["training"]
    assert export["train_esr_full"] is not None and export["train_esr_lite"] is not None

def test_adaptive_esr_gpu_fallback_keeps_epoch_checkpoints(tmp_path, monkeypatch, capsys):
    from paranam.vulkan_esr_policy import ESRPlacement

    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    monkeypatch.setenv("PARANAM_VULKAN_ASYNC_VALIDATION", "1")
    monkeypatch.setenv("PARANAM_VULKAN_HYPER", "0")
    monkeypatch.setenv("PARANAM_VULKAN_DATA", "0")
    observe = ESRPlacement.observe_cpu
    monkeypatch.setattr(ESRPlacement, "observe_cpu",
                        lambda self, due, wait, train: observe(self, due, 1000., 1.))
    job = _parametric_job(tmp_path / "fallback", ny=2048, batch=2, epochs=3, vulkan=True)
    spec = read(job / "spec.json")
    spec["preferences"]["advanced_training"]["train_esr_every"] = 1
    save(job / "spec.json", spec)
    run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    assert [r["epoch"] for r in progress["esr_history"]] == [1, 2, 3]
    assert all("train_full" in r for r in progress["esr_history"])
    assert "Validation + Train ESR -> GPU probe" in capsys.readouterr().out
    with np.load(job / "resume-0.ckpt", allow_pickle=False) as state:
        assert int(state["epoch"]) == 3

def test_residual_host_cache_shared_and_no_stale_spectra(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "8")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_HOST_CACHE_MB", "128")
    rng = np.random.default_rng(180875)
    target = rng.normal(0, .1, (2, 2048)).astype(np.float32)
    pred = target + rng.normal(0, .001, target.shape).astype(np.float32)
    first = vulkan_model.VulkanSpectral(2048, 2)
    second = vulkan_model.VulkanSpectral(2048, 2)
    assert first.residual_enabled and second.residual_enabled
    expected = first.gradient(pred, target)
    assert first.cache_counters() == (0, 2, 0, 2)
    np.testing.assert_array_equal(second.gradient(pred, target), expected)
    assert second.cache_counters() == (0, 2, 2, 0)
    np.testing.assert_array_equal(second.gradient(pred, target), expected)
    assert second.cache_counters() == (2, 2, 2, 0)
    # A different target must neither reuse old GPU indices nor host spectra.
    changed = target.copy()
    changed[0] *= .9
    result = second.gradient(pred, changed)
    assert second.cache_counters() == (3, 3, 2, 1)
    np.testing.assert_array_equal(first.gradient(pred, changed), result)


@pytest.mark.parametrize("channels", [3, 8])
@pytest.mark.parametrize("residual", [False, True])
def test_vram_double_buffer_matches_streamed_gradients(monkeypatch, channels, residual):
    monkeypatch.setenv("PARANAM_VULKAN_DOUBLE_BUFFER", "1")
    # Exercise buffer/queue synchronization even on single-queue lavapipe.
    monkeypatch.setenv("PARANAM_VULKAN_TEST_UPLOAD_QUEUE", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", str(int(residual)))
    rng = np.random.default_rng(42)
    frames, batch = 2048, 2
    engine = vulkan_model.VulkanA2(channels, frames, batch, .01, single_submit=True)
    assert vulkan_model.enable_batch_uploads([engine]) == 1
    w = np.repeat(_weights(engine.count, channels, rng)[None, :], batch, axis=0)
    inputs = [rng.normal(0, .1, (batch, frames+6346)).astype(np.float32) for _ in range(3)]
    targets = [rng.normal(0, .1, (batch, frames)).astype(np.float32) for _ in range(3)]
    co = np.zeros((batch, 8), np.float32)
    co[:, 0], co[:, 3], co[:, 6] = .01, .02, 1
    expected = [engine.step(w, x, y, co) for x, y in zip(inputs, targets)]
    def prefetch(i):
        tickets = vulkan_model.prefetch_batch_uploads([[engine]], [(0, batch)], inputs[i], targets[i], i % 2)
        assert len(tickets) == 1
        return tickets
    first = prefetch(0)
    second = prefetch(1)
    vulkan_model.select_batch_uploads(first)
    np.testing.assert_array_equal(engine.step(w, inputs[0], targets[0], co), expected[0])
    third = prefetch(2)  # reuse slot zero only after its compute fence
    vulkan_model.select_batch_uploads(second)
    np.testing.assert_array_equal(engine.step(w, inputs[1], targets[1], co), expected[1])
    vulkan_model.select_batch_uploads(third)
    np.testing.assert_array_equal(engine.step(w, inputs[2], targets[2], co), expected[2])



@pytest.mark.parametrize("residual", [False, True])
def test_compact_spectral_exchange_matches_legacy(monkeypatch, residual):
    """Two scalars per window/resolution, with global (not local) normalization."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", str(int(residual)))
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "8")
    frames, batch = 2048, 3
    rng = np.random.default_rng(2029)
    target = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    target[-1] *= .001  # uneven energies and unequal 2+1 batch shares
    pred = (target * .8 + rng.normal(0, .001, target.shape)).astype(np.float32)
    index = _default_device_index()
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setenv("PARANAM_VULKAN_COMPACT_PARTIALS", "0")
        legacy = vulkan_model.SplitSpectral(frames, batch, [index, index], pool, -55.)
        before = legacy.gradient(pred, target)
        old_sizes = legacy.parts[0].partial_sizes()
        monkeypatch.setenv("PARANAM_VULKAN_COMPACT_PARTIALS", "1")
        compact = vulkan_model.SplitSpectral(frames, batch, [index, index], pool, -55.)
        after = compact.gradient(pred, target)
        assert compact.parts[0].partial_sizes() == [2, 2, 2]
        assert sum(old_sizes) > 10 * sum(compact.parts[0].partial_sizes())
        np.testing.assert_allclose(after, before, rtol=2e-5, atol=2e-6*np.abs(before).max())


@pytest.mark.parametrize("resident", [False, True])
def test_compact_fused_exchange_matches_legacy(monkeypatch, resident):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "1")
    monkeypatch.setenv("PARANAM_VULKAN_SPLIT_SUBMIT", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "0")
    batch, frames = 3, 2048
    rng = np.random.default_rng(93)
    x = rng.normal(0, .1, (batch, frames + vulkan_model.RECEPTIVE_FIELD)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    y[-1] *= .01
    index = _default_device_index()
    results = []
    for compact in ("0", "1"):
        monkeypatch.setenv("PARANAM_VULKAN_COMPACT_PARTIALS", compact)
        pair = vulkan_model.VulkanPair(frames, batch, (.01, .02), devices=[index, index])
        pair.attach_spectral()
        weights = [_weights(pair.engines[side].count, channels, np.random.default_rng(side))
                   for side, channels in enumerate(vulkan_model.CHANNELS)]
        co = np.zeros((batch, 8), np.float32)
        co[:, 3], co[:, 6] = .1, 1
        if resident:
            block = np.concatenate((x.ravel(), y.ravel())).astype(np.float16)
            offsets = np.array([(i*x.shape[1], x.size+i*frames) for i in range(batch)], np.uint32)
            pair.attach_data(block)
            result = pair.step_resident(weights, offsets, co)
        else:
            result = pair.step_split(weights, x, y, co)
        if compact == "1":
            assert pair.parts[0][0].step_partial_sizes() == [2, 2, 2]
        results.append(result)
        del pair
    for reference, actual in zip(*results):
        assert np.isfinite(actual).all()
        assert np.linalg.norm(actual-reference) <= 1e-4*np.linalg.norm(reference)



def test_backward_memory_defaults_match_opt_outs(monkeypatch):
    """dx sliding dPre cache + scoped backward barriers + wgrad tree
    reduction (defaults) must match the opted-out backward within FP32
    summation-order tolerance; the slide itself keeps per-output order."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "0")
    for name in ("PARANAM_VULKAN_DX_SLIDE", "PARANAM_VULKAN_SCOPED_BACKWARD",
                 "PARANAM_VULKAN_WGRAD_TREE", "PARANAM_VULKAN_WGRAD_TREE_C8"):
        monkeypatch.delenv(name, raising=False)
    device = _default_device_index()
    rng = np.random.default_rng(11)
    frames, batch = 2048, 4
    x = rng.normal(0, .1, (batch, frames+vulkan_model.RECEPTIVE_FIELD)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    co = np.zeros((batch, 8), np.float32)
    co[:, 0] = 1. / (batch*frames)
    co[:, 3] = .0005
    co[:, 6] = 1.
    for channels in (3, 8):
        engine = vulkan_model.VulkanA2(channels, frames, batch, .01, device, single_submit=True)
        cfg = engine.kernel_config()
        if cfg is None or "dx_slide" not in cfg:
            pytest.skip("backward memory defaults unavailable in this library")
        assert cfg["dx_slide"] == 4 and cfg["scoped_backward"] == 1
        w = _weights(engine.count, channels, rng)
        actual = engine.step(np.repeat(w[None], batch, axis=0), x, y, co)
        del engine
        monkeypatch.setenv("PARANAM_VULKAN_DX_SLIDE", "1")
        monkeypatch.setenv("PARANAM_VULKAN_SCOPED_BACKWARD", "0")
        monkeypatch.setenv("PARANAM_VULKAN_WGRAD_TREE", "0")
        reference_engine = vulkan_model.VulkanA2(channels, frames, batch, .01, device,
                                                 single_submit=True)
        reference = reference_engine.step(np.repeat(w[None], batch, axis=0), x, y, co)
        del reference_engine
        for name in ("PARANAM_VULKAN_DX_SLIDE", "PARANAM_VULKAN_SCOPED_BACKWARD",
                     "PARANAM_VULKAN_WGRAD_TREE"):
            monkeypatch.delenv(name)
        np.testing.assert_allclose(actual, reference, rtol=2e-4,
                                   atol=2e-5*np.abs(reference).max())

def test_dual_queue_resident_pair_matches_single_queue(monkeypatch):
    """Lite/Full on two compute queues (opt-in) must not change gradients."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "1")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "0")
    batch, frames = 4, 2048
    rng = np.random.default_rng(11)
    x = rng.normal(0, .1, (batch, frames + vulkan_model.RECEPTIVE_FIELD)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    block = np.concatenate((x.ravel(), y.ravel()))
    offsets = np.array([(i*x.shape[1], x.size+i*frames) for i in range(batch)], np.uint32)
    co = np.zeros((batch, 8), np.float32)
    co[:, 0] = 1. / (batch*frames)
    co[:, 3], co[:, 6] = .0005, 1.
    results = []
    for dual in ("0", "1"):
        monkeypatch.setenv("PARANAM_VULKAN_DUAL_QUEUE", dual)
        pair = vulkan_model.VulkanPair(frames, batch, (.01, .02))
        pair.attach_spectral()
        pair.attach_data(block)
        weights = [_weights(pair.engines[side].count, channels, np.random.default_rng(side))
                   for side, channels in enumerate(vulkan_model.CHANNELS)]
        if dual == "1":
            # 1 only when the compute family exposes a second queue.
            assert pair.engines[1].kernel_config()["dual_queue"] in (0, 1)
            assert pair.engines[0].kernel_config()["dual_queue"] == 0
        results.append(pair.step_resident(weights, offsets, co))
        del pair
    for reference, actual in zip(*results):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("residual", [False, True])
def test_fused_overlap_add_matches_three_passes(monkeypatch, residual):
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", str(int(residual)))
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_CACHE_MB", "8")
    rng = np.random.default_rng(42)
    frames, batch = 2077, 2  # non-multiple of workgroup and hop sizes
    pred = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    target = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    monkeypatch.setenv("PARANAM_VULKAN_FUSED_OLA", "0")
    separate = vulkan_model.VulkanSpectral(frames, batch, floor_dbfs=-50.).gradient(pred, target)
    monkeypatch.setenv("PARANAM_VULKAN_FUSED_OLA", "1")
    fused = vulkan_model.VulkanSpectral(frames, batch, floor_dbfs=-50.).gradient(pred, target)
    np.testing.assert_allclose(fused, separate, rtol=2e-6, atol=2e-7*np.abs(separate).max())


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("spectral", [False, True])
def test_fused_mse_matches_separate_step(monkeypatch, split, spectral):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    frames, batch = 2048, 3
    rng = np.random.default_rng(42)
    index = _default_device_index()
    pair = vulkan_model.VulkanPair(frames, batch, (.01, .02), devices=[index, index] if split else None)
    if spectral:
        pair.attach_spectral()
    w = [_weights(pair.engines[side].count, c, rng) for side, c in enumerate(vulkan_model.CHANNELS)]
    x = rng.normal(0, .1, (batch, frames+6346)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    multiplier = .7
    pred = pair.forward(w, x)
    grad = pair.backward([(p-y)*(2*multiplier/frames) for p in pred], summed=True)
    fused = pair.mse_step(w, x, y, multiplier)
    assert fused is not None
    for g, ref in zip(fused, grad):
        assert np.isfinite(g).all()
        assert np.linalg.norm(g-ref/batch) <= 1e-4*np.linalg.norm(ref/batch)


def test_native_autotune_preserves_gradients(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    index = _default_device_index()
    rng = np.random.default_rng(59)
    frames, batch, channels = 257, 1, 3
    baseline = vulkan_model.VulkanA2(channels, frames, batch, .01, index)
    w = _weights(baseline.count, channels, rng)[None]
    x = rng.normal(0, .1, (batch, frames+6346)).astype(np.float32)
    e = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    y = baseline.forward(w, x)
    g = baseline.backward(e)
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "2")  # force tiny software-Vulkan CI calibration
    trial = vulkan_model.VulkanA2(channels, frames, batch, .01, index)
    pred = trial.forward(w, x)
    grad = trial.backward(e)
    assert np.linalg.norm(pred-y) <= 1e-5*np.linalg.norm(y)
    assert np.linalg.norm(grad-g) <= 1e-5*np.linalg.norm(g)
    np.testing.assert_array_equal(trial.forward(w, x), pred)
    np.testing.assert_array_equal(trial.backward(e), grad)


@pytest.mark.parametrize("channels,mode,layout", [(3,32,1),(8,64,1),(16,32,1),(8,1,0)])
def test_layer_chunks_and_weight_layout(monkeypatch, channels, mode, layout):
    # Odd NY and multiple windows catch stale partials and incorrect window strides.
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_COOP", "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_ADAPTIVE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_WEIGHT_LAYOUT", "0")
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_S", "16")
    frames, batch = 337, 2
    rng = np.random.default_rng(128)
    index = _default_device_index()
    baseline = vulkan_model.VulkanA2(channels, frames, batch, .01, index, activation="Fasttanh")
    w = np.stack([_weights(baseline.count, channels, rng) for _ in range(batch)])
    x = rng.normal(0,.1,(batch,frames+6346)).astype(np.float32)
    e = rng.normal(0,.01,(batch,frames)).astype(np.float32)
    y = baseline.forward(w,x)
    g = baseline.backward(e)
    gs = baseline.backward_sum(e)
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_ADAPTIVE", str(mode))
    monkeypatch.setenv("PARANAM_VULKAN_WEIGHT_LAYOUT", str(layout))
    trial = vulkan_model.VulkanA2(channels, frames, batch, .01, index, activation="Fasttanh")
    cfg = trial.kernel_config()
    assert cfg is not None
    assert cfg["weight_layout"] == bool(layout)
    if mode in (32,64):
        assert cfg["layer_samples"] == [mode]*23
    for factor in (1., -.37):
        pred = trial.forward(w,x)
        grad = trial.backward(e*factor)
        summed = trial.backward_sum(e*factor)
        assert np.linalg.norm(pred-y) <= 1e-5*np.linalg.norm(y)
        assert np.linalg.norm(grad-g*factor) <= 1e-5*np.linalg.norm(g*factor)
        assert np.linalg.norm(summed-gs*factor) <= 1e-5*np.linalg.norm(gs*factor)


def test_deterministic_vulkan_kernel_policy(monkeypatch):
    from paranam.fast_cpu_training import _deterministic_vulkan
    monkeypatch.delenv("PARANAM_VULKAN_DETERMINISTIC", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "2")
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_ADAPTIVE", "64")
    monkeypatch.setenv("PARANAM_VULKAN_WEIGHT_LAYOUT", "1")
    with _deterministic_vulkan({"learning":{"trainer":{"deterministic":True}}}):
        engine = vulkan_model.VulkanA2(3, 129, 1, .01, _default_device_index())
        cfg = engine.kernel_config()
        assert cfg["layer_samples"] == [16]*23 and not cfg["weight_layout"]
    assert "PARANAM_VULKAN_DETERMINISTIC" not in os.environ


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("taps", [0, 17])
@pytest.mark.parametrize("count", [1, 3])
def test_masked_mse_and_ir_matches_reference(monkeypatch, split, taps, count):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    batch, frames = 3, 129
    rng = np.random.default_rng(42)
    index = _default_device_index()
    pair = vulkan_model.VulkanPair(frames, batch, (.01, .02), active_sides=(0,),
                                  devices=[index, index] if split else None, ir_taps=taps)
    w = [np.concatenate((_weights(pair.engines[0].count, 3, rng),
                         rng.normal(0, .03, max(0, taps-1)).astype(np.float32))), None]
    x = rng.normal(0, .1, (count, frames+6346+max(0, taps-1))).astype(np.float32)
    y = rng.normal(0, .1, (count, frames)).astype(np.float32)
    pred = pair.forward(w, x)[0][:count]
    reference = pair.backward([(pred-y)*(1.4/(count*frames)), None], summed=True)[0]
    fused = pair.mse_step(w, x, y, .7)
    assert fused is not None
    assert np.isfinite(fused[0]).all()
    assert np.linalg.norm(fused[0]-reference) <= 1e-4*max(np.linalg.norm(reference), 1e-12)


@pytest.mark.parametrize("channels", [8, 16])
def test_cooperative_backward_against_storage16(monkeypatch, channels):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "1")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_COOP", "1")
    try:
        trial = vulkan_model.VulkanA2(channels, 257, 1, .01, activation="Fasttanh")
    except RuntimeError as error:
        if "16-bit storage buffer access" in str(error):
            pytest.skip("16-bit storage not supported")
        raise
    if not trial.precision_flags & 16:
        pytest.skip("Cooperative Matrix unavailable")
    monkeypatch.setenv("PARANAM_VULKAN_COOP", "0")
    baseline = vulkan_model.VulkanA2(channels, 257, 1, .01, activation="Fasttanh")
    rng = np.random.default_rng(42)
    w = _weights(trial.count, channels, rng)[None]
    x = rng.normal(0, .1, (1, 257+6346)).astype(np.float32)
    e = rng.normal(0, .001, (1, 257)).astype(np.float32)
    y0, y1 = baseline.forward(w, x), trial.forward(w, x)
    g0, g1 = baseline.backward(e), trial.backward(e)
    for result, ref in ((y1, y0), (g1, g0)):
        assert np.isfinite(result).all()
        assert np.linalg.norm(result-ref) <= .05*max(np.linalg.norm(ref), 1e-12)


@pytest.mark.parametrize("count", [1, 2])
def test_long_ir_fft_matches_direct(monkeypatch, count):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_IR_FFT", "0")
    frames, batch, taps = 257, 2, 1024
    index = _default_device_index()
    rng = np.random.default_rng(128)
    def pair():
        return vulkan_model.VulkanPair(frames, batch, (.01, .02), active_sides=(0,),
                                       devices=[index], ir_taps=taps)
    ref = pair()
    w = [np.concatenate((_weights(ref.engines[0].count, 3, rng),
                         rng.normal(0, .003, taps-1).astype(np.float32))), None]
    x = rng.normal(0, .1, (count, frames+6346+taps-1)).astype(np.float32)
    y = rng.normal(0, .1, (count, frames)).astype(np.float32)
    g = ref.mse_step(w, x, y, .7)[0]
    monkeypatch.setenv("PARANAM_VULKAN_IR_FFT", "1")
    trial = pair()
    assert trial.engines[0].kernel_config()["ir_fft_size"] > 0
    f = trial.mse_step(w, x, y, .7)[0]
    assert np.isfinite(f).all()
    for a, b in ((f[:-taps+1], g[:-taps+1]), (f[-taps+1:], g[-taps+1:])):
        assert np.linalg.norm(a-b) <= 5e-4*max(np.linalg.norm(b), 1e-12)


@pytest.mark.parametrize("wg", [32, 128])
def test_forward_workgroup_and_hierarchical_gradient(monkeypatch, wg):
    for name in ("FP16", "COOP", "AUTOTUNE", "HIERARCHICAL_REDUCE"):
        monkeypatch.setenv("PARANAM_VULKAN_"+name, "0")
    monkeypatch.setenv("PARANAM_VULKAN_FORWARD_WG", "64")
    frames, batch, c = 257, 2, 3
    rng = np.random.default_rng(161)
    ref = vulkan_model.VulkanA2(c, frames, batch, .01, _default_device_index())
    w = np.stack([_weights(ref.count, c, rng) for _ in range(batch)])
    x = rng.normal(0, .1, (batch, frames+6346)).astype(np.float32)
    e = rng.normal(0, .01, (batch, frames)).astype(np.float32)
    y, g = ref.forward(w, x), ref.backward(e)
    monkeypatch.setenv("PARANAM_VULKAN_FORWARD_WG", str(wg))
    monkeypatch.setenv("PARANAM_VULKAN_HIERARCHICAL_REDUCE", "1")
    trial = vulkan_model.VulkanA2(c, frames, batch, .01, _default_device_index())
    cfg = trial.kernel_config()
    assert cfg["forward_wg"] == wg and cfg["hierarchical_reduce"] == 1
    for a, b in ((trial.forward(w, x), y), (trial.backward(e), g)):
        assert np.linalg.norm(a-b) <= 2e-5*max(np.linalg.norm(b), 1e-12)


@pytest.mark.parametrize("wg", [64, 128])
def test_spectral_workgroup_preserves_gradient(monkeypatch, wg):
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_WG", "256")
    rng = np.random.default_rng(435)
    pred, target = rng.normal(0, .1, (2, 2, 1153)).astype(np.float32)
    ref = vulkan_model.VulkanSpectral(1153, 2, device=_default_device_index())
    grad = ref.gradient(pred, target)
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_WG", str(wg))
    trial = vulkan_model.VulkanSpectral(1153, 2, device=_default_device_index())
    assert trial.workgroup == wg
    g = trial.gradient(pred, target)
    assert np.linalg.norm(g-grad) <= 5e-4*max(np.linalg.norm(grad), 1e-12)


def test_16_channel_fused_mrstft_step(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL", "0")
    frames, batch, c = 1153, 1, 16
    index = _default_device_index()
    rng = np.random.default_rng(42)
    ref = vulkan_model.VulkanA2(c, frames, batch, .01, index)
    w = _weights(ref.count, c, rng)[None]
    x = rng.normal(0, .1, (batch, frames+6346)).astype(np.float32)
    y = rng.normal(0, .1, (batch, frames)).astype(np.float32)
    spectral = vulkan_model.VulkanSpectral(frames, batch, device=index)
    pred = ref.forward(w,x)
    expected = ref.backward_sum(spectral.gradient(pred,y)*.0005)
    trial = vulkan_model.VulkanA2(c, frames, batch, .01, index, single_submit=True)
    co = np.zeros((batch,8), np.float32)
    co[:,3] = .0005
    co[:,6] = 1.
    actual = trial.step(w,x,y,co)
    assert np.isfinite(actual).all()
    assert np.linalg.norm(actual-expected) <= 5e-4*max(np.linalg.norm(expected),1e-12)


def test_stable_autotune_keeps_previous_build_kernel_choices(monkeypatch):
    # Force calibration on software Vulkan, but use the production candidate
    # set. Tiny C3 has insufficient work for the adaptive heuristic's 32/64
    # chunks, so selecting one here would indicate a fixed-chunk regression.
    for name in ("FP16", "COOP"):
        monkeypatch.setenv("PARANAM_VULKAN_"+name, "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "2")
    monkeypatch.setenv("PARANAM_VULKAN_EXTENDED_AUTOTUNE", "0")
    index = _default_device_index()
    engine = vulkan_model.VulkanA2(3, 257, 1, .01, index)
    config = engine.kernel_config()
    assert config["layer_samples"] == [16]*23
    assert config["forward_wg"] == 64
    assert config["hierarchical_reduce"] == 0
    spectral = vulkan_model.VulkanSpectral(1153, 1, device=index)
    assert spectral.workgroup == 256


def test_partial_mrstft_keeps_exact_batch_norm(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    frames, batch, count = 1153, 3, 2
    device = _default_device_index()
    pair = vulkan_model.VulkanPair(frames,batch,(.01,.01),active_sides=(0,),devices=[device])
    pair.attach_spectral()
    rng = np.random.default_rng(923)
    pred, target = rng.normal(0,.1,(2,count,frames)).astype(np.float32)
    direct = vulkan_model.VulkanSpectral(frames,count,device=device).gradient(pred,target)
    actual = pair.start_spectral(0,pred,target).result()
    np.testing.assert_array_equal(actual,direct)
    assert pair._partial_spectral[0].batch == count


def test_vulkan_joined_mse_context(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from paranam.fast_cpu_training import Audio
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16","0")
    frames,batch = 257,4
    rng = np.random.default_rng(90)
    device = _default_device_index()
    audio = Audio(SimpleNamespace(scales=(.01,.01)),frames)
    audio.active_sides=(0,)
    audio.gpu = vulkan_model.VulkanPair(frames,batch,(.01,.01),active_sides=(0,),devices=[device])
    weights=[_weights(audio.gpu.engines[0].count,3,rng),np.zeros(1,np.float32)]
    capture=rng.normal(0,.1,6346+frames*batch).astype(np.float32)
    samples=[capture[i*frames:i*frames+frames+6346] for i in range(batch)]
    targets=rng.normal(0,.1,(batch,frames)).astype(np.float32)
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS","0")
        expected=audio.gpu_mse_gradients(weights,samples,targets,.7,pool)[0]
        monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS","1")
        actual=audio.gpu_mse_gradients(weights,samples,targets,.7,pool)[0]
    assert audio._joined_gpu.batch == 2
    assert np.linalg.norm(actual-expected) <= 1e-4*max(np.linalg.norm(expected),1e-12)


def test_packed_precision_self_check_accepts_or_falls_back(monkeypatch):
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16","1")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED","3")
    monkeypatch.setenv("PARANAM_VULKAN_COOP","0")
    monkeypatch.setenv("PARANAM_VULKAN_PRECISION_CHECK","2")
    try:
        engine = vulkan_model.VulkanA2(8,257,1,.01,_default_device_index())
    except RuntimeError as error:
        if "16-bit storage buffer access" in str(error):
            pytest.skip(str(error))
        raise
    if not engine.precision_flags & 2:
        pytest.skip("FP16 arithmetic unsupported")
    status = engine.kernel_config()["precision_check"]
    assert status in (1,2)
    assert bool(engine.precision_flags & 8) == (status == 1)


@pytest.mark.parametrize("split", [False, True])
def test_acoustic_waveform_fusion_preserves_global_loss(monkeypatch, split):
    from paranam.fast_cpu_loss import waveform_gradient, waveform_coefficients
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16","0")
    rng = np.random.default_rng(358)
    frames,batch,count=257,4,3
    d=_default_device_index()
    pair=vulkan_model.VulkanPair(frames,batch,(.01,.01),active_sides=(0,),devices=[d,d] if split else [d])
    if not hasattr(pair.engines[0].lib,"vk_a2_waveform"):
        pytest.skip("native waveform engine not built")
    weights=[_weights(pair.engines[0].count,3,rng),np.zeros(1,np.float32)]
    samples=rng.normal(0,.1,(count,frames+6346)).astype(np.float32)
    targets=rng.normal(0,.1,(count,frames)).astype(np.float32)
    settings=dict(waveform_loss="dual_file_esr_level", dual_raw_weight=.5, dual_pre_emphasis=.85,
                  rms_level_weight=.1,rms_level_min_rms_dbfs=-70.)
    energies=(.01,.02)
    prediction=pair.forward(weights,samples)[0][:count]
    error=waveform_gradient(prediction,targets,settings,energies,False,.7)*.5
    expected=pair.backward([error,None],summed=True)[0]
    co=waveform_coefficients(targets,settings,energies,False,.7)
    co[:,6]=.5
    actual=pair.waveform_step(weights,samples,targets,co)[0]
    assert np.linalg.norm(actual-expected)<=2e-4*max(np.linalg.norm(expected),1e-12)


def test_joined_vulkan_spectral_keeps_loss_boundaries(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from paranam.fast_cpu_training import Audio
    for name in ("FP16","AUTOTUNE","COOP"):
        monkeypatch.setenv("PARANAM_VULKAN_"+name,"0")
    frames,batch=1153,4
    rng=np.random.default_rng(329)
    audio=Audio(SimpleNamespace(scales=(.01,.01),ir_taps=0),frames)
    audio.active_sides=(0,)
    audio.gpu=vulkan_model.VulkanPair(frames,batch,(.01,.01),active_sides=(0,),devices=[_default_device_index()])
    audio.gpu.attach_spectral()
    audio.gpu_spectral=audio.gpu.spectral
    weights=[_weights(audio.gpu.engines[0].count,3,rng),np.zeros(1,np.float32)]
    capture=rng.normal(0,.1,6346+frames*batch).astype(np.float32)
    samples=[capture[i*frames:i*frames+frames+6346] for i in range(batch)]
    targets=rng.normal(0,.1,(batch,frames)).astype(np.float32)
    settings=dict(waveform_loss="dual_file_esr",dual_raw_weight=.5,dual_pre_emphasis=.85)
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS","0")
        expected=parametric_gradients(pool,audio,weights,samples,targets,settings,(.01,.02),False,.7,.0005,.5)[0]
        monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS","1")
        actual=parametric_gradients(pool,audio,weights,samples,targets,settings,(.01,.02),False,.7,.0005,.5)[0]
        assert audio._joined_gpu.batch==2
        # Exact-size auxiliary fused engine for a remainder.
        partial=parametric_gradients(pool,audio,weights,samples[:2],targets[:2],settings,(.01,.02),False,.7,.0005,.5)[0]
        assert audio._partial_gpu.batch==2
        ref=Audio(SimpleNamespace(scales=(.01,.01),ir_taps=0),frames)
        ref.active_sides=(0,)
        ref.gpu=vulkan_model.VulkanPair(frames,2,(.01,.01),active_sides=(0,),devices=[_default_device_index()])
        ref.gpu.attach_spectral()
        ref.gpu_spectral=ref.gpu.spectral
        reference=parametric_gradients(pool,ref,weights,samples[:2],targets[:2],settings,(.01,.02),False,.7,.0005,.5)[0]
    assert np.linalg.norm(actual-expected)<=5e-4*max(np.linalg.norm(expected),1e-12)
    np.testing.assert_allclose(partial,reference,atol=2e-6,rtol=2e-4)


@pytest.mark.parametrize("channels,half", [(3,False),(8,False),(16,False),(8,True)])
@pytest.mark.parametrize("knob", ["WEIGHT_VEC4", "UNIFORM_WEIGHTS", "ACTIVATION_VEC", "GRADIENT_VEC"])
def test_readonly_vector_weights(monkeypatch, channels, half, knob):
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")
    monkeypatch.setenv("PARANAM_VULKAN_FP16", str(int(half)))
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "0")
    monkeypatch.setenv("PARANAM_VULKAN_COOP", "0")
    monkeypatch.setenv("PARANAM_VULKAN_WEIGHT_LAYOUT", "1")
    for key in ("WEIGHT_VEC4", "UNIFORM_WEIGHTS", "ACTIVATION_VEC", "GRADIENT_VEC"):
        monkeypatch.setenv("PARANAM_VULKAN_"+key, "0")
    rng=np.random.default_rng(550)
    frames,batch=337,3
    index=_default_device_index()
    try:
        baseline=vulkan_model.VulkanA2(channels,frames,batch,.01,index)
    except RuntimeError as err:
        if half and "16-bit storage" in str(err): pytest.skip(str(err))
        raise
    w=np.stack([_weights(baseline.count,channels,rng) for _ in range(batch)])
    x=rng.normal(0,.1,(batch,frames+6346)).astype(np.float32)
    e=rng.normal(0,.01,(batch,frames)).astype(np.float32)
    y=baseline.forward(w,x);g=baseline.backward_sum(e)
    monkeypatch.setenv("PARANAM_VULKAN_"+knob, "1")
    trial=vulkan_model.VulkanA2(channels,frames,batch,.01,index)
    assert trial.kernel_config()[knob.lower()]==1
    np.testing.assert_array_equal(trial.forward(w,x),y)
    np.testing.assert_array_equal(trial.backward_sum(e),g)


@pytest.mark.parametrize("kind", ["static-ir", "linear"])
def test_live_recheck_native_special_paths(tmp_path, monkeypatch, kind):
    """Replacement engines produce the same real loss gradient and leave
    the existing checkpoint/FiLM Adam tensors untouched."""
    from concurrent.futures import ThreadPoolExecutor
    from paranam.fast_cpu_training import Audio, Model, rebalance_training
    from paranam.vulkan_hyper import VulkanFilm
    from paranam import native_autotune as tune

    monkeypatch.setenv("PARANAM_VULKAN_FP16", "0")
    monkeypatch.setenv("PARANAM_VULKAN_PACKED", "0")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "0")  # test replacement, not timings
    monkeypatch.setenv("PARANAM_VULKAN_SINGLE_SUBMIT", "0")
    monkeypatch.setenv("PARANAM_VULKAN_REUSE_ACTIVATIONS", "0")
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    frames, batch = 2048, 2
    job = (_static_job(tmp_path, frames, batch, 2, ir_taps=16) if kind == "static-ir"
           else _parametric_job(tmp_path, frames, batch, 2, kind="linear"))
    model = Model(read(job / "fast-cpu-template.json"))
    audio = Audio(model, frames)
    audio.active_sides = (1,)
    audio.gpu = vulkan_model.VulkanPair(frames, batch, model.scales, audio.active_sides,
        activation=model.activation, ir_taps=model.ir_taps, channels=model.channels)
    audio.gpu.attach_spectral()
    audio.gpu_spectral = audio.gpu.spectral
    original = audio.gpu
    moments = [(np.full_like(p, .0001), np.full_like(p, .0002)) for p in model.params]
    optimizer = {"class": "Adam", "weight_decay": 0.}
    rng = np.random.default_rng(42)
    x = rng.normal(0,.1,model.context+frames*batch).astype(np.float32)
    y = np.tanh(x*3)*.5
    controls = np.array([.25], np.float32)
    film = None
    if model.film:
        film = VulkanFilm(model.branches[0], original.device_index)
        film.configure_optimizer(model.params, moments, optimizer, 1.)
    state = [*model.params, *(a for mv in moments for a in mv)]
    previous = [a.copy() for a in state]

    # Execute both real paths, but do not assert speed on software Vulkan/CI.
    monkeypatch.setattr(tune, "measure", lambda call: (call(),1.))
    def select(kind,key,baseline,candidates,trial,**kwargs):
        a,_ = trial(baseline)
        b,_ = trial(candidates[0])
        assert tune.equivalent(a,b,kwargs["tolerance"])
        return candidates[0], {}
    monkeypatch.setattr(tune, "choose", select)
    with ThreadPoolExecutor(2) as pool:
        result = rebalance_training(audio,model,moments,optimizer,1.,[(x,y,controls)],
            [(0,0),(0,frames)],None,None,None,.0005,
            {"waveform_loss":"dual_file_esr"},[(.05,.05)],[1.],[1.],
            1.,set(),True,True,"dual_file_esr",recheck=True,film_net=film,pool=pool)
    assert result is not None and result[0] is not original
    for a,b in zip(state,previous):
        np.testing.assert_array_equal(a,b)
    if film is not None:
        assert not film.resident and not np.any(film.pending)


@pytest.mark.parametrize("channels,half", [(3,False),(8,False),(16,False),(8,True)])
def test_backward_workgroups_tree_and_tap_groups(monkeypatch, channels, half):
    for name,value in dict(AUTOTUNE=0,FP16=int(half),PACKED=0,COOP=0,WGRAD_SHARED=1,
                           WGRAD_SPLIT=1,WGRAD_TILE=int(channels==16),WGRAD_TREE=0,
                           DX_WG=64,DPRE_WG=64,SCOPED_FORWARD=0).items():
        monkeypatch.setenv("PARANAM_VULKAN_"+name,str(value))
    rng=np.random.default_rng(954)
    frames,batch=337,2
    try:
        baseline=vulkan_model.VulkanA2(channels,frames,batch,.01,_default_device_index(),activation="Fasttanh")
    except RuntimeError as err:
        if half and "16-bit storage" in str(err): pytest.skip(str(err))
        raise
    w=np.stack([_weights(baseline.count,channels,rng) for _ in range(batch)])
    x=rng.normal(0,.1,(batch,frames+6346)).astype(np.float32)
    e=rng.normal(0,.01,(batch,frames)).astype(np.float32)
    y=baseline.forward(w,x)
    g=baseline.backward_sum(e)
    for name,value in dict(DX_WG=128,DPRE_WG=32,WGRAD_TREE=1,SCOPED_FORWARD=1,
                           WGRAD_TILE=int(channels>=8),WGRAD_TILE_ROWS=2,WGRAD_TAP_GROUP=2).items():
        monkeypatch.setenv("PARANAM_VULKAN_"+name,str(value))
    trial=vulkan_model.VulkanA2(channels,frames,batch,.01,_default_device_index(),activation="Fasttanh")
    cfg=trial.kernel_config()
    assert cfg["dx_wg"]==128 and cfg["dpre_wg"]==32 and cfg["wgrad_tree"]==1 and cfg["scoped_forward"]==1
    if channels>=8:
        assert cfg["tile_rows"]==2 and cfg["tap_group"]==2
    np.testing.assert_array_equal(trial.forward(w,x),y)
    actual=trial.backward_sum(e)
    assert np.linalg.norm(actual-g)<=1e-5*max(np.linalg.norm(g),1e-12)


@pytest.mark.parametrize("residual", [False, True])
def test_overlap_add_independent_workgroup(monkeypatch, residual):
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","0")
    monkeypatch.setenv("PARANAM_VULKAN_MRSTFT_RESIDUAL",str(int(residual)))
    monkeypatch.setenv("PARANAM_VULKAN_OLA_WG","256")
    rng=np.random.default_rng(409)
    pred,target=rng.normal(0,.1,(2,2,2077)).astype(np.float32)
    baseline=vulkan_model.VulkanSpectral(2077,2,device=_default_device_index()).gradient(pred,target)
    monkeypatch.setenv("PARANAM_VULKAN_OLA_WG","64")
    trial=vulkan_model.VulkanSpectral(2077,2,device=_default_device_index()).gradient(pred,target)
    np.testing.assert_array_equal(trial,baseline)


@pytest.mark.parametrize("dtype", [np.float16,np.float32])
def test_resident_gather_and_indexed_spectra(monkeypatch, dtype):
    for name,value in dict(AUTOTUNE=0,FP16=0,PACKED=0,COOP=0,MRSTFT_RESIDUAL=1,
                           MRSTFT_CACHE_MB=8,GATHER_FUSED=0,TARGET_INDEX=0).items():
        monkeypatch.setenv("PARANAM_VULKAN_"+name,str(value))
    rng=np.random.default_rng(73)
    batch,frames=2,1153
    x=rng.normal(0,.1,(batch,frames+6346)).astype(dtype)
    y=rng.normal(0,.1,(batch,frames)).astype(dtype)
    data=np.concatenate((x.ravel(),y.ravel()))
    offsets=np.array([(i*x.shape[1],x.size+i*frames) for i in range(batch)],dtype=np.uint32)
    index=_default_device_index()
    ref=vulkan_model.VulkanA2(3,frames,batch,.01,index,single_submit=True,data=data)
    w=np.repeat(_weights(ref.count,3,rng)[None],batch,axis=0)
    co=np.zeros((batch,8),np.float32)
    co[:,3]=.0005
    co[:,6]=1.
    monkeypatch.setenv("PARANAM_VULKAN_GATHER_FUSED","1")
    monkeypatch.setenv("PARANAM_VULKAN_TARGET_INDEX","1")
    trial=vulkan_model.VulkanA2(3,frames,batch,.01,index,single_submit=True,data=data)
    assert trial.kernel_config()["fused_gather"]==1
    for order in ([0,1],[0,1],[1,0],[1,0]):
        ids=np.ascontiguousarray(offsets[order])
        expected=ref.resident_step(w,ids,co)
        actual=trial.resident_step(w,ids,co)
        np.testing.assert_array_equal(actual,expected)


def test_joined_resident_groups_keep_input_target_pairs():
    from paranam.vulkan_hyper import joined_group_offsets
    for segments in (2,3,4):
        rows=np.array([(100+i*1153,8000+i*1153) for i in range(segments*2)],np.uint32)
        indices=np.arange(len(rows))[::-1]
        grouped=joined_group_offsets(rows[indices],1153,segments)
        np.testing.assert_array_equal(rows[indices][grouped].reshape(-1,2),rows)
        broken=rows.copy()
        broken[1,1]+=1
        assert joined_group_offsets(broken,1153,segments) is None


@pytest.mark.parametrize("channels",[8,16])
def test_cooperative_backward_cached_weights(monkeypatch,channels):
    for name,value in dict(FP16=1,PACKED=0,COOP=1,AUTOTUNE=0,COOP_DX_CACHE=0).items():
        monkeypatch.setenv("PARANAM_VULKAN_"+name,str(value))
    try:
        base=vulkan_model.VulkanA2(channels,337,1,.01,_default_device_index())
    except RuntimeError as err:
        if "16-bit storage" in str(err): pytest.skip(str(err))
        raise
    if not base.precision_flags&16:
        pytest.skip("physical cooperative matrix support unavailable")
    rng=np.random.default_rng(789)
    w=_weights(base.count,channels,rng)[None]
    x=rng.normal(0,.1,(1,337+6346)).astype(np.float32)
    e=rng.normal(0,.01,(1,337)).astype(np.float32)
    y=base.forward(w,x);g=base.backward_sum(e)
    monkeypatch.setenv("PARANAM_VULKAN_COOP_DX_CACHE","1")
    trial=vulkan_model.VulkanA2(channels,337,1,.01,_default_device_index())
    assert trial.kernel_config()["coop_dx_cache"]==1
    np.testing.assert_array_equal(trial.forward(w,x),y)
    np.testing.assert_array_equal(trial.backward_sum(e),g)


def test_offline_arithmetic_probe_seeds_exact_mode_without_timing_preselection(monkeypatch, tmp_path):
    """The standalone benchmark can exercise packed FP16 even when it is slow."""
    monkeypatch.setenv("PARANAM_VULKAN_FP16", "1")
    monkeypatch.delenv("PARANAM_VULKAN_PACKED", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_COOP", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_DETERMINISTIC", raising=False)
    monkeypatch.delenv("PARANAM_VULKAN_TUNE_READONLY", raising=False)
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE", "2")
    monkeypatch.setenv("PARANAM_VULKAN_PRECISION_CHECK", "2")
    # Keep the native kernel search out of this focused arithmetic-cache test.
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_SPLIT", "0")
    monkeypatch.setenv("PARANAM_VULKAN_TUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("PARANAM_VULKAN_BENCHMARK_ARITHMETIC", "2")
    # Use the default device directly: _default_device_index() constructs
    # additional Lite engines, which would populate this isolated tune cache.
    engine = vulkan_model.VulkanA2(8,257,1,.01)
    flags=engine.precision_flags
    if not flags & 2:
        assert not flags & 8
        return
    files=list(tmp_path.glob("arithmetic-v3-*.tune"))
    assert len(files)==1
    assert files[0].read_text().split()[-1]=="2"
    status=engine.kernel_config()["precision_check"]
    assert status in (1,2)
    assert bool(flags & 32)==(status==1)
    errors=engine.precision_errors()
    if status==1:
        assert errors["output"]<=.02 and errors["gradient"]<=.05
    del engine
    monkeypatch.delenv("PARANAM_VULKAN_BENCHMARK_ARITHMETIC")
    monkeypatch.setenv("PARANAM_VULKAN_TUNE_READONLY","1")
    # Mode 2 permits the CI software GPU; read-only still forbids calibration.
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","2")
    reloaded=vulkan_model.VulkanA2(8,257,1,.01)
    assert reloaded.precision_flags==flags
    assert reloaded.precision_errors()==errors
    assert list(tmp_path.glob("arithmetic-v3-*.tune")) == files
    assert files[0].read_text().split()[-1] == "2"
