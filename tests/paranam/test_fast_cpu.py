"""Verify the native serialized-weight ABI against the shipping player models."""
import numpy as np
import pytest
import torch
from nam.models.parametric import HyperA2, FiLMA2
from paranam.fast_cpu_model import Kernel, library_path
from paranam.fast_cpu_prepare import build_template
from paranam.fast_cpu_training import Model
from paranam.fast_cpu_training import run, save, read
from paranam.fast_cpu_loss import rates_for_update, spectral_gradient, waveform_gradient


@pytest.mark.parametrize("pre, floor", [(0., 40.), (.85, 30.)])
@pytest.mark.parametrize("scale", [1., 0.007924466, 2.])
def test_default_parametric_loss_gradient_matches_torch(pre, floor, scale):
    from nam.models.losses import dual_file_esr, multi_resolution_stft_loss
    rng = np.random.default_rng(128)
    target = rng.normal(0, .1, (2, 2048)).astype("float32")
    pred = target*.6 + rng.normal(0, .01, target.shape).astype("float32")
    ref = torch.tensor(pred, requires_grad=True)
    goal = torch.tensor(target)
    energies = (.01, .01*(1+pre**2))
    settings = dict(waveform_loss="dual_file_esr", dual_pre_emphasis=pre, dual_floor_db=floor,
                    waveform_loss_scale=scale)
    loss = scale*dual_file_esr(ref, goal, energies, pre, 1.) + .0005*multi_resolution_stft_loss(ref, goal)
    loss.backward()
    result = waveform_gradient(pred, target, settings, energies) + .0005*spectral_gradient(pred, target)
    np.testing.assert_allclose(result, ref.grad.numpy(), rtol=.0005, atol=1e-7)


@pytest.mark.parametrize("value", [0, -1, True, "1", None, float("nan"), float("inf"), 101])
def test_waveform_loss_scale_rejects_invalid_values(value):
    from nam._training_defaults import waveform_loss_scale
    with pytest.raises(ValueError, match="Waveform loss scale"):
        waveform_loss_scale({"waveform_loss_scale": value})


def test_waveform_loss_scale_leaves_auxiliary_level_term_unchanged():
    from nam.models.losses import dual_file_esr, rms_level_loss
    target = np.full((2, 8), .1, dtype=np.float32)
    pred = target * 1.4
    ref = torch.tensor(pred, requires_grad=True)
    goal = torch.tensor(target)
    scale = .007924466
    settings = dict(waveform_loss="dual_file_esr_level", dual_pre_emphasis=0.,
                    waveform_loss_scale=scale, rms_level_weight=.2,
                    rms_level_min_rms_dbfs=-58.)
    energies = (.01, .01)
    loss = scale*dual_file_esr(ref, goal, energies, 0., 1.) + .2*rms_level_loss(ref, goal, 10**(-58/10))
    loss.backward()
    np.testing.assert_allclose(waveform_gradient(pred, target, settings, energies),
                               ref.grad.numpy(), rtol=.0005, atol=1e-7)
    # The normalized Mute waveform term scales with the corresponding real-capture term.
    ref = torch.tensor(pred, requires_grad=True)
    (scale*dual_file_esr(ref, torch.zeros_like(ref), energies, 0., 1.)).backward()
    np.testing.assert_allclose(waveform_gradient(pred, np.zeros_like(target), dict(settings, synthetic_mute_loss_normalized=True), energies, synthetic=True),
                               ref.grad.numpy(), rtol=1e-6)


@pytest.mark.parametrize("weight", [0., .5, 1., 3.])
@pytest.mark.parametrize("mode", ["mse", "segment_esr", "dual_file_esr", "dual_file_esr_level"])
def test_synthetic_mute_normalized_gradient_and_gpu_coefficients(mode, weight):
    from paranam.fast_cpu_loss import file_energies, waveform_coefficients, pre_emphasis
    rng = np.random.default_rng(42)
    captures = [rng.normal(0, rms, 101).astype(np.float32) for rms in (.01, .1, .2)]
    captures.insert(1, np.zeros(101, np.float32))
    pre = .85
    energies = file_energies(captures, {1}, pre, 30.)
    expected = tuple(np.median(v) for v in zip(*[(np.mean(y*y), np.mean(pre_emphasis(y, pre)**2)) for i, y in enumerate(captures) if i != 1]))
    np.testing.assert_allclose(energies[1], expected, rtol=1e-6)
    target = np.zeros((2, 23), np.float32)
    pred = rng.normal(0, .1, target.shape).astype(np.float32)
    settings = dict(waveform_loss=mode, synthetic_mute_loss_weight=weight, dual_pre_emphasis=pre,
                    dual_raw_weight=.7, waveform_loss_scale=.5, rms_level_weight=.2)
    ref = torch.tensor(pred, requires_grad=True)
    if mode.startswith("dual_file"):
        loss = .5*weight*(.7*ref.square().mean()/energies[1][0]
                          + (ref[:, 1:]-pre*ref[:, :-1]).square().mean()/energies[1][1])
    elif mode == "segment_esr":
        loss = weight*ref.square().mean()/energies[1][0]
    else:
        loss = weight*2.*ref.square().mean()
    loss.backward()
    grad = waveform_gradient(pred, target, settings, energies[1], True, 2.)
    co = waveform_coefficients(target, settings, energies[1], True, 2.)
    gpu = pred*co[:, 0:1]
    hp = (pred[:, 1:]-co[:, 2:3]*pred[:, :-1])*co[:, 1:2]
    gpu[:, 1:] += hp
    gpu[:, :-1] -= co[:, 2:3]*hp
    np.testing.assert_allclose(grad, ref.grad.numpy(), rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(gpu, grad, rtol=2e-6, atol=1e-8)
    assert np.all(co[:, 3:6] == 0)


@pytest.mark.parametrize("mode", ["mse", "segment_esr", "dual_file_esr", "dual_file_esr_level"])
@pytest.mark.parametrize("weight", [0., .008, 1., 3.])
def test_legacy_mute_objective_matches_v0102(mode, weight):
    from paranam.fast_cpu_loss import waveform_gradient, waveform_coefficients, uses_mse_batch
    from nam._training_defaults import synthetic_mute_loss_normalized
    rng = np.random.default_rng(938)
    pred = rng.normal(0, .1, (16, 8192)).astype(np.float32)
    target = np.zeros_like(pred)
    options = dict(waveform_loss=mode, synthetic_mute_loss_weight=weight,
                   synthetic_mute_loss_normalized=False, dual_pre_emphasis=.85,
                   dual_raw_weight=2., waveform_loss_scale=.5)
    scale = 2. if mode == "mse" else 1.
    expected = pred*(2*scale*weight/pred.size)
    grad = waveform_gradient(pred, target, options, None, True, 2.)
    co = waveform_coefficients(target, options, None, True, 2.)
    np.testing.assert_array_equal(grad, expected)
    np.testing.assert_allclose(pred*co[:, :1], expected, rtol=2e-7, atol=1e-12)
    assert np.all(co[:, 1:6] == 0)
    assert uses_mse_batch(options, True)
    # Specs from the old release and early draft have distinct frozen semantics.
    assert not synthetic_mute_loss_normalized({"waveform_loss": mode})
    assert synthetic_mute_loss_normalized({"waveform_loss": mode, "synthetic_mute_loss_weight": 1.})


@pytest.mark.parametrize("value", [-1, True, "1", None, float("nan"), float("inf"), 101])
def test_synthetic_mute_weight_rejects_invalid_values(value):
    from nam._training_defaults import synthetic_mute_loss_weight
    with pytest.raises(ValueError, match="Synthetic Mute Loss Weight"):
        synthetic_mute_loss_weight({"synthetic_mute_loss_weight": value})


def _batch_spectral_gradient(pred, target):
    """The original whole-batch formulation, kept as the parity reference."""
    from scipy.fft import irfft, rfft
    from paranam.fast_cpu_loss import RESOLUTIONS, hann
    grad = np.zeros_like(pred)
    for fft, hop, length in RESOLUTIONS:
        pad = fft//2
        window = hann(fft, length)

        def transform(signal):
            centered = np.pad(signal, ((0, 0), (pad, pad)), mode="reflect")
            return rfft(np.lib.stride_tricks.sliding_window_view(centered, fft, axis=-1)[:, ::hop]*window)

        spectrum = transform(pred)
        energy = spectrum.real**2 + spectrum.imag**2
        magnitude = np.sqrt(np.maximum(energy, 1e-8))
        goal = np.maximum(np.abs(transform(target)), 1e-4)
        difference = magnitude - goal
        norm = np.linalg.norm(difference.ravel())
        derivative = np.sign(difference)/(magnitude*magnitude.size)
        if norm:
            derivative += difference/(norm*np.linalg.norm(goal.ravel()))
        adjoint = np.where(energy >= 1e-8, derivative/magnitude, 0)*spectrum
        adjoint[..., (0, -1)] *= 2
        frames = irfft(adjoint, n=fft)*(fft/2)*window
        centered = np.zeros((pred.shape[0], pred.shape[-1]+2*pad), dtype=pred.dtype)
        for i in range(frames.shape[1]):
            centered[:, i*hop:i*hop+fft] += frames[:, i]
        center = centered[:, pad:-pad]
        center[:, 1:pad+1] += centered[:, :pad][:, ::-1]
        center[:, -pad-1:-1] += centered[:, -pad:][:, ::-1]
        grad += center
    return grad / len(RESOLUTIONS)


@pytest.mark.parametrize("samples", [2048, 8192 + 77])
def test_windowed_spectral_gradient_matches_batch_formula_on_any_pool(samples):
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(7)
    target = rng.normal(0, .1, (5, samples)).astype("float32")
    target[1] = 0  # Silent window exercises the magnitude floors.
    pred = (target*.7 + rng.normal(0, .01, target.shape)).astype("float32")
    serial = spectral_gradient(pred, target)
    with ThreadPoolExecutor(3) as pool:
        np.testing.assert_array_equal(spectral_gradient(pred, target, pool.map), serial)
    expected = _batch_spectral_gradient(pred, target)
    np.testing.assert_allclose(serial, expected, rtol=1e-4, atol=1e-6*np.abs(expected).max())
    if not library_path().exists():
        return
    from paranam.fast_cpu_model import Spectral
    for fast in (False, True):  # AudioFFT (double) and PFFFT (float32)
        states = [Spectral(samples, fast) for _ in range(len(pred))]
        native = spectral_gradient(pred, target, native=states)
        with ThreadPoolExecutor(3) as pool:
            np.testing.assert_array_equal(spectral_gradient(pred, target, pool.map, states), native)
        # Different FFTs round differently near the window edges (all within
        # ~4e-4 of a float64 reference), so compare with a tolerance.
        np.testing.assert_allclose(native, expected, rtol=1e-3, atol=1e-3*np.abs(expected).max())


@pytest.mark.parametrize("floor_dbfs", [-90.0, -55.0])
def test_mrstft_soft_floor_matches_pytorch(floor_dbfs):
    from nam._dependencies.auraloss.freq import MultiResolutionSTFTLoss
    from paranam.fast_cpu_model import Spectral
    rng = np.random.default_rng(133)
    target = rng.normal(0, .002, (2, 2048)).astype(np.float32)
    pred = (target * .8 + rng.normal(0, .0001, target.shape)).astype(np.float32)
    torch_pred = torch.tensor(pred[:, None, :], requires_grad=True)
    loss = MultiResolutionSTFTLoss(mrstft_floor_dbfs=floor_dbfs)
    loss(torch_pred, torch.tensor(target[:, None, :])).backward()
    expected = torch_pred.grad[:, 0].numpy()
    actual = spectral_gradient(pred, target, floor_dbfs=floor_dbfs)
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3 * np.abs(expected).max())
    assert not np.array_equal(actual, spectral_gradient(pred, target))
    if library_path().exists():
        for fast in (True, False):
            states = [Spectral(pred.shape[1], fast, floor_dbfs) for _ in pred]
            native = spectral_gradient(pred, target, native=states, floor_dbfs=floor_dbfs)
            np.testing.assert_allclose(native, expected, rtol=2e-3, atol=2e-3 * np.abs(expected).max())


def test_parametric_lr_groups_advance_at_their_frozen_boundaries():
    config = dict(**{"class": "IndependentGroupLR"}, kwargs=dict(
        audio=dict(interval="step", step_size=62, gamma=.994),
        hypernetwork=dict(interval="step", step_size=1000, gamma=.95)))
    assert rates_for_update(config, (.004, .002), 5, 61) == [.004, .002]
    assert rates_for_update(config, (.004, .002), 5, 62) == [.004*.994, .002]
    assert rates_for_update(config, (.004, .002), 12, 1000) == [.004*.994**16, .002*.95]


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("activation", ["LeakyReLU", "Fasttanh"])
@pytest.mark.parametrize("kind", ["HyperA2", "HyperA2 LeakyReLU", "linear", "neural"])
def test_native_conditioned_training(kind, activation):
    config = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01)
    if activation != "LeakyReLU":
        config["activation"] = activation
    if not kind.startswith("HyperA2"):
        config["conditioning"] = kind
    elif kind == "HyperA2":
        config["hypernet"] = dict(hidden_sizes=[8], mode="low_rank", rank=2)
    else:  # as imported capture projects declare it: two LeakyReLU hidden layers
        config["hypernet"] = dict(hidden_sizes=[8, 8], activation="LeakyReLU", mode="low_rank", rank=2)
        kind = "HyperA2"
    template = build_template(dict(net=dict(name=kind, config=config)), {}, 48000)
    native = Model(template)
    rng = np.random.default_rng(42)
    # Nonzero readout exercises the conditioner trunk and FiLM folding.
    for branch in native.branches:
        branch.net.params[-2][:] += rng.normal(0, .003, branch.net.params[-2].shape)
    reference = (HyperA2 if kind == "HyperA2" else FiLMA2).init_from_config(config)
    reference.import_weights(native.export()["weights"])
    x = rng.normal(0, .2, 6346+73).astype("float32")
    outputs = reference.forward_sizes(torch.tensor(x[None]), torch.tensor([[2.5]]))
    assert native.activation == activation
    kernels = [Kernel(c, 73, .01, activation) for c in (3, 8)]
    weights = native.forward(np.array([-.5], np.float32))
    gradients = []
    for i, (k,w) in enumerate(zip(kernels,weights)):
        y = k.forward(w,x)
        np.testing.assert_allclose(y, outputs[0,i].detach().numpy(), atol=2e-6, rtol=2e-4)
        gradients.append(k.backward(np.ones(73, np.float32)))
    outputs.sum().backward()
    native_grads = native.backward(gradients)
    start = 0
    for i, group in enumerate(native.groups):
        if kind == "HyperA2":
            branch = reference.branch(("lite","full")[i])
            base, condition = branch._template, branch._hypernet
        else:
            base, condition = reference._template, reference._conditioner
        expected = [np.concatenate([p.grad.numpy().ravel() if p.grad is not None
                    else np.zeros(p.numel()) for p in base.parameters()])]
        expected.extend(p.grad.numpy() for p in condition.parameters())
        for g, ref in zip(native_grads[start:start+len(group)], expected):
            np.testing.assert_allclose(g, ref, atol=1e-5, rtol=.001)
        start += len(group)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_native_static_worker_resumes_and_exports(tmp_path, monkeypatch):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    import soundfile as sf
    from nam.train.core import _get_packed_model_config
    from nam.models.wavenet import PackedWaveNet

    job = tmp_path / "job"
    (tmp_path / "training").mkdir()
    rng = np.random.default_rng(128)
    x = rng.normal(0, .1, 6602).astype("float32")
    sf.write(tmp_path / "x.wav", x, 48000, subtype="FLOAT")
    sf.write(tmp_path / "y.wav", x*.8, 48000, subtype="FLOAT")
    config = _get_packed_model_config()
    template = build_template(config, {}, 48000)
    model = Model(template)
    packed = PackedWaveNet.init_from_config(config["net"]["config"])
    w = model.forward(None)
    for i, sub in enumerate(template["model"]["config"]["submodels"]):
        packed.extract_submodel(i).import_weights(sub["model"]["weights"])
    # Validate that the stock template fits the optimized native model.
    for i, c in enumerate((3, 8)):
        kernel = Kernel(c, 256, model.scales[i])
        assert kernel.forward(w[i], x).shape == (256,)
    template["capture_paths"] = {"test": ["y.wav"]}
    row = dict(x_path="x.wav", y_path="y.wav")
    spec = dict(project=str(tmp_path), model=config, static_captures=[dict(id="test", name="Test")],
                data={key:[row] for key in ("train", "validation", "train_evaluation")},
                preferences=dict(device="fast_cpu", batch_size=1, epochs=1,
                                 advanced_training=dict(ny=128, learning_rate=.001)))
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    save(job / "command.json", dict(action="pause"))
    run(job)
    assert read(job / "progress.json")["status"] == "paused"
    save(job / "command.json", dict(action="switch_device"))
    save(job / "epoch-target.json", dict(epochs=2))
    run(job)
    assert read(job / "progress.json")["status"] == "paused"
    assert read(job / "resume-0.json")["completed_epoch"] == 1
    with np.load(job / "resume-0.ckpt", allow_pickle=False) as checkpoint:
        assert int(checkpoint["epoch"]) == 1
        assert int(checkpoint["step"]) > 0
        info = read(job / "resume-0.json")
        assert info["restart_epoch"] == 2
        assert info["adam_step"] == int(checkpoint["step"])
        assert info["global_step"] == int(checkpoint["schedule_step"] if "schedule_step" in checkpoint else checkpoint["step"])
        legacy_saved = {key:checkpoint[key] for key in checkpoint.files}
    # Re-encode the committed epoch using the previous release's NumPy
    # writer, then resume the real native worker from that historical ZIP.
    with (job / "resume-0.ckpt").open("wb") as stream:
        np.savez(stream, **legacy_saved)
    save(job / "command.json", {})
    run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_epoch"] == 2
    from pathlib import Path
    export = read(Path(progress["export"]))
    assert export["architecture"] == "SlimmableContainer"
    assert export["config"]["submodels"][1]["model"]["metadata"]["name"] == "Test"
    md = export["metadata"]
    assert {"date", "loudness", "gain"} <= md.keys()
    assert md["training"]["validation_esr_mean"] == pytest.approx(
        (md["training"]["validation_esr_full"]+md["training"]["validation_esr_lite"])/2)
    for child in export["config"]["submodels"]:
        assert {"date", "loudness", "gain", "training"} <= child["model"]["metadata"].keys()
    assert md["loudness"] == export["config"]["submodels"][1]["model"]["metadata"]["loudness"]


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("kind", ["HyperA2", "linear", "neural"])
def test_native_worker_trains_and_exports_parametric_recipe(tmp_path, kind, monkeypatch):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    import soundfile as sf
    from paranam.recipes import training_preset

    job = tmp_path / "job"
    (tmp_path / "training").mkdir()
    rng = np.random.default_rng(128)
    x = rng.normal(0, .1, 6346+2*2048).astype("float32")
    sf.write(tmp_path / "x.wav", x, 48000, subtype="FLOAT")
    sf.write(tmp_path / "y.wav", x*.8, 48000, subtype="FLOAT")
    config = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01)
    preset = "HyperA2"
    if kind == "HyperA2":
        config["hypernet"] = dict(hidden_sizes=[8], mode="low_rank", rank=2)
    else:
        config["conditioning"] = kind
        preset = f"FiLMA2 {kind.title()}"
    options = training_preset(preset)
    if kind == "neural":
        config["conditioner_activation"] = options["hypernetwork_activation"]
    options["ny"] = 2048
    model_config = dict(net=dict(name=kind, config=config), optimizer={"class": "Adam"},
                        loss=dict(mrstft_weight=.0005, training_recipe="a2"))
    template = build_template(model_config, {}, 48000)
    template["parametric_recipe_version"] = 1
    template["native_recipe_version"] = 2
    options.update(checkpoint_method="combined", checkpoint_alpha=.35,
                   snr_weighted_loss_normalization=True)
    row = dict(x_path="x.wav", y_path="y.wav", params=dict(Drive=2.5))
    spec = dict(project=str(tmp_path), model=model_config,
                learning=dict(waveform_loss="dual_file_esr", dual_pre_emphasis=options["dual_pre_emphasis"],
                              snr_weighted_loss_normalization=True, snr_noise_powers={"y.wav": .001},
                              trainer=dict(gradient_clip_val=1)),
                data={key:[row] for key in ("train", "validation", "train_evaluation")},
                preferences=dict(device="fast_cpu", batch_size=2, epochs=1, advanced_training=options))
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    from pathlib import Path
    export = read(Path(progress["export"]))
    assert export["metadata"]["training"]["waveform_loss"] == "dual_file_esr"
    assert export["metadata"]["training"]["mrstft_weight"] == .0005
    assert export["metadata"]["training"]["checkpoint_method"] == "combined"
    assert export["metadata"]["training"]["checkpoint_alpha"] == .35
    assert export["weights"] != template["model"]["weights"]
    assert {"date", "loudness", "gain"} <= export["metadata"].keys()
    assert "advanced_training" in export["metadata"]["training"]
    assert "validation_reference" not in export["metadata"]["training"]
    reference = (HyperA2 if kind == "HyperA2" else FiLMA2).init_from_config(config)
    reference.import_weights(export["weights"])



def test_native_snr_and_rms_scales_match_torch_rules():
    from paranam.fast_cpu_loss import capture_loss_scales
    target = np.full(64, .1, np.float32)
    config = dict(rms_loss_normalization=True, rms_loss_normalization_exponent=2,
                  snr_weighted_loss_normalization=True)
    mse, spectral = capture_loss_scales(target, config, noise_power=.0075)
    assert mse == pytest.approx((10**(-18/10)/.01)*.25)
    assert spectral == pytest.approx(.5)
    assert capture_loss_scales(target, dict(snr_weighted_loss_normalization=True), noise_power=.02) == (.1, .2)
    assert capture_loss_scales(target, dict(snr_weighted_loss_normalization=True), noise_power=None) == (1., 1.)


@pytest.mark.parametrize("method", ["validation", "combined", "tolerance"])
def test_native_selection_matches_pytorch_selector(tmp_path, method):
    from paranam.fast_cpu_training import _select_native, _selected_payload
    from paranam.checkpoint_selection import select_candidate
    frontier = {"full": [], "lite": []}
    all_candidates = {"full": [], "lite": []}
    for epoch, (full, lite, tf, tl) in enumerate([(1., .8, .9, .8), (1.04, .7, .1, .9), (.99, .72, .8, .1)], 1):
        for size, val, train in (("full", full, tf), ("lite", lite, tl)):
            item = dict(epoch=epoch, val=val, train=train)
            all_candidates[size].append(item)
            frontier[size] = _select_native(frontier[size], item, method, .5)
        payload = dict(architecture="ParametricSlimmableContainer",
                       config=dict(submodels=[{}, dict(weight_offset=1)]),
                       weights=[epoch, epoch*10],
                       metadata=dict(training=dict(validation_esr_full=full, validation_esr_lite=lite,
                           train_esr_full=tf, train_esr_lite=tl, epoch_full=epoch, epoch_lite=epoch)))
        save(tmp_path / f"epoch-{epoch:06d}.json", payload)
    selected = _selected_payload(tmp_path, frontier, method, .5, False)
    f = select_candidate(all_candidates["full"], method, .5)["epoch"]
    l = select_candidate(all_candidates["lite"], method, .5)["epoch"]
    assert selected["weights"] == [l, f*10]
    assert _selected_payload(tmp_path, frontier, method, .5, True)["weights"] == [f, f*10]


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_modern_static_uses_advanced_optimizer_and_decay(tmp_path, monkeypatch):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    import soundfile as sf
    from nam.train.core import _get_packed_model_config
    job = tmp_path / "job"
    (tmp_path / "training").mkdir()
    x = np.random.default_rng(12).normal(0, .1, 6346+2*128).astype("float32")
    sf.write(tmp_path/"x.wav", x, 48000, subtype="FLOAT")
    sf.write(tmp_path/"y.wav", x*.8, 48000, subtype="FLOAT")
    config = _get_packed_model_config()
    config["optimizer"].update({"class":"AdamW", "weight_decay":.01})
    config["loss"]["mrstft_weight"] = None
    template = build_template(config, {}, 48000, seed=0)
    template.update(native_recipe_version=2, capture_paths={"test":["y.wav"]})
    row = dict(x_path="x.wav", y_path="y.wav")
    spec = dict(project=str(tmp_path), model=config, learning=dict(seed=0, trainer=dict(deterministic=True, gradient_clip_val=1)),
                static_captures=[dict(id="test", name="Test")],
                data={key:[row] for key in ("train", "validation", "train_evaluation")},
                preferences=dict(device="fast_cpu", batch_size=1, epochs=1,
                                 advanced_training=dict(ny=128, learning_rate=.001)))
    save(job/"spec.json", spec)
    save(job/"fast-cpu-template.json", template)
    run(job)
    export = read(__import__("pathlib").Path(read(job/"progress.json")["export"]))
    assert export["metadata"]["training"]["optimizer"] == "AdamW"
    assert export["metadata"]["training"]["deterministic_training"] is True
    assert export["metadata"]["training"]["seed"] == 0
    assert export["metadata"]["training"]["batch_seed"] == 0
    save(job/"epoch-target.json", dict(epochs=2))
    run(job)
    assert read(job/"progress.json")["completed_epoch"] == 2



@pytest.mark.parametrize("kind", ["Adam", "AdamW"])
def test_native_optimizer_matches_torch_with_decay_and_clipping(kind):
    from paranam.fast_cpu_training import optimize
    rng = np.random.default_rng(42)
    initial = rng.normal(0, .1, (8,)).astype(np.float32)
    weights = initial.copy()
    p = torch.nn.Parameter(torch.tensor(initial.copy()))
    optimizer = getattr(torch.optim, kind)([p], lr=.002, weight_decay=.03)
    moments = [(np.zeros_like(weights), np.zeros_like(weights))]
    for step in range(1, 5):
        gradient = rng.normal(0, .4, (8,)).astype(np.float32)
        p.grad = torch.tensor(gradient.copy())
        torch.nn.utils.clip_grad_norm_([p], .2)
        optimizer.step()
        optimize([weights], [gradient.copy()], moments, step, [.002],
                 {"class": kind, "weight_decay": .03}, .2)
        np.testing.assert_allclose(weights, p.detach().numpy(), rtol=2e-6, atol=1e-8)


@pytest.mark.parametrize("kind, decay, clip, scale", [
    ("Adam", 3.17e-7, 1.0, 1.0),   # clipping active (NumPy 2: float64 gradient and moments)
    ("Adam", 3.17e-7, 1.0, 1e-4),  # clipping inactive
    ("Adam", 0.0, None, 1.0),      # no clipping, no decay
    ("Adam", .03, .2, 1.0),
    ("AdamW", .03, .2, 1.0),
    ("AdamW", .03, 50.0, 1.0),
])
def test_native_adam_matches_numpy_bit_for_bit(monkeypatch, kind, decay, clip, scale):
    from paranam import fast_cpu_training as native
    monkeypatch.setattr(native, "_adam", None)
    if native.native_adam() is None:
        pytest.skip("Fast CPU library without adam_update")
    rng = np.random.default_rng(7)
    shapes = [(1001,), (37,), (4096,)]
    initial = [rng.normal(0, .1, s).astype(np.float32) for s in shapes]
    views = native.active_adam_views(initial, [[], [(5, 9)], [(0, 3), (100, 300)]])
    runs = []
    for use_native in (False, True):
        monkeypatch.setattr(native, "_adam", None if use_native else False)
        params = [p.copy() for p in initial]
        moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        grads = np.random.default_rng(11)
        for step in range(1, 7):
            gradients = [(grads.normal(0, 1, s) * scale * 10.0 ** grads.uniform(-6, 1, s)).astype(np.float32)
                         for s in shapes]
            native.optimize(params, gradients, moments, step, [.004, .001, .002],
                            {"class": kind, "weight_decay": decay}, clip, active_views=views)
        runs.append(params + [a for pair in moments for a in pair])
    for reference, result in zip(*runs):
        assert np.array_equal(reference.view(np.uint32), result.view(np.uint32))


def test_native_atomic_retries_windows_sharing_violation(tmp_path, monkeypatch):
    from paranam import fast_cpu_training as native
    path = tmp_path / "progress.json"
    path.write_text('{"epoch":14}')
    original = native.os.replace
    calls = []
    def replace(src, dst):
        calls.append(dst)
        if len(calls) <= 3:
            assert read(path)["epoch"] == 14
            raise PermissionError("temporary WinError 5")
        original(src, dst)
    monkeypatch.setattr(native.os, "replace", replace)
    monkeypatch.setattr(native.time, "sleep", lambda _: None)
    save(path, {"epoch":15})
    assert len(calls) == 4 and read(path)["epoch"] == 15


def test_progress_reporter_keeps_training_alive_on_sharing_violation(tmp_path):
    from paranam.progress_reporter import ProgressReporter
    writes = []
    def writer(path, data):
        writes.append(dict(data))
        if len(writes) == 1:
            raise PermissionError("temporary sharing violation")
        save(path, data)
    with ProgressReporter(tmp_path, read, writer, lambda _: None) as reporter:
        reporter.write(epoch=1, completed_epoch=0, iterations_per_second=2.5)
    progress = read(tmp_path / "progress.json")
    assert progress["epoch"] == 1 and progress["iterations_per_second"] == 2.5
    assert progress["elapsed"] >= 0 and "elapsed_sample_time" in progress


def test_native_export_uses_exact_shared_float32_compaction_and_metadata(monkeypatch):
    from copy import deepcopy
    from nam.train.core import _get_packed_model_config
    from nam.models.exportable import _compact_model_weights
    from nam.models._from_nam import init_from_nam
    from paranam.export_metadata import finalize_native_export
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    config = _get_packed_model_config()
    payload = build_template(config, {"name": "Test"}, 48000)["model"]
    for entry in payload["config"]["submodels"]:
        # Non-float32 output compensation must not be rounded.
        entry["model"]["weights"][-1] *= 1.234567890123
        entry["model"]["config"]["head_scale"] = entry["model"]["weights"][-1]
    payload["metadata"]["training"] = dict(backend="Fast CPU (Mike Oliphant)", optimizer="Adam",
        waveform_loss="mse", mrstft_weight=.0005, validation_esr_full=.1,
        validation_esr_lite=.2, train_esr_full=.11, train_esr_lite=.21,
        epoch=4, epoch_full=4, epoch_lite=3)
    original = deepcopy(payload)
    spec = dict(model=config, static_captures=[dict(name="Test")])
    exported = finalize_native_export(payload, spec)
    assert payload == original
    expected = _compact_model_weights(original, include_untagged=True)
    for index, (before, after) in enumerate(zip(expected["config"]["submodels"], exported["config"]["submodels"])):
        assert before["model"]["weights"] == after["model"]["weights"]
        ref = init_from_nam(original["config"]["submodels"][index]["model"]).eval()
        assert after["model"]["metadata"]["loudness"] == pytest.approx(ref._metadata_loudness())
        assert after["model"]["metadata"]["gain"] == pytest.approx(ref._metadata_gain())
        assert after["model"]["metadata"]["training"]["epoch"] == (3, 4)[index]
        assert after["model"]["metadata"]["training"]["mrstft_weight"] == .0005
        np.testing.assert_array_equal(np.asarray(after["model"]["weights"], np.float32),
                                      np.asarray(original["config"]["submodels"][index]["model"]["weights"], np.float32))


def test_mrstft_switch_and_required_library(monkeypatch):
    from types import SimpleNamespace
    import paranam.fast_cpu_training as training
    audio = SimpleNamespace(spectral=[], frames=8192)
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT", "numpy")
    assert training.Audio.spectral_states(audio, 4) is None  # numerical reference
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT", "fft")
    with pytest.raises(ValueError):
        training.Audio.spectral_states(audio, 4)
    monkeypatch.delenv("PARANAM_FAST_CPU_MRSTFT")
    monkeypatch.setattr("paranam.gpugrad_model.cpu_mrstft_available", lambda: False)
    with pytest.raises(RuntimeError, match="native MRSTFT is required"):
        training.Audio.spectral_states(audio, 4)


def test_frozen_fast_cpu_options_and_developer_overrides(monkeypatch):
    from paranam.fast_cpu_training import effective_native_options
    for name in ("MRSTFT", "THREADS", "PROFILE"):
        monkeypatch.delenv("PARANAM_FAST_CPU_" + name, raising=False)
    monkeypatch.setattr("paranam.fast_cpu_training.available_cpu_workers", lambda: 24)
    assert effective_native_options({}, 16, False) == ("auto", 16, False)
    assert effective_native_options({}, 4, False) == ("auto", 4, False)
    saved = dict(fast_cpu_mrstft="native-pffft", fast_cpu_threads=12, fast_cpu_profile=True)
    assert effective_native_options(saved, 16, False) == ("native-pffft", 12, True)
    assert effective_native_options(saved, 16, True) == ("native-pffft", 12, True)
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "20")
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT", "numpy")
    monkeypatch.setenv("PARANAM_FAST_CPU_PROFILE", "0")
    assert effective_native_options(saved, 16, False) == ("numpy", 20, False)
    assert effective_native_options(saved, 16, True) == ("numpy", 20, False)


def test_hidden_activation_is_read_or_refused():
    from paranam.fast_cpu_model import hidden_slope
    assert hidden_slope(None) == hidden_slope("ReLU") == 0
    assert hidden_slope("LeakyReLU") == .01
    assert hidden_slope(dict(name="LeakyReLU", negative_slope=.2)) == .2
    assert hidden_slope("Tanh") == -4
    for unsupported in ("UnknownActivation", dict(name="LeakyReLU", negative_slope=-1), dict(name="PReLU"), dict(type="LeakyReLU", negative_slope=.2)):
        with pytest.raises(ValueError):
            hidden_slope(unsupported)


def test_switch_position_names_map_like_pytorch():
    from paranam.fast_cpu_training import controls
    options = [dict(name=n, value=v, index_sw=v) for v, n in enumerate(("1", "2", "3"))]
    specs = [dict(name="Tone", type="switch", options=options), dict(name="Gain", min=0, max=10)]
    by_name = controls(dict(params={"Tone": "3", "Gain": 5}), specs)
    assert by_name.tolist() == controls(dict(params={"Tone": 2, "Gain": 5}), specs).tolist() == [0, 0, 1, 0]
    assert controls(dict(params={"Tone": "b"}), [dict(name="Tone", type="switch", enum_names=["a", "b"])]).tolist() == [0, 1]
    with pytest.raises(ValueError):
        controls(dict(params={"Tone": "9", "Gain": 5}), specs)


def test_vulkan_engine_is_opt_in_per_job_with_developer_override(monkeypatch):
    from paranam.fast_cpu_training import effective_engine
    monkeypatch.delenv("PARANAM_FAST_CPU_ENGINE", raising=False)
    assert effective_engine({}) == "cpu"
    assert effective_engine({}, "vulkan") == "vulkan"
    assert effective_engine(dict(fast_cpu_vulkan=False)) == "cpu"
    assert effective_engine(dict(fast_cpu_vulkan=True)) == "vulkan"
    monkeypatch.setenv("PARANAM_FAST_CPU_ENGINE", "cpu")
    assert effective_engine(dict(fast_cpu_vulkan=True)) == "cpu"
    monkeypatch.setenv("PARANAM_FAST_CPU_ENGINE", "opencl")
    with pytest.raises(ValueError):
        effective_engine({})


def test_missing_vulkan_falls_back_to_the_cpu(monkeypatch, capsys):
    from types import SimpleNamespace
    from paranam import fast_cpu_training as native, gpugrad_model
    audio = native.Audio(SimpleNamespace(scales=(.01, .01)), 8192)
    monkeypatch.setattr(gpugrad_model, "available", lambda: False)
    assert not native.attach_training_gpu(audio, 8192, 16, .0005, True)
    message = capsys.readouterr().out
    assert audio.gpu is None
    assert "training on the CPU" in message
    assert "not installed" in message

    def no_device(*args, **kwargs):
        raise RuntimeError("no Vulkan device")
    monkeypatch.setattr(gpugrad_model, "available", lambda: True)
    monkeypatch.setattr(gpugrad_model, "GpugradPair", no_device)
    assert not native.attach_training_gpu(audio, 8192, 16, .0005, True)
    assert audio.gpu is None and audio.gpu_spectral is None
    assert "no Vulkan device" in capsys.readouterr().out


@pytest.mark.parametrize("residual", [False, True])
def test_audio_uses_selected_fft_not_ambient_default(monkeypatch, residual):
    from types import SimpleNamespace
    from paranam import fast_cpu_training as native

    # This unit test must also run without the native library installed.
    # An explicit saved backend takes precedence over the ambient default.
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT", "native-audiofft")
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT_RESIDUAL", "1" if residual else "0")
    # Mock the active PNAM-Engine spectral ABI, not the retired backend.
    monkeypatch.setattr("paranam.gpugrad_model.cpu_mrstft_available", lambda: True)
    cache = object()
    budgets = []
    calls = []

    def make_cache(budget):
        budgets.append(budget)
        return cache

    def make_spectral(frames, fast, floor_dbfs=-300.0, *, cache=None, residual=False):
        calls.append((frames, fast, floor_dbfs, cache, residual))
        return SimpleNamespace(residual=residual)

    monkeypatch.setattr(native, "spectral_cache_budget", lambda: 1024)
    monkeypatch.setattr("paranam.gpugrad_model.CpugradSpectralCache", make_cache)
    monkeypatch.setattr("paranam.gpugrad_model.CpugradSpectralState", make_spectral)
    audio = SimpleNamespace(spectral=[], frames=8192, mrstft_backend="native-pffft",
                            mrstft_floor_dbfs=-80.0)
    states = native.Audio.spectral_states(audio, 2)
    assert len(states) == 2
    assert native.Audio.spectral_states(audio, 2) == states
    assert calls == [(8192, True, -80.0, cache, residual)] * 2
    assert budgets == [1024]

    # NumPy bypasses both native spectral state and native cache allocation.
    audio = SimpleNamespace(spectral=[], frames=8192, mrstft_backend="numpy")
    assert native.Audio.spectral_states(audio, 2) is None
    assert budgets == [1024]
    assert len(calls) == 2


    # An explicitly requested native backend must fail clearly if absent.
    monkeypatch.setattr("paranam.gpugrad_model.cpu_mrstft_available", lambda: False)
    audio = SimpleNamespace(spectral=[], frames=8192, mrstft_backend="native-pffft")
    with pytest.raises(RuntimeError, match="PNAM-Engine native MRSTFT is required"):
        native.Audio.spectral_states(audio, 2)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_train_esr_leaves_out_synthetic_mutes(tmp_path, monkeypatch):
    import soundfile as sf
    from pathlib import Path
    from paranam.recipes import training_preset
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    monkeypatch.setenv("PARANAM_FAST_CPU_THREADS", "2")
    (tmp_path / "training").mkdir()
    rng = np.random.default_rng(128)
    n = 6346+3*2048+57
    x = rng.normal(0, .1, n).astype("float32")
    sf.write(tmp_path / "x.wav", x, 48000, subtype="FLOAT")
    sf.write(tmp_path / "y.wav", np.tanh(3*x)*.5, 48000, subtype="FLOAT")
    # A near-silent target as the synthetic mute: its ESR would be enormous and swamp the mean, as PyTorch avoids.
    sf.write(tmp_path / "mute.wav", np.full(n, 1e-7, "float32"), 48000, subtype="FLOAT")
    config = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01,
                  hypernet=dict(hidden_sizes=[8], mode="low_rank", rank=2))
    options = training_preset("HyperA2")
    options["ny"] = 2048
    model_config = dict(net=dict(name="HyperA2", config=config), optimizer={"class": "Adam"},
                        loss=dict(mrstft_weight=.0005, training_recipe="a2"))
    template = build_template(model_config, {}, 48000)
    template["parametric_recipe_version"] = 1
    template["native_recipe_version"] = 2
    row = dict(x_path="x.wav", y_path="y.wav", params=dict(Drive=2.5))
    mute = dict(x_path="x.wav", y_path="mute.wav", params=dict(Drive=7.5))
    spec = dict(project=str(tmp_path), model=model_config,
                learning=dict(waveform_loss="dual_file_esr", dual_pre_emphasis=options["dual_pre_emphasis"],
                              trainer=dict(gradient_clip_val=1), synthetic_mute_train_indices=[1]),
                data=dict(train=[row, mute], validation=[row], train_evaluation=[row, mute]),
                preferences=dict(device="fast_cpu", batch_size=2, epochs=1, advanced_training=options))
    job = tmp_path / "job"
    save(job / "spec.json", spec)
    save(job / "fast-cpu-template.json", template)
    run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed"
    from pathlib import Path
    training = read(Path(progress["export"]))["metadata"]["training"]
    for side in ("full", "lite"):
        key = f"train_esr_{side}"
        assert progress[key] is not None
        assert progress[key] == training[key]
    assert progress["best_train_esr"] <= progress["train_esr_full"]
    for row in progress["esr_history"]:  # train evaluation now scores only the real capture, the validation one
        assert row["train_full"] == row["full"] and row["train_lite"] == row["lite"]


def test_vulkan_storage_fallback_really_retries_in_fp32(monkeypatch, capsys):
    from types import SimpleNamespace
    from paranam import fast_cpu_training as native, gpugrad_model
    audio = native.Audio(SimpleNamespace(scales=(.01, .01)), 8192)
    monkeypatch.setattr(gpugrad_model, "available", lambda: True)
    attempts = []

    def pair(*args, half, **kwargs):
        attempts.append(half)
        if half:
            raise RuntimeError("This GPU has no 16-bit storage buffer access")
        return SimpleNamespace(driver="MoltenVK", device="test GPU",
            precision_report=lambda: [dict(width="Full", device="test GPU", storage16=False,
                                           packed16=False, storage16_supported=False, float16_supported=True)])

    monkeypatch.setattr(gpugrad_model, "GpugradPair", pair)
    assert native.attach_training_gpu(audio, 8192, 16, 0., False, required=True, half=True)
    assert attempts == [True, False]
    log = capsys.readouterr().out
    assert "checkbox ON" in log and "FP32 storage and arithmetic" in log
    assert "does not support 16-bit storage" in log


def test_vulkan_precision_report_and_timings_are_native_state(monkeypatch):
    from types import SimpleNamespace
    from paranam.vulkan_model import VulkanPair
    pair = VulkanPair.__new__(VulkanPair)
    pair.active_sides, pair.devices = (0, 1), None
    pair.engines = [SimpleNamespace(device="GPU", precision_flags=7, gpu_ms=lambda: [1., 2.]),
                    SimpleNamespace(device="GPU", precision_flags=15, gpu_ms=lambda: [3., 4.])]
    pair.spectral = [None, SimpleNamespace(gpu_ms=lambda: 5.)]
    lite, full = pair.precision_report()
    assert lite["storage16"] and not lite["packed16"]
    assert full["storage16"] and full["packed16"]
    assert pair.batch_gpu_timings(spectral=True) == {
        "Lite forward": 1., "Lite backward": 2., "Full forward": 3., "Full backward": 4., "Full MRSTFT": 5.}
    pair.engines[1].precision_flags = None
    assert pair.precision_report()[1]["storage16"] is None


def test_trainable_ir_gradient_and_packed_export(monkeypatch):
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    from paranam.trainable_ir import forward, backward
    from nam.train.core import _get_packed_model_config
    from nam.models.wavenet import PackedWaveNet
    from nam.models._from_nam import init_from_nam
    from paranam.native_checkpoint_layout import NativeLayout

    rng = np.random.default_rng(128)
    raw = rng.normal(0, .1, 200).astype(np.float32)
    tail = rng.normal(0, .1, 15).astype(np.float32)
    dx = torch.tensor(raw, requires_grad=True)
    dh = torch.tensor(tail, requires_grad=True)
    expected = torch.nn.functional.conv1d(dx[None, None], torch.cat((dh.flip(-1), torch.ones(1)))[None, None]).flatten()
    error = rng.normal(0, .1, len(expected)).astype(np.float32)
    (expected*torch.from_numpy(error)).sum().backward()
    np.testing.assert_allclose(forward(raw, tail), expected.detach().numpy(), atol=1e-6)
    ndx, ndh = backward(raw, tail, error)
    np.testing.assert_allclose(ndx, dx.grad.numpy(), atol=1e-6)
    np.testing.assert_allclose(ndh, dh.grad.numpy(), atol=1e-6)

    config = _get_packed_model_config()
    config["net"]["config"].update(trainable_ir_taps=16, sample_rate=48000.)
    net = PackedWaveNet.init_from_config(config["net"]["config"])
    assert net.receptive_field == 6347+15
    with torch.no_grad():
        net._ir_tail[0].copy_(torch.from_numpy(tail))
        net._ir_tail[1].copy_(torch.from_numpy(tail)*.5)
    x = torch.linspace(-.2, .2, net.receptive_field+63)[None]
    y = net(x, pad_start=False)
    assert y.shape == (1, 2, 64)
    clone = PackedWaveNet.init_from_config(net._export_config())
    for i in range(2):
        child = net.extract_submodel(i)
        clone.import_submodel(i, child)
        exported = child._get_export_dict()
        assert exported["architecture"] == "Sequential"
        assert exported["config"]["models"][1]["weights"][0] == 1.
        imported = init_from_nam(exported)
        torch.testing.assert_close(imported(x, pad_start=False), y[:, i], atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(clone(x, pad_start=False), y)
    layout = NativeLayout(net)
    arrays = layout.pack({p: p.detach() for p in layout.parameters})
    for i in range(2):
        np.testing.assert_array_equal(arrays[i][-15:], net._ir_tail[i].detach().numpy())
    restored = layout.unpack(arrays)
    for parameter in layout.parameters:
        torch.testing.assert_close(restored[parameter], parameter)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_trainable_ir_native_model_and_export():
    from nam.train.core import _get_packed_model_config
    from nam.models._from_nam import init_from_nam
    from paranam.fast_cpu_training import Audio
    from paranam.trainable_ir import split_nam
    config = _get_packed_model_config()
    config["net"]["config"]["trainable_ir_taps"] = 16
    model = Model(build_template(config, {}, 48000))
    assert model.context == 6346+15
    rng = np.random.default_rng(64)
    frames = 100
    x = rng.normal(0, .1, model.context+frames).astype(np.float32)
    error = rng.normal(0, .1, frames).astype(np.float32)
    audio = Audio(model, frames)
    for i, kernel in enumerate(audio.batch_kernels(1)[0]):
        weights = model.bases[i]
        weights[-15:] = rng.normal(0, .1, 15)
        result = kernel.forward(weights, x)
        gradient = kernel.backward(error)
        assert gradient.shape == weights.shape and np.linalg.norm(gradient[-15:]) > 0
        child = model.export()["config"]["submodels"][i]["model"]
        _, ir = split_nam(child)
        assert ir["weights"][0] == 1.
        exported = init_from_nam(child)
        expected = exported(torch.from_numpy(x)[None], pad_start=False).detach().numpy()[0]
        np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-7)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("fast", [False, True])
def test_mrstft_target_cache_reuse_and_invalidation(fast):
    from paranam.fast_cpu_model import Spectral
    rng = np.random.default_rng(128)
    samples = 2048
    target = rng.normal(0, .1, samples).astype(np.float32)
    state = Spectral(samples, fast)
    for i in range(4):
        pred = rng.normal(0, .1, samples).astype(np.float32)
        if i == 2:
            # Mutate in place (same address, different contents).
            target[:] = rng.normal(0, .1, samples)
        fresh = Spectral(samples, fast)
        a, b = [v.forward(pred, target) for v in (state, fresh)]
        np.testing.assert_array_equal(a, b)
        ga, gb = [np.zeros(samples, np.float32) for _ in range(2)]
        state.backward(np.sqrt(a), state.counts, ga)
        fresh.backward(np.sqrt(b), fresh.counts, gb)
        np.testing.assert_array_equal(ga, gb)


def test_train_esr_due():
    from paranam.fast_cpu_training import train_esr_due
    assert all(train_esr_due(1, e, 20, "validation") for e in range(1, 21))
    assert [e for e in range(1, 18) if train_esr_due(5, e, 17, "validation")] == [1, 5, 10, 15, 17]
    assert not train_esr_due(5, 3, 17, "validation")
    assert train_esr_due(5, 3, 17, "combined") and train_esr_due(5, 3, 17, "tolerance")


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_static_never_evaluates_train_esr(tmp_path, monkeypatch):
    """Static jobs need only training and validation audio, regardless of old ESR cadence."""
    import json
    from pathlib import Path
    import soundfile as sf
    from nam.train.core import _get_packed_model_config
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: torch.linspace(-.2, .2, 128)))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus",
                        lambda: torch.linspace(-.2, .2, 128).numpy())
    histories, exports = [], []
    for every in (1, 100):
        root = tmp_path / str(every)
        (root / "training").mkdir(parents=True)
        rng = np.random.default_rng(128)
        x = rng.normal(0, .1, 6346+2*2048+57).astype("float32")
        sf.write(root / "x.wav", x, 48000, subtype="FLOAT")
        sf.write(root / "y.wav", x*.8, 48000, subtype="FLOAT")
        config = _get_packed_model_config()
        template = build_template(config, {}, 48000, seed=0)
        template["native_recipe_version"] = 2  # as jobs queued by the app: Lite and Full keep their own best
        template["capture_paths"] = {"test": ["y.wav"]}
        row = dict(x_path="x.wav", y_path="y.wav")
        # Compare exact weights and ESR using the same fixed numerical execution.
        # Async validation and non-deterministic native reductions otherwise
        # introduce harmless sub-ULP differences between independent runs.
        spec = dict(project=str(root), model=config, learning=dict(seed=0, trainer=dict(deterministic=True)),
                    static_captures=[dict(id="test", name="Test")],
                    data={key: [row] for key in ("train", "validation")},
                    preferences=dict(device="fast_cpu", batch_size=1, epochs=6,
                                     advanced_training=dict(ny=2048, learning_rate=.001, train_esr_every=every)))
        job = root / "job"
        save(job / "spec.json", spec)
        save(job / "fast-cpu-template.json", template)
        run(job)
        progress = read(job / "progress.json")
        assert progress["status"] == "completed"
        histories.append(progress["esr_history"])
        export = read(Path(progress["export"]))
        export["metadata"].pop("date", None)
        for child in export["config"]["submodels"]:
            child["model"]["metadata"].pop("date", None)
        exports.append(export)
    full, sparse = histories
    for a, b in zip(full, sparse):
        assert (a["full"], a["lite"]) == (b["full"], b["lite"])
        assert "train_full" not in a and "train_lite" not in a
        assert "train_full" not in b and "train_lite" not in b
    assert json.dumps(exports[0]["config"]) == json.dumps(exports[1]["config"])
    for side in ("full", "lite"):
        key = "train_esr_" + side
        assert exports[0]["metadata"]["training"][key] is None
        assert exports[1]["metadata"]["training"][key] is None


def test_train_esr_every_keeps_checkpoints_resumable(tmp_path):
    """Jobs from before the option, and jobs whose interval changes, still match the project."""
    from paranam.workspace import Workspace

    workspace = Workspace.create(tmp_path / "rig", "Rig")
    fingerprint = workspace.fingerprint()
    original = workspace.training_options
    for every in (1, 5):
        workspace.training_options = lambda *a, **k: dict(original(*a, **k), train_esr_every=every)
        assert workspace.fingerprint() == fingerprint
    workspace.training_options = lambda *a, **k: {k_: v for k_, v in original().items() if k_ != "train_esr_every"}
    assert workspace.fingerprint() == fingerprint


@pytest.mark.parametrize("option,key", [
    ("fast_cpu_vulkan_mrstft_residual", "PARANAM_VULKAN_MRSTFT_RESIDUAL"),
    ("fast_cpu_mrstft_residual", "PARANAM_FAST_CPU_MRSTFT_RESIDUAL"),
])
@pytest.mark.parametrize("value,override,expected", [
    (None, None, None),
    (False, None, None),
    (True, None, "1"),
    (True, "0", "0"),
    (False, "1", "1"),
    ("true", None, None),
])
def test_requested_residual_mrstft_environment_restored(monkeypatch, option, key, value, override, expected):
    import os
    from paranam.fast_cpu_training import _requested_residual_mrstft
    options = {} if value is None else {option: value}
    monkeypatch.delenv(key, raising=False)
    if override is not None:
        monkeypatch.setenv(key, override)
    with pytest.raises(RuntimeError, match="training interrupted"):
        with _requested_residual_mrstft(options):
            assert os.environ.get(key) == expected
            raise RuntimeError("training interrupted")
    assert os.environ.get(key) == override


@pytest.mark.parametrize("spec,expected", [
    # Static jobs always train with MSE, whatever the recipe says.
    ({"static_captures": [{}], "learning": {"waveform_loss": "dual_file_esr_level"}}, "0"),
    ({"learning": {"waveform_loss": "dual_file_esr_level"}}, "1"),
    ({"learning": {"waveform_loss": "dual_file_esr"}}, "0"),
    ({"learning": {"waveform_loss": "mse"}}, "0"),
    ({}, "0"),
])
def test_level_loss_scope_matches_waveform_loss(monkeypatch, spec, expected):
    import os
    from paranam.fast_cpu_training import _level_loss_scope
    key = "PARANAM_VULKAN_LEVEL_LOSS"
    monkeypatch.setenv(key, "previous")
    with pytest.raises(RuntimeError, match="training interrupted"):
        with _level_loss_scope(spec):
            assert os.environ[key] == expected
            raise RuntimeError("training interrupted")
    assert os.environ[key] == "previous"


def test_fast_cpu_residual_defaults_preserve_legacy_fingerprint(tmp_path):
    from paranam.workspace import Workspace

    workspace = Workspace.create(tmp_path / "rig", "Rig")
    workspace.preferences["device"] = "fast_cpu"
    advanced = workspace.preferences[f"advanced_{workspace.project.capture_type}"]
    key = "fast_cpu_mrstft_residual"
    advanced.pop(key, None)  # Existing projects have no such setting.
    legacy = workspace.fingerprint()
    assert workspace.training_options()[key] is False
    advanced[key] = False
    assert workspace.fingerprint() == legacy
    advanced[key] = "true"
    assert workspace.training_options()[key] is False
    assert workspace.fingerprint() == legacy
    advanced[key] = True
    assert workspace.fingerprint() != legacy


def test_removed_barrier_option_preserves_legacy_fingerprint(tmp_path):
    from copy import copy
    from paranam.workspace import Workspace
    from paranam.training import _matches_legacy_fingerprint

    workspace = Workspace.create(tmp_path / "rig", "Rig")
    workspace.preferences["device"] = "vulkan"
    advanced = workspace.preferences[f"advanced_{workspace.project.capture_type}"]
    advanced["fast_cpu_vulkan_defer_wgrad"] = False
    current = workspace.fingerprint()
    advanced["fast_cpu_vulkan_defer_wgrad"] = True
    assert workspace.fingerprint() == current
    assert "fast_cpu_vulkan_defer_wgrad" not in workspace.training_options()
    legacy = copy(workspace)
    legacy.training_options = lambda kind=None: dict(
        workspace.training_options(kind), fast_cpu_vulkan_defer_wgrad=True)
    spec = dict(fingerprint=legacy.fingerprint(),
                preferences=dict(advanced_training=legacy.training_options()))
    assert spec["fingerprint"] != current
    assert _matches_legacy_fingerprint(workspace, spec)


@pytest.mark.parametrize("value, override", [(False, None), (True, None), (True, "0"), (False, "1")])
def test_double_buffer_environment_is_reserved_for_explicit_overrides(monkeypatch, value, override):
    import os
    from paranam.fast_cpu_training import _requested_residual_mrstft
    key = "PARANAM_VULKAN_DOUBLE_BUFFER"
    monkeypatch.delenv(key, raising=False)
    if override is not None:
        monkeypatch.setenv(key, override)
    with _requested_residual_mrstft({"fast_cpu_vulkan_double_buffer": value}):
        assert os.environ.get(key) == override
    assert os.environ.get(key) == override


@pytest.mark.parametrize("saved, current", [((False, False), (True, True)),
    ((True, True), (False, False)), ((True, False), (False, True))])
def test_vulkan_runtime_toggles_keep_resume_compatible(tmp_path, saved, current):
    from paranam.workspace import Workspace
    from paranam.training import _matches_legacy_fingerprint
    workspace = Workspace.create(tmp_path / "rig", "Rig")
    workspace.preferences["device"] = "vulkan"
    advanced = workspace.preferences[f"advanced_{workspace.project.capture_type}"]
    keys = ("fast_cpu_vulkan_double_buffer", "fast_cpu_vulkan_async_validation")
    advanced.update(zip(keys, saved))
    canonical = workspace.fingerprint()
    assert workspace.training_options()["fast_cpu_vulkan_double_buffer"] is True
    import copy
    legacy = copy.copy(workspace)
    old_options = dict(workspace.training_options(), **dict(zip(keys, saved)))
    legacy.training_options = lambda kind=None: old_options.copy()
    spec = dict(fingerprint=legacy.fingerprint(legacy_vulkan_runtime=True),
                preferences=dict(advanced_training=old_options))
    advanced.update(zip(keys, current))
    assert workspace.fingerprint() == canonical
    assert _matches_legacy_fingerprint(workspace, spec)
    # A true training change must never be accepted as a runtime-only change.
    advanced["learning_rate"] = workspace.training_options()["learning_rate"] * 2
    assert not _matches_legacy_fingerprint(workspace, spec)


def test_late_selected_train_esr_goes_to_each_widths_epoch():
    from paranam.fast_cpu_training import update_selected_train_esr
    history = [dict(epoch=1, full=.4, lite=.5, train_full=.3, train_lite=.4),
               dict(epoch=2, full=.1, lite=.3),
               dict(epoch=3, full=.2, lite=.1),
               dict(epoch=4, full=.3, lite=.3, train_full=.2, train_lite=.2)]
    selected = dict(epoch=2, epoch_full=2, epoch_lite=3, train_esr_full=.1, train_esr_lite=.15)
    assert update_selected_train_esr(history, selected)
    assert history[1]["train_full"] == .1 and "train_lite" not in history[1]
    assert history[2]["train_lite"] == .15 and "train_full" not in history[2]
    assert history[3]["train_full"] == .2
    assert not update_selected_train_esr(history, selected)

@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("channels", [3, 8, 16])
@pytest.mark.parametrize("activation", ["LeakyReLU", "Fasttanh"])
def test_native_fused_mse_matches_separate_passes(channels, activation):
    rng = np.random.default_rng(42)
    kernel = Kernel(channels, 73, .01, activation)
    w = rng.normal(0, .04, kernel.count).astype(np.float32)
    x = rng.normal(0, .1, 6346+73).astype(np.float32)
    target = rng.normal(0, .1, 73).astype(np.float32)
    factor = 2*.7/73
    reference = kernel.backward((kernel.forward(w, x)-target)*factor)
    np.testing.assert_allclose(kernel.mse(w, x, target, .7), reference, rtol=2e-6, atol=1e-8)
    assert np.isfinite(reference).all()
    assert np.any(reference)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("fast", [False, True])
def test_native_spectral_cache_cross_window_and_eviction(fast):
    from paranam.fast_cpu_model import Spectral, SpectralCache
    rng = np.random.default_rng(43)
    pred = rng.normal(0, .1, (1, 2048)).astype(np.float32)
    target = rng.normal(0, .1, pred.shape).astype(np.float32)
    reference = spectral_gradient(pred, target, native=[Spectral(2048, fast)])
    cache = SpectralCache(1 << 20)
    first, second = [Spectral(2048, fast, cache=cache) for _ in range(2)]
    for state in (first, second):
        np.testing.assert_array_equal(spectral_gradient(pred, target, native=[state]), reference)
    stats = cache.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1 and stats["entries"] == 1
    assert 0 < stats["bytes"] <= 1 << 20
    # Change reused target storage; content equality, not pointer identity, is the key.
    target *= .8
    changed = spectral_gradient(pred, target, native=[Spectral(2048, fast)])
    np.testing.assert_array_equal(spectral_gradient(pred, target, native=[second]), changed)
    assert cache.stats()["misses"] == 2
    # Track the backend independently and evict old windows under a one-entry budget.
    small = SpectralCache(stats["bytes"])
    a, b = Spectral(2048, fast, cache=small), Spectral(2048, not fast, cache=small)
    a.forward(pred[0], target[0])
    b.forward(pred[0], target[0])
    assert small.stats()["entries"] == 1 and small.stats()["hits"] == 0
    assert small.stats()["bytes"] <= stats["bytes"]
    again = Spectral(2048, fast, cache=small)
    np.testing.assert_array_equal(spectral_gradient(pred, target, native=[again]), changed)
    assert small.stats()["misses"] == 3


@pytest.mark.parametrize("frames,taps", [(2049, 257), (8192, 1024), (8193, 4096)])
def test_fft_ir_reuses_transforms_with_correct_adjoint(frames, taps):
    from paranam.trainable_ir import _FFTIR, forward, backward
    rng = np.random.default_rng(42)
    raw = rng.normal(0, .1, frames+taps-1).astype(np.float32)
    tail = rng.normal(0, .01, taps-1).astype(np.float32)
    error = rng.normal(0, .02, frames).astype(np.float32)
    state = _FFTIR(raw, tail)
    np.testing.assert_allclose(state.forward(), forward(raw, tail), rtol=2e-5, atol=2e-7)
    for actual, expected in zip(state.backward(error), backward(raw, tail, error)):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-7)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("fast", [False, True])
def test_native_residual_fft_and_shared_target_cache(fast):
    from paranam.fast_cpu_model import Spectral, SpectralCache
    from paranam.fast_cpu_loss import RESOLUTIONS, hann
    from scipy.fft import rfft
    rng = np.random.default_rng(42)
    target = rng.normal(0, .1, (1, 2048)).astype(np.float32)
    pred = (target + rng.normal(0, .03, target.shape)).astype(np.float32)
    cache = SpectralCache(4 << 20)
    direct = Spectral(2048, fast, -80., cache=cache)
    states = [Spectral(2048, fast, -80., cache=cache, residual=True) for _ in range(2)]
    assert all(state.residual for state in states)
    expected = spectral_gradient(pred, target, native=[direct])
    actual = spectral_gradient(pred, target, native=[states[0]])
    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=2e-6)
    np.testing.assert_array_equal(spectral_gradient(pred, target, native=[states[1]]), actual)
    assert cache.stats()["entries"] == 2  # residual and direct need different cache entries
    assert cache.stats()["hits"] == 1
    np.testing.assert_array_equal(spectral_gradient(target, target, native=[states[0]]), np.zeros_like(target))
    # Near convergence, the error norm must be closer to a float64 FFT.
    pred = (target + rng.normal(0, 1e-8, target.shape)).astype(np.float32)
    goal = []
    for fft, hop, length in RESOLUTIONS:
        def transform(x):
            signal = np.pad(x[0].astype(np.float64), fft//2, mode="reflect")
            return rfft(np.lib.stride_tricks.sliding_window_view(signal, fft)[::hop] * hann(fft, length))
        diff = np.maximum(abs(transform(pred)), 1e-4) - np.maximum(abs(transform(target)), 1e-4)
        goal.append(np.sum(diff**2))
    a = direct.forward(pred[0], target[0])[::2]
    b = states[0].forward(pred[0], target[0])[::2]
    assert np.linalg.norm(b-goal) < np.linalg.norm(a-goal)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("sides", [(0,), (1,), (0,1)])
def test_cpu_mse_scheduling_preserves_window_reduction(sides):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from paranam.fast_cpu_training import Audio
    rng = np.random.default_rng(42)
    frames = 73
    audio = Audio(SimpleNamespace(scales=[.01,.01]), frames)
    audio.active_sides = sides
    weights = [rng.normal(0,.04,Kernel(c,frames,.01).count).astype(np.float32) for c in (3,8)]
    samples = rng.normal(0,.1,(3, frames+6346)).astype(np.float32)
    targets = rng.normal(0,.1,(3,frames)).astype(np.float32)
    ref = [np.mean(side,axis=0) for side in zip(*(audio.window(weights,x,y,True,mse_multiplier=.7)
                                                 for x,y in zip(samples,targets)))]
    with ThreadPoolExecutor(2) as pool:
        result = audio.cpu_mse_gradients(weights,samples,targets,.7,pool)
    for a,b in zip(result,ref):
        np.testing.assert_array_equal(a,b)


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_cpu_contiguous_window_reuse_and_16_channels(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from paranam.fast_cpu_training import Audio
    rng = np.random.default_rng(128)
    frames = 73
    audio = Audio(SimpleNamespace(scales=[.01,.01], channels=(3,16)), frames)
    weights = [rng.normal(0,.015,Kernel(c,frames,.01).count).astype(np.float32) for c in (3,16)]
    capture = rng.normal(0,.1,6346+frames*4).astype(np.float32)
    samples = [capture[i*frames:i*frames+6346+frames] for i in (0,1,2,3)]
    targets = rng.normal(0,.1,(4,frames)).astype(np.float32)
    monkeypatch.setenv("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "0")
    with ThreadPoolExecutor(2) as pool:
        ref = audio.cpu_mse_gradients(weights,samples,targets,.7,pool)
        monkeypatch.setenv("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "1")
        actual = audio.cpu_mse_gradients(weights,samples,targets,.7,pool)
    for a,b in zip(actual,ref):
        assert np.isfinite(a).all()
        assert np.linalg.norm(a-b) <= 5e-5*max(np.linalg.norm(b),1e-12)


def test_vulkan_auto_workers_keep_previous_host_budget(monkeypatch):
    from paranam.fast_cpu_training import effective_native_options
    monkeypatch.setattr("paranam.fast_cpu_training.available_cpu_workers", lambda: 24)
    monkeypatch.setattr("paranam.fast_cpu_training.os.cpu_count", lambda: 48)
    monkeypatch.delenv("PARANAM_FAST_CPU_THREADS", raising=False)
    assert effective_native_options({}, 16, False, vulkan=True)[1] == 8
    assert effective_native_options({}, 16, False)[1] == 16
    assert effective_native_options({"fast_cpu_threads":12},16,False,vulkan=True)[1] == 12
    assert effective_native_options({},16,True,vulkan=True)[1] == 8
    assert effective_native_options({},16,True)[1] == 16
    assert effective_native_options({"fast_cpu_threads":12},16,True,vulkan=True)[1] == 12


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
def test_cpu_joined_context_keeps_original_spectral_windows(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from paranam.fast_cpu_training import Audio, parametric_gradients
    rng = np.random.default_rng(323)
    frames = 1153
    audio = Audio(SimpleNamespace(scales=[.01,.01]), frames)
    audio.active_sides = (0,)
    weights = [rng.normal(0,.015,Kernel(c,frames,.01).count).astype(np.float32) for c in (3,8)]
    capture = rng.normal(0,.1,6346+frames*4).astype(np.float32)
    samples = [capture[i*frames:i*frames+6346+frames] for i in range(4)]
    targets = rng.normal(0,.1,(4,frames)).astype(np.float32)
    settings = dict(waveform_loss="dual_file_esr", dual_raw_weight=1., dual_pre_emphasis=.85)
    energies = (float(np.mean(targets**2)), float(np.mean(np.diff(targets)**2)))
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT", "numpy")
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setenv("PARANAM_FAST_CPU_REUSE_ACTIVATIONS","0")
        expected = parametric_gradients(pool,audio,weights,samples,targets,settings,energies,False,1.,.0005,1.)
        monkeypatch.setenv("PARANAM_FAST_CPU_REUSE_ACTIVATIONS","1")
        actual = parametric_gradients(pool,audio,weights,samples,targets,settings,energies,False,1.,.0005,1.)
    assert len(audio.joined_batch)==2
    assert np.linalg.norm(actual[0]-expected[0]) <= 1e-4*max(np.linalg.norm(expected[0]),1e-12)


@pytest.mark.parametrize("isa", ["avx512","sve","sve2"])
def test_specialized_cpu_library_matches_baseline(monkeypatch, isa):
    from paranam.fast_cpu_model import _isa_supported, native_isa
    monkeypatch.delenv("PARANAM_FAST_CPU_LIBRARY",raising=False)
    monkeypatch.setenv("PARANAM_FAST_CPU_ISA","baseline")
    if not library_path().exists() or not _isa_supported(isa):
        pytest.skip("ISA unavailable on this CPU")
    rng = np.random.default_rng(998)
    frames=257
    baseline=Kernel(8,frames,.01)
    w=rng.normal(0,.02,baseline.count).astype(np.float32)
    x=rng.normal(0,.1,frames+6346).astype(np.float32)
    e=rng.normal(0,.01,frames).astype(np.float32)
    y,g=baseline.forward(w,x),baseline.backward(e)
    monkeypatch.setenv("PARANAM_FAST_CPU_ISA",isa)
    if native_isa()!=isa:
        pytest.skip("ISA-specific native library not built")
    trial=Kernel(8,frames,.01)
    y1,g1=trial.forward(w,x),trial.backward(e)
    for a,b in ((y1,y),(g1,g)):
        assert np.isfinite(a).all()
        assert np.linalg.norm(a-b)<=1e-4*max(np.linalg.norm(b),1e-12)


def test_amx_outer_product_gate_and_numerics(monkeypatch):
    import ctypes
    if not library_path().exists():
        pytest.skip("native Fast CPU library not built")
    lib=ctypes.CDLL(str(library_path().resolve()))
    if not hasattr(lib,"paranam_amx_outer"):
        pytest.skip("AMX not built for this target")
    outer=lib.paranam_amx_outer
    outer.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t,ctypes.c_int,ctypes.c_int]
    outer.restype=ctypes.c_int
    rng=np.random.default_rng(529)
    monkeypatch.setenv("PARANAM_FAST_CPU_AMX","0")
    rows=rng.normal(0,.2,(257,8)).astype(np.float32)
    cols=rng.normal(0,.2,(257,16)).astype(np.float32)
    out=np.full((16,8),.25,np.float32)
    args=(rows.ctypes.data,cols.ctypes.data,out.ctypes.data,257,8,16)
    assert not outer(*args)
    assert (out==.25).all()
    monkeypatch.setenv("PARANAM_FAST_CPU_AMX","1")
    if not outer(*args):
        pytest.skip("CPU/OS AMX unavailable")
    np.testing.assert_allclose(out,.25+cols.T@rows,atol=2e-5,rtol=2e-4)
    rows[0,0]=np.inf
    saved=out.copy()
    assert not outer(*args)
    np.testing.assert_array_equal(out,saved)


def test_cpu_library_resolution_ignores_retired_fast_cpu(tmp_path, monkeypatch):
    from paranam import fast_cpu_model
    legacy = tmp_path / "libparanam_fast_cpu.so"
    cpugrad = tmp_path / "libparanam_cpugrad.so"
    cpugrad.write_bytes(b"cpugrad")
    legacy.write_bytes(b"legacy")
    monkeypatch.setenv("PARANAM_FAST_CPU_LIBRARY", str(legacy))
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(cpugrad))
    assert fast_cpu_model.library_path() == cpugrad
    cpugrad.unlink()
    assert fast_cpu_model.library_path() == cpugrad


def test_checkpoint_payload_exports_initial_pause_checkpoint(tmp_path):
    from nam.train.core import _get_packed_model_config
    from paranam.fast_cpu_training import checkpoint_payload
    template = build_template(_get_packed_model_config(), {}, 48000)
    model = Model(template)
    job = tmp_path / "job"
    job.mkdir()
    save(job / "fast-cpu-template.json", template)
    state = dict(epoch=0, step=0, best=float("inf"), lite_best=float("inf"))
    for i, param in enumerate(model.params):
        state[f"w{i}"] = param
    # Stream, as every production writer does: np.savez(path) appends
    # ".npz" to a path not ending in it, so resume-0.ckpt would never
    # exist and checkpoint_payload would (correctly) return None.
    with open(job / "resume-0.ckpt", "wb") as stream:
        np.savez(stream, **state)
    spec = dict(model=dict(metadata={}),
                static_captures=[dict(id="a", name="Capture 1", metadata={})])
    payload = checkpoint_payload(job, spec, 0)
    assert payload["architecture"] == "SlimmableContainer"
    assert payload["metadata"]["name"] == "Capture 1"
    assert payload["metadata"]["training"]["epoch"] == 0
    assert "validation_esr_full" not in payload["metadata"]["training"]
    for child, original in zip(payload["config"]["submodels"],
                               template["model"]["config"]["submodels"]):
        assert child["model"]["weights"] == original["model"]["weights"]
    # A legacy PyTorch checkpoint is not a native payload.
    (job / "resume-0.ckpt").write_bytes(b"torch checkpoint")
    assert checkpoint_payload(job, spec, 0) is None


def test_old_native_library_cannot_start_training():
    from paranam.gpugrad_model import require_native_training, CpugradUnavailable
    from types import SimpleNamespace
    with pytest.raises(CpugradUnavailable, match="PNAM-Engine"):
        require_native_training(SimpleNamespace(capabilities=lambda: 0))


def test_native_driver_rejects_partial_schedule_before_updates(monkeypatch):
    from paranam import gpugrad_model as gm
    from types import SimpleNamespace
    monkeypatch.setattr(gm, "require_native_training", lambda *args, **kwargs: None)
    native = SimpleNamespace(lib=object(), cpu=True)
    driver = gm.NativeTrainingDriver(native.lib)
    monkeypatch.setattr(driver, "batches", lambda *args, **kwargs: pytest.fail("dispatch was called"))
    with pytest.raises(ValueError, match="Incomplete native training schedule"):
        driver.native_batches(1, 16, 1, None, None, native=native, schedule=[None], rates=[(.01, .01)])


@pytest.mark.parametrize("device",["fast_cpu","vulkan"])
def test_autotune_default_and_resume_compatibility(tmp_path, device):
    from paranam.workspace import Workspace
    workspace=Workspace.create(tmp_path/"rig","Rig")
    workspace.preferences["device"]=device
    advanced=workspace.preferences[f"advanced_{workspace.project.capture_type}"]
    advanced.pop("fast_cpu_autotune",None)
    assert workspace.training_options()["fast_cpu_autotune"] is True
    fingerprint=workspace.fingerprint()
    advanced["fast_cpu_autotune"]=False
    assert workspace.training_options()["fast_cpu_autotune"] is False
    assert workspace.fingerprint()==fingerprint
    advanced["fast_cpu_autotune"]="false"
    assert workspace.training_options()["fast_cpu_autotune"] is True


def test_static_complete_window_worker_matches_separate_phases(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from paranam.fast_cpu_training import Audio, parametric_gradients
    rng = np.random.default_rng(413)
    frames = 1153
    audio = Audio(SimpleNamespace(scales=[.01, .01], static=True), frames)
    audio.active_sides = (0,)
    audio.mrstft_spectral_convergence = False
    weights = [rng.normal(0, .015, Kernel(c, frames, .01).count).astype(np.float32)
               for c in (3, 8)]
    samples = rng.normal(0, .1, (4, 6346+frames)).astype(np.float32)
    targets = rng.normal(0, .1, (4, frames)).astype(np.float32)
    monkeypatch.setenv("PARANAM_FAST_CPU_MRSTFT", "native-audiofft")
    monkeypatch.setenv("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", "0")
    if audio.spectral_states(len(samples)) is None:
        pytest.skip("native MRSTFT unavailable")
    args = (audio, weights, samples, targets, {"waveform_loss": "mse"},
            None, False, .8, .0005, .75)
    with ThreadPoolExecutor(2) as pool:
        audio.deterministic = True
        expected = parametric_gradients(pool, *args)
        audio.deterministic = False
        actual = parametric_gradients(pool, *args)
    assert np.linalg.norm(actual[0]-expected[0]) <= 1e-5*max(np.linalg.norm(expected[0]), 1e-12)
    np.testing.assert_array_equal(actual[1], expected[1])


def test_batch_timing_restores_cumulative_speed_and_eta():
    from paranam.batch_timing import BatchTiming
    timing = BatchTiming()
    timing.record(.1)
    timing.record(.3)
    timing.validation_times.extend([2., 4.])
    resumed = BatchTiming(*timing.snapshot())
    resumed.validation_times.extend(timing.validation_times)
    assert resumed.iterations_per_second == pytest.approx(5.)
    assert resumed.remaining(10, 2) == pytest.approx(8.)
    resumed.record(.2)
    assert resumed.iterations_per_second == pytest.approx(5.)


@pytest.mark.parametrize("strict_native", [False, True])
def test_deterministic_cpu_workers_preserve_weights_and_adam(strict_native):
    from paranam import gpugrad_model as gm, packed_tuning as tuning
    from paranam.fast_cpu_training import Audio
    if not gm.cpu_available():
        pytest.skip("native CPU graph unavailable")
    _, options = tuning.defaults("hyper")
    options["hypernetwork_activation"] = "AdaptiveTanh"
    template = tuning.template("hyper", options)
    frames, batch = 1153, 3
    rng = np.random.default_rng(42)
    x = rng.normal(0, .1, gm.RECEPTIVE_FIELD + batch*frames).astype(np.float32)
    y = rng.normal(0, .1, len(x)).astype(np.float32)
    controls = rng.uniform(-.5, .5, 4).astype(np.float32)
    results = []
    for workers in ((1, 3, 3) if strict_native else (3, 3, 3)):
        model = Model(template, native_storage=True)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
        audio = Audio(model, frames)
        audio.mrstft_backend = "native-audiofft"
        session = gm.NativeHostCpu(audio, model, state, [(x, y, controls)],
            {"waveform_loss": "dual_file_esr", "dual_pre_emphasis": .85},
            [(.01,.02)], [1.], [1.], 1., .0005, set(), batch, workers,
            False, True, deterministic=strict_native)
        try:
            for i, positions in enumerate(((0,frames,2*frames),(frames,0),(2*frames,frames,0)), 1):
                assert session.step([(0,p) for p in positions], i, .001, .0003, .0001, .1, True)
            results.append([p.copy() for p in model.params] + [v.copy() for m in state for v in m])
        finally:
            session.close()
    for repeat in results[1:]:
        for a,b in zip(results[0],repeat):
            assert np.isfinite(a).all()
            np.testing.assert_array_equal(a,b)
