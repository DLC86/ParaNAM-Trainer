"""Verify the native serialized-weight ABI against the shipping player models."""
import numpy as np
import pytest
import torch
from nam.models.parametric import HyperA2, FiLMA2
from paranam.fast_cpu_model import Kernel, library_path
from paranam.fast_cpu_prepare import build_template
from paranam.fast_cpu_training import Model
from paranam.fast_cpu_training import run, save, read


@pytest.mark.skipif(not library_path().exists(), reason="native Fast CPU library not built")
@pytest.mark.parametrize("kind", ["HyperA2", "linear", "neural"])
def test_native_conditioned_training(kind):
    config = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01)
    if kind != "HyperA2":
        config["conditioning"] = kind
    else:
        config["hypernet"] = dict(hidden_sizes=[8], mode="low_rank", rank=2)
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
    kernels = [Kernel(c, 73, .01) for c in (3, 8)]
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
def test_native_static_worker_resumes_and_exports(tmp_path):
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
    save(job / "command.json", {})
    run(job)
    save(job / "epoch-target.json", dict(epochs=2))
    run(job)
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_epoch"] == 2
    from pathlib import Path
    export = read(Path(progress["export"]))
    assert export["architecture"] == "SlimmableContainer"
    assert export["config"]["submodels"][1]["model"]["metadata"]["name"] == "Test"
