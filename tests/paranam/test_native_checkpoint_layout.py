"""Check the real packed A2 tensor/Adam ABI without requiring a native library."""
import numpy as np
import pytest
import torch

from nam.models.parametric import HyperA2, FiLMA2
from nam.models.wavenet import PackedWaveNet
from nam.train.core import _get_packed_model_config
from paranam.fast_cpu_prepare import build_template
from paranam.fast_cpu_training import Model
from paranam.native_checkpoint_layout import NativeLayout, encode_adam, decode_adam


def make_models(kind):
    if kind == "static":
        config = _get_packed_model_config()
        cls = PackedWaveNet
    else:
        cfg = dict(params=[dict(name="Drive", min=0, max=10, default=5)], head_scale=.01)
        if kind == "HyperA2":
            cfg["hypernet"] = dict(hidden_sizes=[8], mode="low_rank", rank=2)
            cls = HyperA2
        else:
            cfg["conditioning"] = kind
            cls = FiLMA2
        config = dict(net=dict(name=kind, config=cfg))
    template = build_template(config, {}, 48000)
    net = cls.init_from_config(config["net"]["config"])
    native = Model(template)
    if kind == "static":
        for i, child in enumerate(template["model"]["config"]["submodels"]):
            sub = net.extract_submodel(i)
            sub.import_weights(child["model"]["weights"])
            net.import_submodel(i, sub)
    else:
        net.import_weights(native.export()["weights"])
    return net, native, cls, config


@pytest.mark.parametrize("kind", ["static", "HyperA2", "linear", "neural"])
@pytest.mark.parametrize("optimizer_name", ["Adam", "AdamW"])
def test_native_adam_tensor_roundtrip(kind, optimizer_name):
    net, native, cls, config = make_models(kind)
    layout = NativeLayout(net)
    optimizer = getattr(torch.optim, optimizer_name)(net.parameters(), lr=.001, weight_decay=.003)
    initial = encode_adam(net, optimizer)
    assert initial["step"] == 0
    for i, p in enumerate(native.params):
        np.testing.assert_array_equal(initial[f"w{i}"], p)
    generator = torch.Generator().manual_seed(123)
    for _ in range(3):
        for p in net.parameters():
            p.grad = torch.randn(p.shape, generator=generator) * layout.coverage[p]
        optimizer.step()
    encoded = encode_adam(net, optimizer)
    assert encoded["step"] == 3
    for i, p in enumerate(native.params):
        assert encoded[f"w{i}"].shape == p.shape
        p[:] = encoded[f"w{i}"]
    if kind == "static":
        for i, child in enumerate(native.export()["config"]["submodels"]):
            np.testing.assert_array_equal(child["model"]["weights"], net.extract_submodel(i)._export_weights())
    else:
        np.testing.assert_array_equal(native.export()["weights"], net._export_weights())
    restored = cls.init_from_config(config["net"]["config"])
    restored.load_state_dict(net.state_dict())
    other = getattr(torch.optim, optimizer_name)(restored.parameters(), lr=.001, weight_decay=.003)
    decode_adam(restored, other, encoded)
    repeated = encode_adam(restored, other)
    assert repeated["step"] == encoded["step"]
    for key in encoded:
        np.testing.assert_array_equal(encoded[key], repeated[key])
    for p, q in zip(net.parameters(), restored.parameters()):
        assert torch.equal(p, q)
        assert torch.equal(optimizer.state[p]["exp_avg"], other.state[q]["exp_avg"])
        assert torch.equal(optimizer.state[p]["exp_avg_sq"], other.state[q]["exp_avg_sq"])


def test_native_layout_refuses_incompatible_optimizer_and_corrupt_state():
    net, _, _, _ = make_models("HyperA2")
    bad = torch.optim.Adam(net.parameters(), amsgrad=True)
    with pytest.raises(ValueError, match="Optimizer settings"):
        encode_adam(net, bad)
    optimizer = torch.optim.Adam(net.parameters())
    payload = encode_adam(net, optimizer)
    before = [p.detach().clone() for p in net.parameters()]
    payload["v0"][0] = -1
    with pytest.raises(ValueError, match="negative"):
        decode_adam(net, optimizer, payload)
    assert not optimizer.state
    assert all(torch.equal(p, old) for p, old in zip(net.parameters(), before))
