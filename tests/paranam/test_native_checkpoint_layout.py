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


@pytest.mark.parametrize("optimizer_name", ["Adam", "AdamW"])
def test_static_actual_autograd_preserves_disconnected_adam(optimizer_name):
    from paranam.fast_cpu_training import active_adam_views, optimize
    net, native, cls, config = make_models("static")
    layout = NativeLayout(net)
    assert layout.inactive_parameters
    optimizer = getattr(torch.optim, optimizer_name)(net.parameters(), lr=.001, weight_decay=.003)
    x = torch.linspace(-.1, .1, net.receptive_field + 15).reshape(1, -1)
    net(x, pad_start=False).square().mean().backward()
    assert {p for p in net.parameters() if p.grad is None} == layout.inactive
    optimizer.step()
    encoded = encode_adam(net, optimizer)
    assert encoded["step"] == 1
    assert np.all(encoded["inactive_adam_steps"] == -1)
    moments = []
    for i, p in enumerate(native.params):
        p[:] = encoded[f"w{i}"]
        moments.append((encoded[f"m{i}"].copy(), encoded[f"v{i}"].copy()))
    gradients = layout.pack({p: torch.zeros_like(p) if p.grad is None else p.grad
                             for p in layout.parameters})
    spans = layout.inactive_spans()
    active = active_adam_views(native.params, spans)
    optimize(native.params, gradients, moments, 2, [.001]*len(native.params),
             {"class": optimizer_name, "weight_decay": .003}, None, active_views=active)
    optimizer.step()  # Identical second gradient, including None for the dead residual.
    expected = encode_adam(net, optimizer)
    for i, p in enumerate(native.params):
        np.testing.assert_allclose(p, expected[f"w{i}"], rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(moments[i][0], expected[f"m{i}"], rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(moments[i][1], expected[f"v{i}"], rtol=2e-6, atol=1e-7)
        for start, end in spans[i]:
            np.testing.assert_array_equal(p[start:end], encoded[f"w{i}"][start:end])
    restored = cls.init_from_config(config["net"]["config"])
    other = getattr(torch.optim, optimizer_name)(restored.parameters(), lr=.001, weight_decay=.003)
    decode_adam(restored, other, expected)
    restored_layout = NativeLayout(restored)
    assert all(p not in other.state for p in restored_layout.inactive_parameters)
    assert len(other.state) == len(optimizer.state)


def test_static_legacy_inactive_moments_survive_roundtrip():
    net, _, cls, config = make_models("static")
    layout = NativeLayout(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    for p in net.parameters():
        p.grad = torch.ones_like(p) * layout.coverage[p]
    optimizer.step()
    # Simulate a native-origin checkpoint with an older history for the
    # disconnected residual projection, including its nonzero moments.
    for p in layout.inactive_parameters:
        p.grad = None
    optimizer.step()
    payload = encode_adam(net, optimizer)
    assert payload["step"] == 2
    assert np.all(payload["inactive_adam_steps"] == 1)
    restored = cls.init_from_config(config["net"]["config"])
    other = torch.optim.Adam(restored.parameters(), lr=.001)
    decode_adam(restored, other, payload)
    again = encode_adam(restored, other)
    for key in payload:
        np.testing.assert_array_equal(payload[key], again[key])
