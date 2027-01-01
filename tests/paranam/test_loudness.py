"""Loudness must describe the actual exported branch, not its sibling."""
import copy
import math

import pytest
import torch

from nam.models._from_nam import init_from_nam
from nam.models.parametric import HyperA2, FiLMA2, export_parametric
from nam.train.core import _get_packed_model_config
from paranam.a2_flavors import select_export
from paranam.export_metadata import finalize_native_export
from paranam.fast_cpu_prepare import build_template


@pytest.fixture
def short_probe(monkeypatch):
    # The upstream tests exercise the real 84k-sample stimulus separately.
    # A shorter non-silent probe keeps these export roundtrips inexpensive.
    x = torch.linspace(-.2, .2, 7 * 128)
    monkeypatch.setattr("nam.models.base._Base._metadata_loudness_x",
                        classmethod(lambda cls: x))
    monkeypatch.setattr("paranam.native_export_metrics.reference_stimulus", lambda: x.numpy())


def test_select_export_keeps_selected_static_loudness():
    payload = dict(architecture="SlimmableContainer", weights=[],
        metadata=dict(loudness=-8., gain=.9, name="model"),
        config=dict(submodels=[
            dict(max_value=.5, model=dict(architecture="WaveNet", config={},
                weights=[], metadata=dict(loudness=-31., gain=.2))),
            dict(max_value=1., model=dict(architecture="WaveNet", config={},
                weights=[], metadata=dict(loudness=-8., gain=.9))),
        ]))
    lite = select_export(payload, "lite")
    assert lite["metadata"]["loudness"] == -31.
    assert lite["metadata"]["gain"] == .2
    assert lite["metadata"]["name"] == "model"
    assert payload["metadata"]["loudness"] == -8.


@pytest.mark.parametrize("flavor", ["lite", "full", "packed"])
@pytest.mark.parametrize("activation,ir_taps", [("LeakyReLU", 0), ("Fasttanh", 0), ("LeakyReLU", 3)])
def test_native_static_metadata_matches_final_weights(short_probe, flavor, activation, ir_taps):
    config = _get_packed_model_config()
    from nam._a2_options import set_acoustic_activation
    for child in config["net"]["config"]["submodels"]:
        set_acoustic_activation(child["config"], activation)
    config["net"]["config"]["trainable_ir_taps"] = ir_taps
    payload = build_template(config, {}, 48000, seed=3)["model"]
    # Deliberately separate branch levels; a wrong root-to-child merge must fail.
    for index, entry in enumerate(payload["config"]["submodels"]):
        from paranam.trainable_ir import split_nam
        model, ir = split_nam(entry["model"])
        if ir is not None:
            ir["weights"][1:] = [.1, -.02]
        scale = .01 if index == 0 else .2
        model["config"]["head_scale"] = model["weights"][-1] = scale
    spec = dict(static_captures=[dict(name="test")], model=config,
                preferences=dict(advanced_training=dict(a2_flavor=flavor)))
    result = finalize_native_export(payload, spec)
    models = ([e["model"] for e in result["config"]["submodels"]]
              if flavor == "packed" else [result])
    with torch.no_grad():
        for model in models:
            net = init_from_nam(model).eval()
            assert model["metadata"]["loudness"] == pytest.approx(net._metadata_loudness(), abs=1e-4)
            assert model["metadata"]["gain"] == pytest.approx(net._metadata_gain(), abs=1e-5)
    assert result["metadata"]["loudness"] == models[-1]["metadata"]["loudness"]
    assert result["metadata"]["gain"] == models[-1]["metadata"]["gain"]
    assert len(payload["config"]["submodels"]) == 2


@pytest.mark.parametrize("conditioning", [None, "linear", "neural"])
def test_parametric_branch_loudness_roundtrip_and_scale(short_probe, conditioning, tmp_path):
    import json
    config = dict(sample_rate=48000, params=[dict(name="Drive", min=0, max=10, default=5)])
    cls = HyperA2 if conditioning is None else FiLMA2
    if conditioning:
        config["conditioning"] = conditioning
    net = cls.init_from_config(config).eval()
    net.set_size("lite")
    original_size = net.size
    with torch.no_grad():
        expected = {}
        for size in net.sizes:
            with net.using_size(size):
                expected[size] = net._metadata_loudness()
        export_parametric(net, tmp_path, output_scale=2., basename="scaled")
    assert net.size == original_size
    payload = json.loads((tmp_path / "scaled.pnam").read_text())
    for entry in payload["config"]["submodels"]:
        assert entry["metadata"]["loudness"] == pytest.approx(expected[entry["name"]] - 20*math.log10(2), abs=1e-4)
    assert payload["metadata"]["loudness"] == payload["config"]["submodels"][-1]["metadata"]["loudness"]
    restored = init_from_nam(payload).eval()
    with torch.no_grad():
        for entry in payload["config"]["submodels"]:
            with restored.using_size(entry["name"]):
                assert entry["metadata"]["loudness"] == pytest.approx(restored._metadata_loudness(), abs=1e-4)
