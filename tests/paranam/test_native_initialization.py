"""Compare the native static initializer with the original packed constructor."""
import numpy as np
import pytest

from nam._a2_options import set_acoustic_activation
from nam.train.core import _get_packed_model_config
from paranam.fast_cpu_prepare import build_template, _legacy_build_template
from paranam.fast_cpu_training import Model
from paranam.native_initialization import available_library


@pytest.mark.parametrize("activation", ["LeakyReLU", "Fasttanh"])
@pytest.mark.parametrize("taps", [0, 16])
@pytest.mark.parametrize("seed", [938, 123456789])
def test_native_static_template(activation, taps, seed):
    if available_library() is None:
        pytest.skip("PNAM-Engine static initializer not installed")
    config = _get_packed_model_config()
    for c in config["net"]["config"]["submodels"]:
        set_acoustic_activation(c["config"], activation)
    config["net"]["config"]["trainable_ir_taps"] = taps
    native = build_template(config, {"name":"Fixture"}, 48000, seed)
    reference = _legacy_build_template(config, {"name":"Fixture"}, 48000, seed)
    assert native.pop("initialization_version") == "packed-a2-native-v1"
    before, after = Model(reference), Model(native)
    # Exact layout and topology; the arithmetic of uniform sampling can
    # differ by a float32 rounding on different Torch CPU builds.
    for a,b in zip(before.params, after.params):
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-7)
    for model in (reference["model"], native["model"]):
        for c in model["config"]["submodels"]:
            wave = c["model"]
            if taps:
                wave = wave["config"]["models"][0]
            wave["weights"] = []
    assert native == reference
    again = Model(build_template(config, {}, 48000, seed))
    different = Model(build_template(config, {}, 48000, seed+1))
    for a,b,c in zip(after.params, again.params, different.params):
        np.testing.assert_array_equal(a,b)
        assert not np.array_equal(a,c)


from nam._hyper_activations import HIDDEN_ACTIVATIONS


@pytest.mark.parametrize("activation", HIDDEN_ACTIVATIONS)
@pytest.mark.parametrize("mode", ["full", "low_rank"])
def test_native_hyper_template(activation, mode):
    if available_library(hyper=True) is None:
        pytest.skip("PNAM-Engine HyperA2 initializer not installed")
    config = dict(net=dict(name="HyperA2", config=dict(
        params=[dict(name="Drive", min=0, max=10, default=5),
                dict(name="Mode", min=0, max=1, default=1, type="switch", enum_names=["A", "B"])],
        activation="Fasttanh", sizes=["lite"], head_scale=.025,
        hypernet=dict(mode=mode, rank=2, hidden_sizes=[4, 3], activation=activation))))
    native = build_template(config, {}, 48000, 938)
    legacy = _legacy_build_template(config, {}, 48000, 938)
    assert native.pop("initialization_version") == "hyper-a2-torch-cpu-v2"
    before, after = Model(legacy), Model(native)
    assert before.channels == after.channels == (3, 8)
    assert len(before.params) == len(after.params)
    for a,b in zip(before.params, after.params):
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-7)
    for old, branch in zip(before.branches, after.branches):
        # The default selector excludes dilated kernels: each low-rank
        # vector takes the exact scalar/double normal path on every CPU.
        np.testing.assert_array_equal(old.net.anchor, branch.net.anchor)
        assert np.all(branch.net.params[-1] == 0)
        anchor = branch.net.anchor
        if mode == "full":
            assert not np.any(anchor)
        else:
            assert np.any(anchor)
    # Both low-rank anchors have a zero product at initialization.
    for controls in (np.array([.5, 1, 0], np.float32), np.array([-.8,0,1], np.float32)):
        for base, actual in zip(after.bases, after.forward(controls)):
            np.testing.assert_array_equal(base, actual)
    for model in (native["model"], legacy["model"]):
        model["weights"] = []
    assert native == legacy
    repeat = Model(build_template(config, {}, 48000, 938))
    for a,b in zip(after.params, repeat.params):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(after.branches, repeat.branches):
        np.testing.assert_array_equal(a.net.anchor,b.net.anchor)


@pytest.mark.parametrize("selector", [None, {"include_suffixes": ["_conv.weight"]},
                                      {"include_names": ["_layer_arrays.0._head_rechannel.bias"]}])
def test_native_hyper_selector_no_hidden(selector):
    if available_library(hyper=True) is None:
        pytest.skip("PNAM-Engine HyperA2 initializer not installed")
    config = dict(net=dict(name="HyperA2", config=dict(
        params=[dict(name="Drive", min=0, max=10, default=5)],
        hypernet=dict(mode="low_rank", rank=4, selector=selector))))
    native = build_template(config, {}, 48000, 123)
    legacy = _legacy_build_template(config, {}, 48000, 123)
    native.pop("initialization_version")
    a,b=Model(native),Model(legacy)
    for u,v in zip(a.params,b.params):
        np.testing.assert_allclose(u,v,rtol=0,atol=2e-7)
    native["model"]["weights"] = legacy["model"]["weights"] = []
    assert native == legacy


@pytest.mark.parametrize("rank", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("selector", [None, {"include_suffixes": ["_conv.weight"]},
                                      {"exclude_suffixes": ["_conv.weight"]}])
def test_native_hyper_anchor_torch_reference(rank, selector):
    """Cover strided U, contiguous V, tail blocks, cached normals and rank caps."""
    import torch

    if available_library(hyper=True) is None:
        pytest.skip("PNAM-Engine compatible HyperA2 initializer not installed")
    config = dict(net=dict(name="HyperA2", config=dict(
        params=[dict(name="Drive", min=0, max=10, default=5)],
        hypernet=dict(mode="low_rank", rank=rank, selector=selector))))
    native = build_template(config, {}, 48000, 938)
    legacy = _legacy_build_template(config, {}, 48000, 938)
    before, after = Model(legacy), Model(native)
    second = Model(build_template(config, {}, 48000, 123))
    equal = total = 0
    worst = 0.
    for a,b,c in zip(before.branches, after.branches, second.branches):
        expected, actual = a.net.anchor, b.net.anchor
        # The native recipe is independent of the job seed. All layouts
        # and the random stream must agree with the live Torch reference;
        # different CPU vector math implementations may differ by float32 ULPs.
        np.testing.assert_array_equal(actual, c.net.anchor)
        np.testing.assert_array_equal(expected == 0, actual == 0)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-8)
        if selector == {"exclude_suffixes": ["_conv.weight"]} or rank == 1:
            np.testing.assert_array_equal(actual, expected)
        active = expected != 0
        equal += int(np.count_nonzero(actual[active].view(np.uint32) == expected[active].view(np.uint32)))
        total += int(np.count_nonzero(active))
        worst = max(worst, float(np.max(np.abs(actual-expected))))
    print(f"Torch {torch.__version__} {torch.backends.cpu.get_cpu_capability()} "
          f"rank={rank} selector={selector}: {equal}/{total} nonzero anchors bitwise equal, max abs={worst:.9g}")


@pytest.mark.parametrize("activation", [None, *HIDDEN_ACTIVATIONS])
@pytest.mark.parametrize("acoustic", ["LeakyReLU", "Fasttanh"])
def test_native_film_template(activation, acoustic):
    if available_library(film=True) is None:
        pytest.skip("PNAM-Engine FiLMA2 initializer not installed")
    config = dict(net=dict(name="HyperA2", config=dict(
        params=[dict(name="Drive", min=0, max=10, default=5),
                dict(name="Mode", min=0, max=1, default=1, type="switch", enum_names=["A", "B"])],
        activation=acoustic, head_scale=.025, sizes=["lite"],
        conditioning="linear" if activation is None else "neural")))
    if activation is not None:
        config["net"]["config"]["conditioner_activation"] = activation
    native = build_template(config, {"name":"Fixture"}, 48000, 938)
    legacy = _legacy_build_template(config, {"name":"Fixture"}, 48000, 938)
    assert native.pop("initialization_version") == "film-a2-native-v1"
    before, after = Model(legacy), Model(native)
    assert before.film and after.film
    assert before.channels == after.channels == (3, 8)
    assert len(before.params) == len(after.params)
    # Validate the entire serialized payload, including shared Lite prefixes,
    # zero anchor and the legacy neural hidden RNG consumption order.
    np.testing.assert_allclose(native["model"]["weights"], legacy["model"]["weights"], rtol=0, atol=2e-7)
    for a,b in zip(before.params, after.params):
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-7)
    np.testing.assert_array_equal(after.export()["weights"], native["model"]["weights"])
    assert not np.any(after.branches[0].net.anchor)
    for controls in (np.array([.5, 1, 0], np.float32), np.array([-.8,0,1], np.float32)):
        for base, actual in zip(after.bases, after.forward(controls)):
            np.testing.assert_array_equal(base, actual)
    repeat = build_template(config, {"name":"Fixture"}, 48000, 938)
    np.testing.assert_array_equal(repeat["model"]["weights"], native["model"]["weights"])
    for model in (native["model"], legacy["model"]):
        model["weights"] = []
    assert native == legacy
