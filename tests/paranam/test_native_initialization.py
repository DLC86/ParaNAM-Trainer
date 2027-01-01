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
