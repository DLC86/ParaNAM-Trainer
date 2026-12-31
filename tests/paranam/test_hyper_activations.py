"""Fixed hidden activation forward/gradient and serialization contracts."""
import numpy as np
import pytest

from nam._hyper_activations import HIDDEN_ACTIVATIONS
from paranam.fast_cpu_model import Conditioner, hidden_slope


@pytest.mark.parametrize("name", HIDDEN_ACTIVATIONS)
def test_conditioner_gradient(name):
    rng = np.random.default_rng(16)
    shapes = [(4, 2), (4,), (3, 4), (3,), (2, 3), (2,)]
    state = (rng.normal(size=sum(np.prod(s) for s in shapes) + 2) * .4).astype(np.float32)
    controls = np.array([.4, -.7], np.float32)
    grad = np.array([.2, -.8], np.float32)
    net = Conditioner(state, shapes, hidden_slope(name))
    net.forward(controls)
    analytic = np.concatenate([g.ravel() for g in net.backward(grad)])
    for i, expected in enumerate(analytic):
        saved = state[i]
        state[i] = saved + .001
        plus = np.dot(net.forward(controls), grad)
        state[i] = saved - .001
        minus = np.dot(net.forward(controls), grad)
        state[i] = saved
        assert (plus - minus) / .002 == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("name", HIDDEN_ACTIVATIONS)
@pytest.mark.parametrize("sizes", [("lite", "full"), ("lite",), ("full",)])
@pytest.mark.parametrize("film", [False, True])
def test_export_activation(name, sizes, film):
    from nam.models.parametric import HyperA2, FiLMA2
    params = [dict(name="Drive", min=0, max=1, default=.5)]
    config = dict(params=params, sizes=list(sizes), size=sizes[-1])
    if film:
        config.update(conditioning="neural", conditioner_activation=name)
    else:
        config.update(hypernet=dict(hidden_sizes=[16], activation=name))
    cls = FiLMA2 if film else HyperA2
    model = cls.init_from_config(config)
    exported = model._export_config()
    for branch in exported["submodels"]:
        activation = branch["config"]["film"].get("activation", "ReLU") if film else branch["config"]["hypernet"]["activation"]
        assert activation == name
    rebuilt = cls.init_from_config(exported)
    rebuilt.import_weights(model._export_weights())
    np.testing.assert_array_equal(rebuilt._export_weights(), model._export_weights())
