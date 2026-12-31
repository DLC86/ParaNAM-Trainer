"""Hidden activation forward/gradient and serialization contracts."""
import numpy as np
import pytest

from nam._hyper_activations import HIDDEN_ACTIVATIONS
from paranam.fast_cpu_model import Conditioner, hidden_slope, learned_count


@pytest.mark.parametrize("name", HIDDEN_ACTIVATIONS)
def test_conditioner_gradient(name):
    rng = np.random.default_rng(16)
    shapes = [(4, 2), (4,), (3, 4), (3,), (2, 3), (2,)]
    n = learned_count(hidden_slope(name))
    if n:
        shapes.insert(2, (n,))
        shapes.insert(5, (n,))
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


@pytest.mark.parametrize("name", HIDDEN_ACTIVATIONS)
def test_torch_conditioner_matches_native(name):
    import torch
    from nam.models._activations import get_activation
    from paranam.fast_cpu_model import HyperBranch
    from paranam.gpugrad_model import NativeHostHyper, cpu_available
    from paranam.fast_cpu_model import learned_count
    torch.manual_seed(12)
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), get_activation(name),
                                torch.nn.Linear(4, 3), get_activation(name),
                                torch.nn.Linear(3, 2))
    with torch.no_grad():
        model[0].bias.fill_(-.3)
        model[2].bias.fill_(-.3)
    params = list(model.parameters())
    shapes = [tuple(p.shape) for p in params]
    state = np.concatenate([p.detach().numpy().ravel() for p in params] + [np.zeros(2,np.float32)])
    net = Conditioner(state, shapes, hidden_slope(name))
    x = np.array([-.65,.4],np.float32)
    g = np.array([.5,-.4],np.float32)
    expected = model(torch.tensor(x))
    (expected*torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(net.forward(x), expected.detach().numpy(), atol=2e-6)
    for actual, p in zip(net.backward(g), params):
        np.testing.assert_allclose(actual, p.grad.numpy(), atol=2e-6)
    if cpu_available():
        branch = HyperBranch(np.zeros(2,np.float32), net,
                             [dict(mode="full", export_offset=0, numel=2)])
        native = NativeHostHyper(branch)
        np.testing.assert_allclose(native.forward(x), expected.detach().numpy(), atol=2e-6)
        for actual, p in zip(native.backward(g)[1:], params):
            np.testing.assert_allclose(actual, p.grad.numpy(), atol=2e-6)
    if learned_count(hidden_slope(name)):
        optimizer = torch.optim.Adam(model.parameters(),lr=.01)
        before = model[1].coefficients.detach().clone()
        optimizer.step()
        assert not torch.equal(before,model[1].coefficients)


@pytest.mark.parametrize("name", HIDDEN_ACTIVATIONS[10:])
@pytest.mark.parametrize("film", [False, True])
def test_learned_checkpoint_adam_roundtrip(name, film):
    import torch
    from nam.models.parametric import HyperA2, FiLMA2
    from paranam.native_checkpoint_layout import encode_adam, decode_adam
    cls = FiLMA2 if film else HyperA2
    config = dict(params=[dict(name="Drive", min=0, max=1, default=.5)])
    if film:
        config.update(conditioning="neural", conditioner_activation=name)
    else:
        config.update(hypernet=dict(hidden_sizes=[4, 3], activation=name))
    model = cls.init_from_config(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    # Exercise optimizer state for every tensor, including the coefficients,
    # independent of the zero-initialized conditioner readout.
    for p in model.parameters():
        p.grad = torch.full_like(p, .123)
    optimizer.step()
    payload = encode_adam(model, optimizer)
    restored = cls.init_from_config(config)
    other = torch.optim.Adam(restored.parameters(), lr=.001)
    decode_adam(restored, other, payload)
    again = encode_adam(restored, other)
    assert again.keys() == payload.keys()
    for key in payload:
        np.testing.assert_array_equal(payload[key], again[key])


@pytest.mark.parametrize("recipe,explicit", [("HyperA2", "LeakyReLU"), ("FiLMA2 Neural", "ReLU")])
def test_legacy_default_and_explicit_activation_freeze_identical_models(workspace, monkeypatch, recipe, explicit):
    from paranam import training
    from paranam.workspace import read_json
    from tests.paranam.test_training import ready
    opts = workspace.training_options()
    opts.update(hypernetwork_recipe=recipe, deterministic_training=False, hypernetwork_activation="default")
    workspace.preferences["advanced_parametric"] = opts
    ready(workspace)
    # Match the seed without changing the optimization policy (deterministic OFF).
    monkeypatch.setattr("secrets.randbits", lambda _: 275)
    first = training.make_job(workspace)
    opts["hypernetwork_activation"] = explicit
    second = training.make_job(workspace)
    assert read_json(first/"fast-cpu-template.json") == read_json(second/"fast-cpu-template.json")


def test_packed_benchmark_default_matches_training_activation():
    from paranam import packed_tuning as tuning
    _, options = tuning.defaults("hyper")
    options["hypernetwork_activation"] = "default"
    default = tuning.template("hyper", options)
    options["hypernetwork_activation"] = "LeakyReLU"
    explicit = tuning.template("hyper", options)
    assert default == explicit
    assert all(sub["config"]["hypernet"]["activation"] == "LeakyReLU"
               for sub in default["model"]["config"]["submodels"])


@pytest.mark.parametrize("flavor", ["packed", "full", "lite"])
def test_new_film_preset_freezes_leaky_relu(workspace, flavor):
    from paranam import training
    from paranam.recipes import training_preset
    from paranam.workspace import read_json
    from tests.paranam.test_training import ready

    options = training_preset("FiLMA2 Neural")
    assert options["hypernetwork_activation"] == "LeakyReLU"
    options["a2_flavor"] = flavor
    workspace.preferences["advanced_parametric"] = options
    ready(workspace)
    job = training.make_job(workspace)
    config = read_json(job / "spec.json")["model"]["net"]["config"]
    assert config["conditioner_activation"] == "LeakyReLU"
    model = read_json(job / "fast-cpu-template.json")["model"]
    assert model["config"]["conditioner_activation"] == "LeakyReLU"
    assert all(sub["config"]["film"]["activation"] == "LeakyReLU"
               for sub in model["config"]["submodels"])


def test_film_benchmark_uses_new_default():
    from paranam import packed_tuning as tuning

    _, options = tuning.defaults("film")
    assert options["hypernetwork_activation"] == "LeakyReLU"
    template = tuning.template("film", options)
    assert all(sub["config"]["film"]["activation"] == "LeakyReLU"
               for sub in template["model"]["config"]["submodels"])


@pytest.mark.parametrize("sizes", [("lite", "full"), ("lite",), ("full",)])
def test_legacy_film_configs_still_use_relu(sizes):
    import torch
    from nam.models.parametric import FiLMA2

    config = dict(params=[dict(name="Drive", min=0, max=1, default=.5)],
                  conditioning="neural", sizes=list(sizes), size=sizes[-1])
    model = FiLMA2.init_from_config(config)
    assert isinstance(model._conditioner[1], torch.nn.ReLU)
    exported = model._export_config()
    assert "conditioner_activation" not in exported
    assert all("activation" not in sub["config"]["film"]
               for sub in exported["submodels"])
    restored = FiLMA2.init_from_config(exported)
    restored.import_weights(model._export_weights())
    assert isinstance(restored._conditioner[1], torch.nn.ReLU)
    np.testing.assert_array_equal(restored._export_weights(), model._export_weights())
