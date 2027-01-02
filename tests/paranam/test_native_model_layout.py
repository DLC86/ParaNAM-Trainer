"""Exact training tensor layout parity for static, HyperA2 and shared FiLMA2."""
import copy
import gc
import json
import weakref
import numpy as np
import pytest
from paranam import gpugrad_model as gm
from paranam.fast_cpu_training import Model
from paranam.native_model_layout import NativeModelLayout


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def fixture_template(library, kind, activation, learned=False, taps=0):
    rng = np.random.default_rng(42)
    def values(n):
        return rng.uniform(-.1, .1, n).astype(np.float32).tolist()
    children, packed, shapes, layout = [], [], [], []
    if kind.startswith("film"):
        raw = library.symbols["pnam_a2_hyper_layout_v1"](8)
        layout = [(t["name"], t["shape"]) for t in json.loads(raw)]
    for width, n in ((3, 1870), (8, 12145)):
        config = json.loads(library.symbols["pnam_a2_initial_config_v1"](width, int(activation == "Fasttanh")))
        config["head_scale"] = .025
        if kind == "static":
            wave = dict(architecture="WaveNet", config=config, weights=values(n)+[.025])
            if taps:
                wave = dict(architecture="Sequential", config=dict(models=[wave,
                    dict(architecture="Linear", config=dict(receptive_field=taps, bias=False),
                         weights=[1.]+values(taps-1))]), weights=[])
            children.append(dict(model=wave))
            continue
        if kind.startswith("hyper"):
            if kind == "hyper-full":
                targets = [dict(mode="full", export_offset=0, numel=2),
                           dict(mode="full", export_offset=3, numel=6)]
                out = 8
                side_shapes = [[out, 2], [out]]
            else:
                targets = [dict(mode="full", export_offset=0, numel=2),
                           dict(mode="low_rank", export_offset=3, numel=6, out_features=2, rank=1, rest_features=3),
                           dict(mode="full", export_offset=10, numel=1),
                           dict(mode="low_rank", export_offset=12, numel=6, out_features=2, rank=1, rest_features=3)]
                out = 13
                side_shapes = [[3, 2], [3]] + ([[2]] if learned else []) + [[out, 3], [out]]
            config["hypernet"] = dict(activation="AdaptiveTanh" if learned else "ReLU", delta_map=targets)
            shapes.append(side_shapes)
        else:
            config["film"] = dict(activation="AdaptiveTanh" if learned else "ReLU")
            out = 23*width*2
            side_shapes = ([[3, 2], [3]] + ([[2]] if learned else []) + [[out, 3], [out]]
                           if kind=="film-neural" else [[out, 2], [out]])
            if width==8:
                shapes.append(side_shapes)
        child_weights = values(n)+[.025]+values(sum(int(np.prod(s)) for s in side_shapes)+out)
        children.append(dict(config=config, weight_offset=len(packed), weight_count=len(child_weights), base_weight_count=n+1))
        packed.extend(child_weights)
    # Preserve arbitrary user/model metadata, calibration and exact static scale.
    if kind == "static":
        for child in children:
            wave = child["model"]
            if taps:
                wave = wave["config"]["models"][0]
            wave["weights"][-1] = .025000000000000003
    return dict(model=dict(metadata={"name":"Test 🎸", "input_level_dbu": -4.25,
                                     "output_level_dbu": 2.375, "custom": {"value": None}},
                           architecture="SlimmableContainer" if kind=="static" else "ParametricSlimmableContainer",
                           config=dict(submodels=children), weights=packed), shapes=shapes, layout=layout)


def test_native_model_layout_parity(library):
    for kind, learned, taps in (("static", False, 0), ("static", False, 16),
                                 ("hyper-full", False, 0), ("hyper", False, 0), ("hyper", True, 0),
                                 ("film-linear", False, 0), ("film-neural", False, 0),
                                 ("film-neural", True, 0)):
        for activation in ("LeakyReLU", "Fasttanh"):
            template = fixture_template(library, kind, activation, learned, taps)
            frozen = copy.deepcopy(template)
            reference, model = Model(template), Model(template, native_storage=True)
            assert (model.channels, model.scales, model.activation, model.context, model.workload) == (
                reference.channels, reference.scales, reference.activation, reference.context, reference.workload)
            assert len(model.groups) == len(reference.groups)
            assert len(model.params) == len(reference.params)
            for x, y in zip(model.params, reference.params):
                assert x.shape == y.shape and x.flags.c_contiguous
                np.testing.assert_array_equal(x, y)
            for group, storage in zip(model.groups, model.group_storage):
                assert storage.size == sum(p.size for p in group)
                address = storage.ctypes.data
                for p in group:
                    assert p.ctypes.data == address
                    address += p.nbytes
            for b, r in zip(model.branches, reference.branches):
                np.testing.assert_array_equal(b.net.anchor, r.net.anchor)
                assert not any(np.shares_memory(b.net.anchor, p) for p in model.params)
            # Compare the native target maps themselves, not just the outputs.
            for b, r in zip(model.branches, reference.branches):
                if model.film:
                    np.testing.assert_array_equal(b.lite, r.lite)
                    for name in ("gamma", "beta"):
                        assert len(getattr(b, name)) == len(getattr(r, name))
                        for (ix, slots), (rix, rslots) in zip(getattr(b, name), getattr(r, name)):
                            np.testing.assert_array_equal(ix, rix)
                            np.testing.assert_array_equal(slots, rslots)
                else:
                    for x, y in zip(b._full, r._full):
                        np.testing.assert_array_equal(x, y)
                    assert len(b._groups) == len(r._groups)
                    for (shape, u, v, e), (rshape, ru, rv, re) in zip(b._groups, r._groups):
                        assert shape == rshape
                        for x, y in zip((u, v, e), (ru, rv, re)):
                            np.testing.assert_array_equal(x, y)
            assert model.export() == reference.export()
            control = np.array([-.3, .7], np.float32)
            predicted, expected = model.forward(control), reference.forward(control)
            for a, b in zip(predicted, expected):
                np.testing.assert_array_equal(a, b)
            gradient = [np.linspace(-.01, .01, len(a), dtype=np.float32) for a in predicted]
            for a, b in zip(model.backward(gradient), reference.backward(gradient)):
                np.testing.assert_array_equal(a, b)
            clone = Model(template, native_layout=model._native_layout.clone())
            model.params[0][0] += 1
            assert clone.params[0][0] == reference.params[0][0]
            reference.params[0][0] += 1
            for i, (a, b) in enumerate(zip(model.params, reference.params)):
                a.flat[-1] += np.float32((i+1)*.01)
                b.flat[-1] += np.float32((i+1)*.01)
            for a, b in zip(model.branches, reference.branches):
                a.net.anchor[-1] += np.float32(.03125)
                b.net.anchor[-1] += np.float32(.03125)
            assert model.export() == reference.export()
            assert template == frozen  # no writes to the original frozen template


def test_native_layout_corruption_and_view_lifetime(library):
    template = fixture_template(library, "hyper", "Fasttanh", True)
    variants = []
    bad = copy.deepcopy(template);bad["model"]["config"]["submodels"][1]["weight_offset"] = 1;variants.append(bad)
    bad = copy.deepcopy(template);bad["shapes"][0][2] = [3];variants.append(bad)
    bad = copy.deepcopy(template);bad["model"]["config"]["submodels"][1]["config"]["layers"][0]["activation"] = "LeakyReLU";variants.append(bad)
    bad = copy.deepcopy(template);bad["model"]["weights"].pop();variants.append(bad)
    bad = copy.deepcopy(template);bad["model"]["config"]["submodels"][0]["config"]["hypernet"]["delta_map"][1]["export_offset"] = 1;variants.append(bad)
    bad = copy.deepcopy(template);bad["model"]["config"]["submodels"][0]["config"]["hypernet"]["delta_map"][1]["rank"] = 100;variants.append(bad)
    bad = copy.deepcopy(template);bad["model"]["config"]["submodels"][0]["config"]["hypernet"]["delta_map"][0]["mode"] = "unknown";variants.append(bad)
    film = fixture_template(library, "film-neural", "Fasttanh", True)
    bad = copy.deepcopy(film);bad["layout"].pop();variants.append(bad)
    for bad in variants:
        with pytest.raises(RuntimeError):
            NativeModelLayout(library, bad)
    native = NativeModelLayout(library, template)
    owner = weakref.ref(native._owner)
    view = native.params[0][0][0]
    del native
    gc.collect()
    assert owner() is not None
    view[:] = 7
    assert np.all(view == 7)
    del view
    gc.collect()
    assert owner() is None
