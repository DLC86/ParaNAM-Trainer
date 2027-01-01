"""Adapter for the native canonical A2 initialization recipes.

The legacy constructor is kept separately for transitional cloud-only
installations without a local PNAM-Engine.
"""
import ctypes
import json
import operator

import numpy as np


def static_template(model, metadata, sample_rate, seed, library):
    """Freeze the A2 v1 native initializer output; no Torch tensor is created."""
    from nam._a2_options import acoustic_activation
    from .trainable_ir import validate_taps, wrap_nam

    config = model["net"]["config"]
    activation = acoustic_activation(config["submodels"][0]["config"])
    taps = validate_taps(config.get("trainable_ir_taps", 0))
    seed = operator.index(seed)
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Initialization seed is outside the uint64 range")
    tail = max(0, taps-1)
    weights = [np.empty(n+tail, np.float32) for n in (1870, 12145)]
    spans = [(ctypes.c_size_t*3)() for _ in weights]
    library.check(library.symbols["pnam_a2_initialize_packed_v1"](
        seed & ((1 << 64)-1), taps, weights[0], weights[0].size,
        weights[1], weights[1].size, spans[0], spans[1]), "static A2 initialization")
    children = []
    for i, (channels, count) in enumerate(((3,1870), (8,12145))):
        raw = library.symbols["pnam_a2_initial_config_v1"](
            channels, int(activation == "Fasttanh"))
        if raw is None:
            library.fail("static A2 export config")
        wave = dict(version="0.7.0", architecture="WaveNet", metadata=dict(metadata),
                    sample_rate=sample_rate, config=json.loads(raw),
                    weights=[*weights[i][:count].tolist(), float(np.float32(.01))])
        if taps:
            wave = wrap_nam(wave, weights[i][count:])
        children.append(dict(max_value=(i+1)/2, model=wave))
    return dict(model=dict(version="0.7.0", sample_rate=sample_rate,
                           metadata=dict(metadata), weights=[],
                           architecture="SlimmableContainer", config=dict(submodels=children)),
                shapes=[], layout=[],
                inactive_adam_spans=[[[a,b],[b,c]] for a,b,c in spans],
                inactive_adam_count=2, initialization_version="packed-a2-native-v1")


def available_library(*, hyper=False, film=False):
    from . import gpugrad_model as gpu
    if not gpu.available():
        return None
    try:
        lib = gpu._library()
    except gpu.CpugradUnavailable:
        return None
    names = (("pnam_a2_initialize_film_v1", "pnam_a2_hyper_layout_v1") if film else
             ("pnam_a2_initialize_hyper_v2", "pnam_a2_hyper_layout_v1") if hyper else
             ("pnam_a2_initialize_packed_v1",))
    if all(lib.has(name) for name in (*names, "pnam_a2_initial_config_v1")):
        return lib
    return None


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 2147483647:
        raise ValueError(f"{name} must be a positive int32")
    return value


def _hyper_targets(layout, selector, mode, rank):
    """Resolve the existing selector semantics against the Engine's named layout."""
    keys = ("include_names", "exclude_names", "include_suffixes", "exclude_suffixes")
    if selector is None:
        selector = {}
    if set(selector) - set(keys):
        raise ValueError("Unexpected HyperA2 selector key")
    normalized = {}
    for key in keys:
        values = selector.get(key)
        if values is None:
            continue
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{key} must be a sequence")
        if values:
            normalized[key] = [str(x) for x in values]
    inc, exc, ins, exs = (normalized.get(key, []) for key in keys)
    names = {t["name"] for t in layout}
    if (set(inc) | set(exc)) - names:
        raise ValueError("HyperA2 selector references unknown parameter names")
    delta, triples = [], []
    output = 0
    for t in layout:
        name, shape = t["name"], t["shape"]
        if (inc or ins) and name not in inc and not any(name.endswith(v) for v in ins):
            continue
        if name in exc or any(name.endswith(v) for v in exs):
            continue
        a, b = shape[0], int(np.prod(shape[1:], dtype=np.int64))
        r = min(rank, a, b) if mode == "low_rank" and a > 1 and b > 1 else 0
        target = dict(name=name, mode="low_rank" if r else "full",
                      numel=a*b, export_offset=t["export_offset"])
        if r:
            target.update(rank=r, out_features=a, rest_features=b)
        delta.append(target)
        triples.extend((a, b, r))
        output += r*(a+b) if r else a*b
    if not delta:
        raise ValueError("Hypernetwork must target at least one parameter tensor")
    return delta, triples, output, normalized


def hyper_template(model, metadata, sample_rate, seed, library):
    """Build the frozen two-slot HyperA2 schema using the native initializer."""
    from copy import deepcopy
    from nam._a2_options import a2_activation
    from nam._hyper_activations import INITIAL_COEFFICIENTS, LEARNABLE_ACTIVATIONS
    from nam.models.parametric._spec import ParamSpec
    from .fast_cpu_model import hidden_slope

    config = deepcopy(model["net"]["config"])
    config.pop("sizes", None)
    config.pop("size", None)
    config.pop("sample_rate", None)
    params = [ParamSpec.from_dict(p) for p in config.pop("params")]
    if not params or len({p.name for p in params}) != len(params):
        raise ValueError("HyperA2 requires unique parameter definitions")
    input_dim = _positive_int(sum(p.num_inputs for p in params), "input_dim")
    params = [p.to_dict() for p in params]
    raw = config.pop("hypernet", {})
    activation = a2_activation(config.pop("activation", "LeakyReLU"))
    scale = config.pop("head_scale", .01)
    exported = config.pop("submodels", None)
    if config or set(raw) - {"hidden_sizes", "activation", "mode", "rank", "selector"}:
        raise ValueError("Unexpected HyperA2 initialization configuration")
    mode = raw.get("mode", "low_rank")
    if mode not in ("full", "low_rank"):
        raise ValueError("Invalid HyperA2 mode")
    rank = _positive_int(raw.get("rank", 2), "rank") if mode == "low_rank" else 0
    hidden = [_positive_int(x, "hidden_size") for x in raw.get("hidden_sizes", [])]
    act = raw.get("activation", "ReLU")
    hidden_slope(act)
    act_name = act.get("name") if isinstance(act, dict) else act
    coefficients = INITIAL_COEFFICIENTS[LEARNABLE_ACTIVATIONS.index(act_name)] if act_name in LEARNABLE_ACTIVATIONS else ()
    selector = raw.get("selector", {"exclude_suffixes": ["_conv.weight"]})
    hyper = dict(hidden_sizes=hidden, activation=act, mode=mode)
    if mode == "low_rank":
        hyper["rank"] = rank
    seed = operator.index(seed)
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Initialization seed is outside the uint64 range")
    seed &= (1 << 64)-1
    hidden_arr = np.asarray(hidden, np.int32)
    coeff_arr = np.asarray(coefficients, np.float32)
    weights, children, all_shapes = [], [], []
    cursor = ctypes.c_uint64()
    for size, channels, base_count in (("lite", 3, 1870), ("full", 8, 12145)):
        layout = library.symbols["pnam_a2_hyper_layout_v1"](channels)
        wave = library.symbols["pnam_a2_initial_config_v1"](channels, int(activation == "Fasttanh"))
        if layout is None or wave is None:
            library.fail("HyperA2 configuration")
        wave = json.loads(wave)
        wave["head_scale"] = scale
        delta, triples, output, normalized = _hyper_targets(json.loads(layout), selector, mode, rank)
        if selector is not None:
            hyper["selector"] = normalized
        shapes = []
        fan = input_dim
        for width in hidden:
            shapes.extend(([width, fan], [width]))
            if coefficients:
                shapes.append([len(coefficients)])
            fan = width
        shapes.extend(([output, fan], [output]))
        count = base_count + sum(int(np.prod(shape, dtype=np.int64)) for shape in shapes) + output
        values = np.empty(count, np.float32)
        target_arr = np.asarray(triples, np.int32)
        library.check(library.symbols["pnam_a2_initialize_hyper_v2"](
            seed, cursor.value, channels, input_dim, hidden_arr, hidden_arr.size,
            coeff_arr, coeff_arr.size, target_arr, len(delta), values, values.size,
            ctypes.byref(cursor)), "HyperA2 initialization")
        wave.update(hypernet={**hyper, "delta_map": delta}, params=deepcopy(params))
        children.append(dict(name=size, max_value=.5 if size == "lite" else 1.,
                             architecture="HyperWaveNet", config=wave,
                             weight_offset=len(weights), weight_count=count+1,
                             base_weight_count=base_count+1))
        weights.extend(values[:base_count].tolist())
        weights.append(float(np.float32(scale)))
        weights.extend(values[base_count:].tolist())
        all_shapes.append(shapes)
    if exported is not None and [{k:v for k,v in c.items() if k != "metadata"} for c in exported] != children:
        raise ValueError("HyperA2 submodel layout does not match its configuration")
    root = dict(size="full", head_scale=scale, hypernet=hyper, submodels=children, params=params)
    if activation != "LeakyReLU":
        root["activation"] = activation
    return dict(model=dict(version="1.0.0", sample_rate=sample_rate, metadata=dict(metadata),
                           architecture="ParametricSlimmableContainer", config=root, weights=weights),
                shapes=all_shapes, layout=[], initialization_version="hyper-a2-torch-cpu-v2")


def film_template(model, metadata, sample_rate, seed, library):
    """Freeze FiLMA2's shared Full parameters and the exact Lite prefix."""
    from copy import deepcopy
    from nam._a2_options import a2_activation
    from nam._hyper_activations import INITIAL_COEFFICIENTS, LEARNABLE_ACTIVATIONS, resolve_activation
    from nam.models.parametric._spec import ParamSpec

    config = deepcopy(model["net"]["config"])
    for key in ("sizes", "size", "sample_rate"):
        config.pop(key, None)
    specs = [ParamSpec.from_dict(p) for p in config.pop("params")]
    if not specs or len({p.name for p in specs}) != len(specs):
        raise ValueError("FiLMA2 requires unique parameter definitions")
    input_dim = _positive_int(sum(p.num_inputs for p in specs), "input_dim")
    params = [p.to_dict() for p in specs]
    conditioning = config.pop("conditioning", "neural")
    if conditioning not in ("linear", "neural"):
        raise ValueError("Invalid FiLMA2 conditioning")
    neural = conditioning == "neural"
    hidden = config.pop("conditioner_activation", "ReLU")
    act = resolve_activation(hidden, "ReLU") if neural else "ReLU"
    activation = a2_activation(config.pop("activation", "LeakyReLU"))
    scale = config.pop("head_scale", .01)
    exported = config.pop("submodels", None)
    if config:
        raise ValueError("Unexpected FiLMA2 initialization configuration")
    seed = operator.index(seed)
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Initialization seed is outside the uint64 range")
    coeff = np.asarray(INITIAL_COEFFICIENTS[LEARNABLE_ACTIVATIONS.index(act)]
                       if act in LEARNABLE_ACTIVATIONS else (), np.float32)

    raw = library.symbols["pnam_a2_hyper_layout_v1"](8)
    if raw is None:
        library.fail("FiLMA2 parameter layout")
    tensors = json.loads(raw)
    layout = [(t["name"], t["shape"]) for t in tensors]
    fan = 16 if neural else input_dim
    shapes = ([[16, input_dim], [16]] if neural else [])
    if coeff.size:
        shapes.append([coeff.size])
    width = 23*8*2
    shapes.extend(([width, fan], [width]))
    base_count = 12145
    hidden_count = sum(int(np.prod(shape, dtype=np.int64)) for shape in shapes[:-2])
    count = base_count + hidden_count + width*(fan+2)
    values = np.empty(count, np.float32)
    library.check(library.symbols["pnam_a2_initialize_film_v1"](
        seed & ((1 << 64)-1), input_dim, int(neural), coeff, coeff.size,
        values, values.size), "FiLMA2 initialization")

    full = values[:base_count]
    hidden_values = values[base_count:base_count+hidden_count]
    readout = values[base_count+hidden_count:]
    w = readout[:width*fan].reshape(23, 8, 2, fan)
    b = readout[width*fan:width*(fan+1)].reshape(23, 8, 2)
    anchor = readout[width*(fan+1):].reshape(23, 8, 2)
    children, weights = [], []
    for size, channels, n in (("lite", 3, 1870), ("full", 8, 12145)):
        base = []
        for t in tensors:
            shape, offset = t["shape"], t["export_offset"]
            length = int(np.prod(shape, dtype=np.int64))
            view = full[offset:offset+length].reshape(shape)[:channels]
            if view.ndim == 3:
                view = view[:, :channels]
            base.append(view.ravel())
        base = np.concatenate(base)
        if base.size != n:
            raise ValueError("Invalid FiLMA2 prefix layout")
        wave = library.symbols["pnam_a2_initial_config_v1"](
            channels, int(activation == "Fasttanh"))
        if wave is None:
            library.fail("FiLMA2 configuration")
        wave = json.loads(wave)
        wave["head_scale"] = scale
        film = dict(conditioning=conditioning)
        if act != "ReLU":
            film["activation"] = act
        wave.update(film=film, params=deepcopy(params))
        flat = np.concatenate((base, np.asarray([scale], np.float32), hidden_values,
                               w[:, :channels].ravel(), b[:, :channels].ravel(),
                               anchor[:, :channels].ravel()))
        children.append(dict(name=size, max_value=.5 if size == "lite" else 1.,
                             architecture="FiLMA2", config=wave,
                             weight_offset=len(weights), weight_count=flat.size,
                             base_weight_count=n+1))
        weights.extend(flat.tolist())
    if exported is not None and [{k:v for k,v in c.items() if k != "metadata"} for c in exported] != children:
        raise ValueError("FiLMA2 submodel layout does not match its configuration")
    root = dict(size="full", head_scale=scale, conditioning=conditioning,
                submodels=children, params=params)
    if act != "ReLU":
        root["conditioner_activation"] = act
    if activation != "LeakyReLU":
        root["activation"] = activation
    return dict(model=dict(version="1.0.0", sample_rate=sample_rate, metadata=dict(metadata),
                           architecture="ParametricSlimmableContainer", config=root, weights=weights),
                shapes=[shapes], layout=layout, initialization_version="film-a2-native-v1")
