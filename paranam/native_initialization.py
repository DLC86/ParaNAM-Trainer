"""Adapter for the native canonical static A2 initialization recipe.

The legacy constructor is kept separately for unmigrated parameterized jobs
and transitional cloud-only installations without a local PNAM-Engine.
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


def available_library():
    from . import gpugrad_model as gpu
    if not gpu.available():
        return None
    try:
        lib = gpu._library()
    except gpu.CpugradUnavailable:
        return None
    if all(lib.has(name) for name in (
            "pnam_a2_initialize_packed_v1", "pnam_a2_initial_config_v1")):
        return lib
    return None
