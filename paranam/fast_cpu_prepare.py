"""Freeze the app's model schema and initial weights when a native job is queued."""
import torch
from copy import deepcopy


def build_template(model, metadata, sample_rate, seed=938):
    from nam.models.parametric import HyperA2, FiLMA2
    from nam.models.wavenet import PackedWaveNet

    config = deepcopy(model["net"]["config"])
    kind = model["net"]["name"]
    # Native state keeps its two-slot checkpoint ABI. The worker evaluates only
    # the selected slot and finalization removes the unused export branch.
    config.pop("sizes", None)
    config["size"] = "full"
    if kind == "PackedWaveNet":
        from nam.train.core import _get_packed_model_config
        config = _get_packed_model_config()["net"]["config"]
    cls = PackedWaveNet if kind == "PackedWaveNet" else (
        FiLMA2 if "conditioning" in config else HyperA2)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        net = cls.init_from_config(config)
        net.sample_rate = sample_rate
        payload = dict(version=net._get_export_version(), sample_rate=sample_rate,
                       metadata=dict(metadata), weights=[])
        shapes = []
        layout = []
        if cls is PackedWaveNet:
            children = []
            for i, threshold in enumerate((0.5, 1.0)):
                sub = net.extract_submodel(i)
                children.append(dict(max_value=threshold, model=dict(
                    version=sub._get_export_version(), architecture="WaveNet",
                    metadata=dict(metadata), sample_rate=sample_rate,
                    config=sub._export_config(), weights=sub._export_weights().tolist())))
            payload.update(architecture="SlimmableContainer", config=dict(submodels=children))
        else:
            payload.update(architecture=net._get_export_architecture(), config=net._export_config(),
                           weights=net._export_weights().tolist())
            if cls is FiLMA2:
                layout = [(k, list(v.shape)) for k, v in net._template.named_parameters()]
                shapes.append([list(v.shape) for v in net._conditioner.parameters()])
            else:
                for size in net.sizes:
                    shapes.append([list(v.shape) for v in net.branch(size)._hypernet.parameters()])
        return dict(model=payload, shapes=shapes, layout=layout)
