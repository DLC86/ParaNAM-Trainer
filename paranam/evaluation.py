"""Held-out audio evaluation for captured training control settings."""

from copy import deepcopy

PROTOCOL = "nam-v3-held-out-v1"


def reserve_validation_audio(data):
    """Use the official NAM v3 training split and final nine-second validation.

    Standard and TTS v11 inputs retain this layout. Keep delay, paths and
    controls per capture; validation recordings remain a separate data split.
    """
    evaluation = []
    for entry in data["train"]:
        held_out = deepcopy(entry)
        for row in (entry, held_out):
            for key in ("start", "stop", "start_samples", "stop_samples"):
                row.pop(key, None)
        # Generated chunk rows may reserve an additional silence guard before
        # the nine-second ESR tail. The capture exporter sets their stop.
        stop = entry.get("stop_seconds")
        entry.update(start_seconds=10.0, stop_seconds=-9.4 if stop == -9.4 else -9.0)
        held_out.update(start_seconds=-9.0, stop_seconds=None, ny=None)
        evaluation.append(held_out)
    data["train_evaluation"] = evaluation


def chunk_esr_with_context(row, receptive_field, rate):
    """Include input history while keeping the scored output at the ESR boundary."""
    row = dict(row)
    # The loader crops first, then a negative delay removes samples from the
    # start of the input. Supply those samples in addition to the receptive field.
    preceding = receptive_field - 1 + max(0, -int(row.get("delay") or 0))
    start = int(row.pop("start_seconds") * rate)
    row.update(start_samples=start - preceding, require_input_pre_silence=None)
    return row


class TrainEvaluator:
    """Evaluate frozen end-of-epoch weights; average ESR equally over captures."""

    def __init__(self, data, model_config, net, *, synthetic_indices=(), target_scale=1.0,
                 chunked=False, split="train_evaluation"):
        from nam.data import ConcatDataset, Split, init_dataset

        config = deepcopy(data)
        # Held-out rows match training capture indices. Synthetic mute
        # recordings train the network but have no meaningful ESR denominator.
        excluded = set(synthetic_indices)
        config["validation"] = [
            row for index, row in enumerate(config.pop(split))
            if index not in excluded
        ]
        self.rows = deepcopy(config["validation"])
        if chunked and split == "train_evaluation":
            config["validation"] = [
                chunk_esr_with_context({**config.get("common", {}), **row}, net.receptive_field, 48000)
                for row in config["validation"]
            ]
        for capture in config["validation"]:
            capture["ny"] = None  # One complete validation clip, as in official NAM.
        config.setdefault("common", {})["nx"] = net.receptive_field
        if config.get("type") == "parametric":
            from nam.models.parametric import data_config_from_model

            config = data_config_from_model(config, model_config)
        self.dataset = init_dataset(config, Split.VALIDATION)
        self.target_scale = target_scale
        self.captures = (
            self.dataset.datasets
            if isinstance(self.dataset, ConcatDataset)
            else (self.dataset,)
        )

    def compute(self, net, device, check_action=lambda: None, *, details=None):
        import torch
        from nam.models.losses import esr

        modes = [(module, module.training) for module in net.modules()]
        totals = {"lite": [], "full": []}
        cuda_devices = [device.index or 0] if device.type == "cuda" else []
        try:
            net.eval()
            with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
                for index, capture in enumerate(self.captures):
                    check_action()
                    batch = tuple(t.unsqueeze(0).to(device) for t in capture[0])
                    target = batch[-1]
                    if self.target_scale != 1.0:
                        target = target * self.target_scale
                    predictions = (
                        net.forward_sizes(*batch[:-1], pad_start=False)
                        if hasattr(net, "forward_sizes")
                        else net(*batch[:-1], pad_start=False)
                    )
                    sizes = getattr(net, "sizes", None)
                    if sizes is None:
                        names = getattr(net, "submodel_names", ("lite", "full"))
                        sizes = tuple("lite" if "3" in name or "lite" in name.lower() else "full" for name in names)
                    scores = {}
                    for slot, size in enumerate(sizes):
                        value = esr(predictions[:, slot, :], target).item()
                        totals[size].append(value)
                        scores[size] = value
                    if details is not None:
                        details.append(dict(params=self.rows[index].get("params", {}), **scores))
        finally:
            for module, mode in modes:
                module.training = mode
        result = {size: sum(values) / len(values) for size, values in totals.items() if values}
        if len(result) == 1:
            result = dict.fromkeys(("lite", "full"), next(iter(result.values())))
        return result

    def close(self):
        self.dataset.teardown()


def complete_train_esr(spec, net, scores, *, target_scale=1.0):
    """Measure only missing metrics of the exact selected weights, without training.

    Old snapshots without held-out training-audio rows cannot be measured
    using this protocol; retain their missing values rather than inventing ESR.
    """
    import math
    import torch

    scores = dict(scores)
    missing = [size for size in ("full", "lite")
               if scores.get(size) is None or not math.isfinite(scores[size])]
    if not missing or spec.get("static_captures") or not spec.get("data", {}).get("train_evaluation"):
        return scores
    from .chunk_signals import chunks_enabled

    excluded = set(spec.get("learning", {}).get("synthetic_mute_train_indices", ()))
    if all(i in excluded for i in range(len(spec["data"]["train_evaluation"]))):
        return scores
    evaluator = TrainEvaluator(
        absolute_evaluation_data(spec), spec["model"], net,
        synthetic_indices=spec.get("learning", {}).get("synthetic_mute_train_indices", ()),
        target_scale=target_scale,
        chunked=chunks_enabled(spec.get("preferences", {})),
    )
    try:
        measured = evaluator.compute(net, torch.device("cpu"))
        for size in missing:
            value = measured.get(size)
            if value is not None and math.isfinite(value):
                scores[size] = value
    finally:
        evaluator.close()
    return scores


def absolute_evaluation_data(spec):
    """Export workers needn't share the training process's working directory."""
    from pathlib import Path
    data = deepcopy(spec["data"])
    root = Path(spec.get("project", "."))
    for row in [data.get("common", {})] + [r for key in ("train", "validation", "train_evaluation") for r in data.get(key, [])]:
        for key in ("x_path", "y_path"):
            if row.get(key):
                row[key] = str(root / row[key])
    return data
