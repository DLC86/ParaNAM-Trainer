"""Lossless tensor/Adam layout adapter for the packed A2 native ABI.

This is deliberately independent of Lightning's fit-loop serialization and
checkpoint selection. A caller must separately migrate those fields before
replacing any durable checkpoint. The native worker does not import torch.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from nam.models.parametric import HyperA2, FiLMA2
from nam.models.wavenet import PackedWaveNet
from nam.models.wavenet._packed_wavenet import _iter_wavenet_convs


@dataclass(frozen=True)
class Piece:
    parameter: torch.nn.Parameter
    index: tuple

    def view(self, value):
        return value[self.index]


def _whole(parameter):
    return Piece(parameter, (slice(None),) * parameter.ndim)


def _audio(core):
    result = []
    for conv in _iter_wavenet_convs(core):
        for parameter in (conv.weight, conv.bias):
            if parameter is not None:
                result.append(_whole(parameter))
    return result


class NativeLayout:
    """One native vector per audio branch and one array per conditioner tensor.

    Packed convolutions store both widths in separate blocks of the same
    PyTorch parameter. FiLMA2, in contrast, shares one full-width tensor and
    its prefix. Never duplicate FiLM Adam moments for the Lite prefix.
    """

    def __init__(self, net):
        if isinstance(net, PackedWaveNet):
            if net.num_submodels != 2:
                raise ValueError("This adapter requires a packed Full/Lite model")
            groups = []
            for side in range(2):
                block = []
                for conv in _iter_wavenet_convs(net._net):
                    out, inp = conv.get_block_slices(side)
                    block.append(Piece(conv.weight, (out, inp, slice(None))))
                    if conv.bias is not None:
                        block.append(Piece(conv.bias, (out,)))
                groups.append([block])
        elif isinstance(net, HyperA2):
            if tuple(net.sizes) != ("lite", "full"):
                raise ValueError("This adapter requires both HyperA2 widths")
            groups = []
            for size in net.sizes:
                branch = net.branch(size)
                groups.append([_audio(branch._template)] +
                              [[_whole(p)] for p in branch._hypernet.parameters()])
        elif isinstance(net, FiLMA2):
            if tuple(net.sizes) != ("lite", "full"):
                raise ValueError("This adapter requires both FiLMA2 widths")
            groups = [[[_whole(p) for p in net._template.parameters()]] +
                      [[_whole(p)] for p in net._conditioner.parameters()]]
        else:
            raise ValueError("Unsupported native checkpoint architecture")
        self.groups = groups
        self.arrays = [pieces for group in groups for pieces in group]
        self.parameters = list(net.parameters())
        self.coverage = {p: torch.zeros_like(p, dtype=torch.bool) for p in self.parameters}
        self.shapes = []
        for group in groups:
            for index, pieces in enumerate(group):
                if not pieces:
                    raise ValueError("Empty native tensor group")
                if index == 0:
                    shape = (sum(piece.view(piece.parameter).numel() for piece in pieces),)
                else:
                    if len(pieces) != 1:
                        raise ValueError("Invalid native conditioner layout")
                    shape = tuple(pieces[0].view(pieces[0].parameter).shape)
                self.shapes.append(shape)
                for piece in pieces:
                    if piece.parameter not in self.coverage:
                        raise ValueError("Native layout contains a foreign parameter")
                    mask = piece.view(self.coverage[piece.parameter])
                    if mask.any():
                        raise ValueError("Native checkpoint layout overlaps parameter slices")
                    mask.fill_(True)
        if isinstance(net, PackedWaveNet):
            masks = {conv.weight: conv._weight_mask.bool()
                     for conv in _iter_wavenet_convs(net._net)}
            for parameter, covered in self.coverage.items():
                expected = masks.get(parameter)
                if expected is None:
                    expected = torch.ones_like(covered)
                if not torch.equal(covered, expected):
                    raise ValueError("Native layout does not cover the packed trainable blocks")
        elif any(not covered.all() for covered in self.coverage.values()):
            raise ValueError("Native layout does not cover every trainable tensor")

    def pack(self, tensors):
        """Map a dictionary keyed by Parameter to native arrays, without casts."""
        if set(tensors) != set(self.parameters):
            raise ValueError("Missing or unexpected parameter in checkpoint")
        for p, value in tensors.items():
            if value.shape != p.shape or value.dtype != torch.float32:
                raise ValueError("Native checkpoints require matching float32 tensors")
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite checkpoint tensor")
            covered = self.coverage[p].to(value.device)
            if torch.count_nonzero(value[~covered]):
                raise ValueError("Cannot discard nonzero off-block checkpoint values")
        return [torch.cat([piece.view(tensors[piece.parameter]).detach().reshape(-1).cpu()
                           for piece in pieces]).reshape(shape).numpy().copy()
                for pieces, shape in zip(self.arrays, self.shapes)]

    def unpack(self, arrays):
        """Map native arrays to complete tensors, zeroing only masked blocks."""
        if len(arrays) != len(self.arrays):
            raise ValueError("Unexpected number of native tensors")
        result = {p: torch.zeros_like(p, memory_format=torch.contiguous_format)
                  for p in self.parameters}
        for array, pieces, shape in zip(arrays, self.arrays, self.shapes):
            array = np.asarray(array)
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Invalid native checkpoint tensor")
            flat = torch.from_numpy(np.ascontiguousarray(array)).flatten()
            offset = 0
            for piece in pieces:
                target = piece.view(result[piece.parameter])
                size = target.numel()
                target.copy_(flat[offset:offset+size].reshape(target.shape))
                offset += size
            if offset != flat.numel():
                raise ValueError("Unused native checkpoint data")
        return result


def _check_optimizer(layout, optimizer):
    if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
        raise ValueError("Native checkpoint migration supports Adam and AdamW")
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    if len(parameters) != len(layout.parameters) or set(parameters) != set(layout.parameters):
        raise ValueError("Optimizer parameter groups do not match model")
    for group in optimizer.param_groups:
        if (tuple(group["betas"]) != (.9, .999) or group["eps"] != 1e-8
                or any(group.get(key) for key in ("amsgrad", "maximize", "differentiable", "capturable", "fused"))):
            raise ValueError("Optimizer settings do not match the native Adam implementation")


def encode_adam(net, optimizer):
    """Produce the native wN/mN/vN payload and successful optimizer step."""
    layout = NativeLayout(net)
    _check_optimizer(layout, optimizer)
    weights = {p: p.detach() for p in layout.parameters}
    moments, variances, steps = {}, {}, set()
    for p in layout.parameters:
        state = optimizer.state.get(p, {})
        if not state:
            steps.add(0)
            moments[p] = torch.zeros_like(p)
            variances[p] = torch.zeros_like(p)
        else:
            if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("Unknown Adam checkpoint fields")
            step = float(state["step"])
            if not math.isfinite(step) or step < 0 or int(step) != step:
                raise ValueError("Invalid Adam step")
            steps.add(int(step))
            moments[p] = state["exp_avg"]
            variances[p] = state["exp_avg_sq"]
    if len(steps) != 1:
        raise ValueError("Native Adam uses one step counter; parameters have different histories")
    payload = {"step": steps.pop()}
    for prefix, tensors in (("w", weights), ("m", moments), ("v", variances)):
        payload.update({f"{prefix}{i}": value for i, value in enumerate(layout.pack(tensors))})
    return payload


@torch.no_grad()
def decode_adam(net, optimizer, payload):
    """Restore exact trainable weights and Adam moments in a torch optimizer.

    Validate all tensors and the common step before mutating anything. Epoch,
    scheduler, fixed model buffers and historical candidate checkpoints are
    the responsibility of the surrounding checkpoint adapter.
    """
    layout = NativeLayout(net)
    _check_optimizer(layout, optimizer)
    step = float(payload["step"])
    if not math.isfinite(step) or step < 0 or int(step) != step:
        raise ValueError("Invalid native Adam step")
    count = len(layout.arrays)
    weights, moments, variances = [
        layout.unpack([payload[f"{prefix}{i}"] for i in range(count)])
        for prefix in ("w", "m", "v")]
    if any((value < 0).any() for value in variances.values()):
        raise ValueError("Invalid negative Adam second moment")
    if step == 0 and any(torch.count_nonzero(v) for v in [*moments.values(), *variances.values()]):
        raise ValueError("Uninitialized Adam has nonzero moments")
    for p in layout.parameters:
        p.copy_(weights[p])
    optimizer.state.clear()
    if step:
        for p in layout.parameters:
            optimizer.state[p] = {"step": torch.tensor(step, dtype=torch.float32),
                                  "exp_avg": moments[p], "exp_avg_sq": variances[p]}
