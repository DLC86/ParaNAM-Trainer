"""
conv1d with a rewritten backward pass, for the small-channel dilated convs of WaveNet/A2.

On ROCm (measured on an RX 7600, gfx1102, ROCm 10.3, HyperA2 Full+Lite packed to 11
channels, batch 16, ~10-14k samples per layer) the weight gradient of these convs costs
6-20 ms per layer in both MIOpen and PyTorch's native kernels, although it is only
~0.3 GFLOP: both reduce poorly along batch x time with so few channels. A HyperA2 step
spent ~440 of its ~490 ms in the backward pass. With this path it takes ~170 ms.

  forward      native conv (MIOpen off: faster at these shapes)
  input grad   native forward conv of the padded gradient with transposed, flipped weights
  weight grad  im2col as a strided view + a batched matmul over time chunks + a sum

The result is the same convolution (float32 rounding aside). Only stride 1, padding 0,
groups 1 are rewritten -- the WaveNet case; anything else goes to `F.conv1d` unchanged.

The fast path is scoped to fitting on an AMD ROCm GPU. The actual input tensor
must also be on a ROCm GPU; validation/inference without gradients and all other
backends use the original convolution.
"""

from functools import partial as _partial

import torch as _torch
import torch.nn.functional as _F
from torch.utils.data import DataLoader as _DataLoader

# PyTorch 2.2 (the macOS Intel bundle) exposes the older CUDA AMP API.
# ROCm also uses the CUDA autocast API, independent of the operating system.
if hasattr(_torch.amp, "custom_fwd"):
    _custom_fwd = _partial(_torch.amp.custom_fwd, device_type="cuda")
    _custom_bwd = _partial(_torch.amp.custom_bwd, device_type="cuda")
else:
    _custom_fwd = _torch.cuda.amp.custom_fwd
    _custom_bwd = _torch.cuda.amp.custom_bwd

_enabled = False

# Time chunks for the weight-gradient matmul: enough independent blocks to fill the GPU,
# each long enough (>=128 samples) to amortize its launch.
_MAX_CHUNKS = 64
_MIN_CHUNK = 128


def set_enabled(enabled: bool) -> None:
    global _enabled
    _enabled = bool(enabled)


def is_enabled() -> bool:
    return _enabled


def _is_amd_gpu(device) -> bool:
    # ROCm intentionally exposes AMD GPUs via the torch.cuda API and "cuda"
    # device type. A HIP build alone is insufficient if training uses the CPU.
    return _torch.version.hip is not None and getattr(device, "type", None) == "cuda"


def resolve_enabled(setting, compile_enabled: bool, device) -> bool:
    """Resolve the opt-in, but never activate on a non-ROCm device."""
    if setting != "auto" and not isinstance(setting, bool):
        raise ValueError(
            f'fast_conv_backward must be true, false or "auto"; got {setting!r}'
        )
    if not _is_amd_gpu(device):
        return False
    return not compile_enabled if setting == "auto" else setting


def _disable_pinned_validation(device, args, kwargs) -> None:
    """Turn off pin_memory on the validation DataLoader of a ROCm GPU fit.

    Lightning copies each batch with non_blocking=True. On ROCm/Windows (RX 7600)
    that copy from pinned memory can still be incomplete when the forward starts:
    the first validation batch after training then reaches the model with the
    wrong input, so one capture scores ESR ~1 and the best checkpoint is picked
    almost at random. Training batches have not shown this and are about 9%
    faster pinned, so their DataLoader is left alone.
    """
    if not _is_amd_gpu(device):
        return
    # Trainer.fit(model, train_dataloaders, val_dataloaders)
    loader = args[2] if len(args) > 2 else kwargs.get("val_dataloaders")
    if isinstance(loader, _DataLoader):
        loader.pin_memory = False


def fit(trainer, learning_config, *args, **kwargs):
    """Run Lightning's fit with the AMD ROCm adjustments scoped to it."""
    device = getattr(getattr(trainer, "strategy", None), "root_device", None)
    _disable_pinned_validation(device, args, kwargs)
    enabled = resolve_enabled(
        learning_config.get("fast_conv_backward", "auto"),
        bool(learning_config.get("torch_compile", {}).get("enabled", False)),
        device,
    )
    previous = is_enabled()
    set_enabled(enabled)
    try:
        return trainer.fit(*args, **kwargs)
    finally:
        set_enabled(previous)


def _native_conv(x, w, b, dilation: int):
    # PyTorch's own kernel rather than MIOpen/cuDNN, chosen per call (a
    # `cudnn.flags` context would break torch.compile graphs).
    return _torch.ops.aten._convolution(
        x, w, b, [1], [0], [dilation], False, [0], 1,
        False, False, False, True,  # benchmark, deterministic, cudnn_enabled, allow_tf32
    )


def _weight_grad(x, g, kernel_size: int, dilation: int):
    """x: (B, C, L) contiguous, g: (B, O, Lo) contiguous -> (O, C, K)."""
    B, C, _ = x.shape
    O, Lo = g.shape[1], g.shape[2]
    K, d = kernel_size, dilation
    if C == 1 and K == 1:
        # One input channel (the condition mixer): a broadcast product and a reduction.
        return (g * x[:, :, :Lo]).sum((0, 2)).view(O, 1, 1)
    chunks = max(1, min(_MAX_CHUNKS, Lo // _MIN_CHUNK))
    n = Lo // chunks
    used = n * chunks
    sb, sc = x.stride(0), x.stride(1)
    # cols[b, s, t, c, k] = x[b, c, s*n + t + k*d]
    cols = x.as_strided((B, chunks, n, C, K), (sb, n, 1, sc, d)).reshape(
        B * chunks, n, C * K
    )
    gs = g[:, :, :used].reshape(B, O, chunks, n).transpose(1, 2).reshape(
        B * chunks, O, n
    )
    out = _torch.bmm(gs, cols).sum(0)
    if used < Lo:
        # as_strided keeps the slice's own storage offset.
        tail = x[:, :, used:].as_strided((B, Lo - used, C, K), (sb, 1, sc, d)).reshape(
            B, Lo - used, C * K
        )
        out = out + _torch.bmm(g[:, :, used:], tail).sum(0)
    return out.view(O, C, K)


def _pointwise(x, weight, bias):
    """1x1 conv as a matmul (or a broadcast product from one input channel)."""
    if weight.shape[1] == 1:
        y = weight[:, 0, 0][None, :, None] * x
    else:
        y = _torch.matmul(weight[:, :, 0], x)
    return y if bias is None else y + bias[None, :, None]


class _Conv1dFastBackward(_torch.autograd.Function):
    # Under mixed precision the backward runs with the forward's autocast state, so
    # the gradient convs and matmuls see consistent dtypes.
    @staticmethod
    @_custom_fwd
    def forward(ctx, x, weight, bias, dilation: int):
        x = x.contiguous()
        ctx.save_for_backward(x, weight)
        ctx.dilation = dilation
        ctx.has_bias = bias is not None
        if weight.shape[2] == 1:
            return _pointwise(x, weight, bias)
        return _native_conv(x, weight, bias, dilation)

    @staticmethod
    @_custom_bwd
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        d = ctx.dilation
        K = weight.shape[2]
        grad = grad.contiguous()
        gx = gw = gb = None
        if ctx.needs_input_grad[0]:
            if K == 1:
                gx = _torch.matmul(weight[:, :, 0].t(), grad)
            else:
                pad = (K - 1) * d
                gx = _native_conv(
                    _F.pad(grad, (pad, pad)), weight.flip(-1).transpose(0, 1), None, d
                )
        if ctx.needs_input_grad[1]:
            gw = _weight_grad(x, grad, K, d)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = grad.sum((0, 2))
        return gx, gw, gb, None


def _single(value):
    if isinstance(value, (tuple, list)):
        return value[0] if len(value) == 1 else None
    return value


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Drop-in for `torch.nn.functional.conv1d`; rewrites the backward when enabled."""
    d = _single(dilation)
    if (
        _enabled
        and _is_amd_gpu(input.device)
        and _torch.is_grad_enabled()
        and (input.requires_grad or weight.requires_grad)
        and input.dim() == 3
        and _single(stride) == 1
        and _single(padding) == 0
        and groups == 1
        and d is not None
        and input.shape[2] > (weight.shape[2] - 1) * d
    ):
        return _Conv1dFastBackward.apply(input, weight, bias, d)
    return _F.conv1d(input, weight, bias, stride, padding, dilation, groups)


def conv1d_fast_backward(input, weight, bias, dilation: int):
    """Direct test/benchmark helper; bypasses the production device guard."""
    return _Conv1dFastBackward.apply(input, weight, bias, dilation)
