from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nam.models import _fast_conv1d


@pytest.fixture
def enabled(monkeypatch):
    # The mathematical test deliberately exercises the GPU path on CPU.
    monkeypatch.setattr(_fast_conv1d, "_is_amd_gpu", lambda device: True)
    _fast_conv1d.set_enabled(True)
    yield
    _fast_conv1d.set_enabled(False)


@pytest.mark.parametrize(
    "B,C,O,L,K,d,bias",
    [
        (2, 11, 11, 3000, 6, 1, True),
        (2, 11, 11, 3000, 6, 239, True),
        (2, 11, 11, 2000, 15, 13, True),
        (2, 11, 11, 1000, 1, 1, True),
        (2, 11, 2, 1000, 16, 1, True),
        (2, 1, 11, 1000, 1, 1, False),
        (3, 4, 5, 257, 3, 7, True),  # leaves a tail after the time chunks
        (1, 3, 3, 40, 6, 7, False),  # shorter than one chunk
    ],
)
def test_matches_conv1d_values_and_gradients(B, C, O, L, K, d, bias):
    torch.manual_seed(0)
    x = torch.randn(B, C, L, dtype=torch.float64)
    w = torch.randn(O, C, K, dtype=torch.float64)
    b = torch.randn(O, dtype=torch.float64) if bias else None
    leaves = [t.clone().requires_grad_() for t in (x, w) + ((b,) if bias else ())]
    expected = F.conv1d(leaves[0], leaves[1], leaves[2] if bias else None, dilation=d)
    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, leaves, grad)

    fast_leaves = [t.clone().requires_grad_() for t in (x, w) + ((b,) if bias else ())]
    actual = _fast_conv1d.conv1d_fast_backward(
        fast_leaves[0], fast_leaves[1], fast_leaves[2] if bias else None, d
    )
    actual_grads = torch.autograd.grad(actual, fast_leaves, grad)

    torch.testing.assert_close(actual, expected)
    for a, e in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, e)


def test_noncontiguous_input_with_storage_offset():
    torch.manual_seed(1)
    base = torch.randn(4, 3, 500, dtype=torch.float64)
    x = base[1:3, :, 7:].clone().transpose(1, 2).contiguous().transpose(1, 2)
    w = torch.randn(3, 3, 4, dtype=torch.float64)
    xr, wr = x.clone().requires_grad_(), w.clone().requires_grad_()
    xf, wf = x.clone().requires_grad_(), w.clone().requires_grad_()
    F.conv1d(xr, wr, dilation=5).square().sum().backward()
    _fast_conv1d.conv1d_fast_backward(xf, wf, None, 5).square().sum().backward()
    torch.testing.assert_close(xf.grad, xr.grad)
    torch.testing.assert_close(wf.grad, wr.grad)


def test_off_by_default_and_falls_back_on_unsupported_arguments(enabled, mocker):
    spy = mocker.spy(_fast_conv1d._Conv1dFastBackward, "apply")
    x = torch.randn(1, 2, 50, requires_grad=True)
    w = torch.randn(2, 2, 3, requires_grad=True)
    _fast_conv1d.conv1d(x, w, padding=1)
    _fast_conv1d.conv1d(x, w, stride=2)
    _fast_conv1d.conv1d(torch.randn(1, 4, 50), torch.randn(4, 2, 3), groups=2)
    with torch.no_grad():
        _fast_conv1d.conv1d(x, w)
    assert spy.call_count == 0
    _fast_conv1d.conv1d(x, w, dilation=(2,))
    assert spy.call_count == 1
    _fast_conv1d.set_enabled(False)
    _fast_conv1d.conv1d(x, w)
    assert spy.call_count == 1


@pytest.mark.parametrize(
    "setting,hip,device,compile_enabled,expected",
    [
        ("auto", "7.0", "cuda", False, True),
        ("auto", "7.0", "cuda", True, False),
        (True, "7.0", "cuda", True, True),
        (False, "7.0", "cuda", False, False),
        ("auto", "7.0", "cpu", False, False),
        (True, "7.0", "cpu", False, False),
        (True, None, "cuda", False, False),
        ("auto", None, "cuda", False, False),
        (True, None, "mps", False, False),
        (True, None, "cpu", False, False),
    ],
)
def test_resolve_enabled(monkeypatch, setting, hip, device, compile_enabled, expected):
    monkeypatch.setattr(torch.version, "hip", hip)
    assert (
        _fast_conv1d.resolve_enabled(setting, compile_enabled, torch.device(device))
        is expected
    )


def test_invalid_setting(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(ValueError, match="fast_conv_backward"):
        _fast_conv1d.resolve_enabled("yes", False, torch.device("cpu"))


@pytest.mark.parametrize("device,expected", [("cuda", True), ("cpu", False)])
@pytest.mark.parametrize("fail", [False, True])
def test_fit_scope(monkeypatch, device, expected, fail):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    _fast_conv1d.set_enabled(False)
    calls = []

    def fit(*args, **kwargs):
        assert _fast_conv1d.is_enabled() is expected
        calls.append((args, kwargs))
        if fail:
            raise RuntimeError("interrupted fit")
        return 42

    trainer = SimpleNamespace(
        strategy=SimpleNamespace(root_device=torch.device(device)), fit=fit
    )
    if fail:
        with pytest.raises(RuntimeError, match="interrupted fit"):
            _fast_conv1d.fit(trainer, {}, "model", "loader", ckpt_path="resume.ckpt")
    else:
        assert (
            _fast_conv1d.fit(trainer, {}, "model", "loader", ckpt_path="resume.ckpt")
            == 42
        )
    assert calls == [(("model", "loader"), {"ckpt_path": "resume.ckpt"})]
    assert not _fast_conv1d.is_enabled()


def test_cpu_fallback_even_if_forced_on(monkeypatch, mocker):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    spy = mocker.spy(_fast_conv1d._Conv1dFastBackward, "apply")
    x = torch.randn(1, 2, 50, requires_grad=True)
    w = torch.randn(2, 2, 3, requires_grad=True)
    _fast_conv1d.set_enabled(True)
    try:
        actual = _fast_conv1d.conv1d(x, w)
        torch.testing.assert_close(actual, F.conv1d(x, w))
        actual.sum().backward()
        assert spy.call_count == 0
    finally:
        _fast_conv1d.set_enabled(False)


@pytest.mark.parametrize("by_keyword", [False, True])
@pytest.mark.parametrize(
    "hip, device, val_pinned",
    [("7.0", "cuda", False), (None, "cuda", True), ("7.0", "cpu", True)],
)
def test_fit_disables_pinned_validation_only_on_rocm_gpu(
    monkeypatch, hip, device, val_pinned, by_keyword
):
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    train, val = (DataLoader([0], pin_memory=True) for _ in range(2))
    seen = []
    trainer = SimpleNamespace(
        strategy=SimpleNamespace(root_device=torch.device(device)),
        fit=lambda *args, **kwargs: seen.append((train.pin_memory, val.pin_memory)),
    )

    if by_keyword:
        _fast_conv1d.fit(trainer, {}, object(), train, val_dataloaders=val)
    else:
        _fast_conv1d.fit(trainer, {}, object(), train, val)

    assert seen == [(True, val_pinned)]
