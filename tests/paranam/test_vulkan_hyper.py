"""The Vulkan conditioner prototype against the NumPy HyperBranch (needs the library and a Vulkan device)."""
import numpy as np
import pytest

from paranam import vulkan_model
from paranam.fast_cpu_model import Conditioner, HyperBranch

pytestmark = pytest.mark.skipif(not vulkan_model.available(), reason="Vulkan library not built")


@pytest.mark.parametrize("slope", [0.0, 0.01])
def test_conditioner_matches_numpy(slope):
    from paranam.vulkan_hyper import VulkanHyper

    rng = np.random.default_rng(3)
    # One full target and two low-rank ones (out, rank, rest); some base weights are not targets.
    targets, pos, outputs = [], 5, 0
    for mode, out, rank, rest in (("full", 90, 0, 0), ("low", 8, 4, 8), ("low", 3, 3, 3)):
        numel = out if mode == "full" else out*rest
        targets.append(dict(mode=mode, export_offset=pos, numel=numel, out_features=out, rank=rank, rest_features=rest))
        pos += numel + 2
        outputs += numel if mode == "full" else rank*(out + rest)
    shapes = [(32, 9), (32,), (32, 32), (32,), (outputs, 32), (outputs,)]
    size = sum(int(np.prod(s)) for s in shapes)
    state = rng.normal(0, .3, size + outputs).astype(np.float32)
    branch = HyperBranch(rng.normal(0, .3, pos).astype(np.float32), Conditioner(state, shapes, slope), targets)
    gpu = VulkanHyper(branch)
    for step in range(2):
        controls = rng.uniform(0, 1, 9).astype(np.float32)
        gradient = rng.normal(0, 1, pos).astype(np.float32)
        weights = branch.forward(controls)
        expected = branch.backward(gradient)
        np.testing.assert_allclose(gpu.forward(controls), weights, rtol=0, atol=1e-5)
        got = gpu.backward(gradient)
        assert [g.shape for g in got] == [e.shape for e in expected]
        for g, e in zip(got, expected):
            np.testing.assert_allclose(g, e, rtol=0, atol=2e-5*max(1., np.abs(e).max()))
        for p in branch.net.params:  # new parameters reach the device
            p += .01
        gpu.update()
