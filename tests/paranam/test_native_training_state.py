"""Live PNAM-Engine ABI comparisons with the historical scheduler/EMA recipe."""
import numpy as np
import pytest

from paranam import gpugrad_model as gm
from paranam.fast_cpu_loss import rates_for_update
from paranam.native_training_state import rate_plan, restore_adam, uint64, validate_adam
from paranam.training_strategies import WeightAverage, GradientGuard


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def test_native_rate_plan(library):
    configs = [None, dict(class_="ExponentialLR", kwargs={"gamma": .995}),
               dict(class_="StepLR", interval="step", kwargs={"gamma": .95,"step_size":11}),
               dict(class_="IndependentGroupLR", kwargs={
                   "audio":{"interval":"epoch","gamma":.98},
                   "hypernetwork":{"interval":"step","gamma":.997,"step_size":3}})]
    configs = [None if c is None else {"class":c.pop("class_"),**c} for c in configs]
    configs += [{"class":"DurationLR", "kwargs":dict(kind=kind, final=.02, epochs=15,
                  **({"warmup":w} if w is not None else {}))}
                for kind in ("adaptive_exponential","cosine","constant")
                for w in (None,0,3,7.5,50)]
    for config in configs:
        for epoch in (0,1,7,14,25):
            for steps in (1,2,13,100):
                for planned in (1,10,20):
                    base = (.001,.002)
                    start = epoch*steps
                    expected = [rates_for_update(config,base,epoch,start+i,steps,planned)
                                for i in range(steps)]
                    np.testing.assert_allclose(
                        rate_plan(library,config,base,epoch,start,steps,planned),
                        expected, rtol=2e-15, atol=1e-20)


@pytest.mark.parametrize("mode", ["ema","swa"])
def test_native_average_resume(library, mode):
    rng = np.random.default_rng(42)
    a, b = WeightAverage(mode,8), WeightAverage(mode,8,library=library)
    for epoch in range(1,9):
        weights = [rng.normal(size=(8,8)).astype(np.float32), rng.normal(size=16).astype(np.float32)]
        a.update(epoch,weights)
        b.update(epoch,weights)
        if epoch==5:
            restored = WeightAverage(mode,8,library=library)
            restored.restore(b.state(),weights,epoch)
            b = restored
        assert a.count==b.count
        for expected, actual in zip(a.weights,b.weights):
            np.testing.assert_array_equal(expected,actual)


def test_native_adam_resume_validation(library):
    p = np.zeros((2,3), np.float32)
    m, v = p.copy(), p.copy()
    state = {key+"0":np.ones_like(p) for key in "wmv"}
    restore_adam(library,state,[p],[(m,v)])
    np.testing.assert_array_equal(p,state["w0"])
    for bad in (np.ones((1,3),np.float32), np.full((2,3),np.nan,np.float32)):
        with pytest.raises((ValueError,RuntimeError)):
            restore_adam(library,dict(state,w0=bad),[p],[(m,v)])
    np.testing.assert_array_equal(p,state["w0"])
    with pytest.raises(RuntimeError):
        validate_adam(library,[p],[(m,-v)])
    with pytest.raises(ValueError):
        uint64(-1,"step")
    with pytest.raises(ValueError):
        uint64(1.5,"step")
    with pytest.raises(ValueError):
        GradientGuard(True).restore(dict(guard_typical=[np.nan,1.],guard_seen=[1,1]),1)
