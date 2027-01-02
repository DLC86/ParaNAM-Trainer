"""PCG64-compatible native epoch plans, including legacy mutable chunks."""
import copy
import numpy as np
import pytest
from paranam import gpugrad_model as gm
from paranam.training_strategies import mix_batches


@pytest.fixture
def driver():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm.NativeTrainingDriver(gm._library(gm.cpu_library_path()), required=True)


def reference(chunks, seed, batch, drop_last, modern, combinations, synthetic):
    rng = np.random.default_rng(seed)
    batches = []
    for windows in chunks:
        if modern:
            windows = list(windows)
        rng.shuffle(windows)
        end = len(windows)//batch*batch if drop_last else len(windows)
        batches.extend(windows[j:j+batch] for j in range(0, end, batch))
    rng.shuffle(batches)
    return mix_batches(batches, combinations, batch, rng, synthetic)


def test_native_batch_plan_exact(driver):
    for lengths in [(0, 0), (1,), (1, 2, 0, 11), (11, 42, 3, 25, 16, 8), (256, 511, 1024, 33)]:
        chunks = [[(i, 8192*j) for j in range(n)] for i, n in enumerate(lengths)]
        synthetic = {1, 4}
        for seed in (0, 938, 2**32-1, 2**63+4, 2**129+1234):
            for batch in (1, 3, 8, 16):
                for drop_last in (False, True):
                    for combos in sorted({1, min(2, batch), min(4, batch), batch}):
                        old, native = copy.deepcopy(chunks), copy.deepcopy(chunks)
                        for modern in (False, True):
                            for epoch in (0, 1, 5):
                                effective = seed + epoch*1009
                                expected = reference(old, effective, batch, drop_last, modern, combos, synthetic)
                                actual = driver.plan_seeded(native, effective, batch, drop_last, modern, combos, synthetic)
                                assert actual == expected
                                assert native == old


def test_native_batch_plan_resume(driver):
    chunks = [[(i, j*1024) for j in range(n)] for i, n in enumerate((33, 75, 4, 11, 125))]
    pristine = copy.deepcopy(chunks)
    for epoch in range(6):
        actual = driver.plan_seeded(chunks, 938+2+epoch*1009, 8, True, True, 4, {3})
        if epoch == 5:
            assert actual == driver.plan_seeded(pristine, 938+2+epoch*1009, 8, True, True, 4, {3})
        assert chunks == pristine
    with pytest.raises(ValueError):
        driver.plan_seeded(chunks, -1, 8, True, True)
