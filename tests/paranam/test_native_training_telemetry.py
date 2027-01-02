"""Live native telemetry, legacy history and resumed timing parity."""
import math
import numpy as np
import pytest
from paranam import gpugrad_model as gm
from paranam.batch_timing import BatchTiming
from paranam.native_training_state import TrainingTelemetry


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def test_native_timing_resume_and_blocks(library):
    reference = BatchTiming(2, .4)
    reference.validation_times.extend([2., 4.])
    native = TrainingTelemetry(library, 2, .4, [2., 4., float("nan"), -1.], [])
    assert native.validation_times == [2., 4.]
    assert native.remaining(10, 2) == pytest.approx(8.)
    rng = np.random.default_rng(42)
    for count, elapsed in zip(rng.integers(1, 17, 100), rng.uniform(.01, 3., 100)):
        count = int(count)
        native.record(count, elapsed)
        for _ in range(count):
            reference.record(elapsed/count)
        assert native.snapshot()[0] == reference.snapshot()[0]
        assert native.snapshot()[1] == pytest.approx(reference.snapshot()[1], rel=1e-12)
        assert native.iterations_per_second == pytest.approx(reference.iterations_per_second, rel=1e-12)
        assert native.remaining(100, 4) == pytest.approx(reference.remaining(100, 4), rel=1e-12)
    native.record(2, 0.)
    native.record(1, float("nan"))
    native.record_validation(.5)
    resumed = TrainingTelemetry(library, *native.snapshot(), native.validation_times, [])
    assert resumed.iterations_per_second == native.iterations_per_second
    assert resumed.remaining(100, 4) == native.remaining(100, 4)
    empty = TrainingTelemetry(library, 0, 0., [], [])
    assert empty.iterations_per_second is None and empty.remaining(1) is None


def test_native_history_replay_and_late_widths(library):
    old = [dict(epoch=1, full=.4, lite=.5, train_full=.3, train_lite=.4, extra="retained"),
           dict(epoch=2, full=.1, lite=.3, train_lite=None),
           dict(epoch=4, full=.3, lite=.3, train_full=.2, train_lite=.2)]
    native = TrainingTelemetry(library, 0, 0., [], old)
    assert native.history_snapshot() == (old, .2)
    native.append(3, .2, .1, None, None)
    history, best = native.history_snapshot()
    assert history == old[:2] + [dict(epoch=3, full=.2, lite=.1, mean=(.2+.1)/2)]
    assert best == .3
    selected = dict(epoch=2, epoch_full=2, epoch_lite=3, train_esr_full=.1, train_esr_lite=.15)
    assert native.update_selected(selected)
    assert not native.update_selected(selected)
    history, best = native.history_snapshot()
    assert history[0]["extra"] == "retained"
    assert history[1]["train_full"] == .1 and history[1]["train_lite"] is None
    assert history[2]["train_lite"] == .15 and "train_full" not in history[2]
    assert best == .1
    resumed = TrainingTelemetry(library, 0, 0., [], history)
    assert resumed.history_snapshot() == (history, best)
    assert not resumed.update_selected(dict(epoch=99, train_esr_full=.01))
    for method in ("validation", "combined", "tolerance"):
        for every in (1, 5, 10):
            for epoch in range(1, 18):
                assert native.due(every, epoch, 17, method) == (every <= 1 or method != "validation" or epoch == 1 or epoch >= 17 or epoch % every == 0)
