"""Live session clock/selection ABI regression, including overlapping validation."""
import numpy as np
import pytest
from paranam import gpugrad_model as gm
from paranam.native_training_state import TrainingSession, native_selection
from paranam.checkpoint_selection import add_candidate, select_candidate


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


@pytest.mark.parametrize("modern", [False, True])
def test_session_resume_and_async_validation(library, modern):
    s = TrainingSession(library, 4, 17, 19, modern)
    s.begin(4, 5)
    assert s.progress(3, 3, 1) == (19, 22 if modern else 21)
    with pytest.raises(RuntimeError, match="epoch finish"):
        s.finish()
    with pytest.raises(RuntimeError, match="batch progress"):
        s.progress(5, 2, 3)
    step, schedule = s.progress(5, 2, 0)
    assert s.finish() == 5
    s.begin(5, 1)
    newer_step, newer_schedule = s.progress(1, 1, 0)
    with pytest.raises(RuntimeError, match="checkpoint commit"):
        s.commit(5, newer_step, newer_schedule)
    with pytest.raises(RuntimeError, match="epoch finish"):
        s.finish()
    s.commit(5, step, schedule)
    assert s.finish() == 6
    assert s.clocks.committed_epoch == 5
    s.commit(6, newer_step, newer_schedule)
    # Resume in a fresh process from the saved epoch/Adam/schedule triple.
    resumed = TrainingSession(library, 6, newer_step, newer_schedule, modern)
    resumed.begin(6, 2)
    assert resumed.progress(2, 2, 2) == (newer_step, newer_schedule + (2 if modern else 0))
    assert resumed.finish() == 7


@pytest.mark.parametrize("method", ["validation", "combined", "tolerance"])
@pytest.mark.parametrize("alpha", [0., .5, .75, 1.])
def test_selection_matches_legacy(library, method, alpha):
    rng = np.random.default_rng(42)
    samples = [(1., .9), (1.04, .1), (.99, .8), (.99, .8)] + list(rng.uniform(.8, 1.2, (120, 2)))
    native, reference, all_candidates = [], [], []
    for epoch, (val, train) in enumerate(samples, 1):
        item = dict(epoch=epoch, val=float(val), train=None if method == "validation" and epoch % 2 else float(train))
        all_candidates.append(item)
        native = native_selection(library, [*native, item], method, alpha, append=True)
        reference = ([select_candidate([*reference, item], method, alpha)] if method == "validation"
                     else add_candidate(reference, item, method, alpha))
        assert native == reference
        assert native_selection(library, native, method, alpha) == [select_candidate(all_candidates, method, alpha)]
