"""Native training file transactions and selected model layout parity."""
import json
import numpy as np
import pytest
from paranam import gpugrad_model as gm
from paranam.native_training_files import TrainingFiles


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def _payload(architecture, epoch):
    rng = np.random.default_rng(epoch)
    weights = rng.normal(size=512).astype(np.float32).tolist()
    weights.extend([-0.0, float(np.finfo(np.float32).tiny), float(np.finfo(np.float32).max)])
    return dict(architecture=architecture, config=dict(submodels=[dict(model=dict(weights=weights[:8])),
        dict(weight_offset=256, model=dict(weights=weights[8:]))]), weights=weights,
        metadata=dict(name="Carmelò 🎸", extra={"keep": [True, None, 123]}, training=dict(
            epoch=epoch, epoch_full=epoch, epoch_lite=epoch, validation_esr_full=.1*epoch,
            validation_esr_lite=.2*epoch, train_esr_full=None, train_esr_lite=None)))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("architecture,shared", [("SlimmableContainer", False), ("ParametricSlimmableContainer", False), ("ParametricSlimmableContainer", True)])
def test_native_selection_file_parity(library, tmp_path, architecture, shared):
    files = TrainingFiles(library)
    directory = tmp_path / "candidati 🎸" / "native-selection"
    best = directory.parent / "best.pnam"
    a, b = _payload(architecture, 1), _payload(architecture, 2)
    files.candidate(directory, 1, a)
    files.candidate(directory, 2, b)
    files.candidate(directory, 3, _payload(architecture, 3))
    assert _read(directory / "epoch-000001.json") == a
    files.late(directory, 1, "lite", .123)
    files.late(directory, 1, "lite", .99)  # measured scores never overwritten
    files.late(directory, 999, "full", .1)  # no candidate, no new file
    a["metadata"]["training"]["train_esr_lite"] = .123
    frontier = {"full": [dict(epoch=2, val=.1, train=None)], "lite": [dict(epoch=1, val=.1, train=None)]}
    files.publish(directory, best, frontier, "validation", .75, shared)
    if not shared:
        if architecture == "SlimmableContainer":
            b["config"]["submodels"][0] = a["config"]["submodels"][0]
        else:
            b["weights"][:256] = a["weights"][:256]
        for key in ("validation_esr_lite", "train_esr_lite", "epoch_lite"):
            b["metadata"]["training"][key] = a["metadata"]["training"][key]
    actual = _read(best)
    assert actual == b
    np.testing.assert_array_equal(np.array(actual["weights"], np.float32).view(np.uint32), np.array(b["weights"], np.float32).view(np.uint32))
    old = best.read_bytes()
    missing = {"full": [dict(epoch=999, val=.1, train=None)], "lite": frontier["lite"]}
    with pytest.raises(RuntimeError, match="native training file publish"):
        files.publish(directory, best, missing, "validation", .75, shared)
    assert best.read_bytes() == old
    unrelated = directory / "epoch-not-a-candidate.json"
    unrelated.write_text("user file")
    files.prune(directory, frontier)
    assert not (directory / "epoch-000003.json").exists()
    assert (directory / "epoch-000001.json").exists() and (directory / "epoch-000002.json").exists()
    assert unrelated.read_text() == "user file"
    with pytest.raises(ValueError):
        files.save(best, {"invalid": float("nan")})
    assert best.read_bytes() == old
    assert not list(directory.glob(".pnam-json-*")) and not list(best.parent.glob(".pnam-json-*"))
