from paranam.checkpoint_esr import checkpoint_stamp
from paranam.evaluation import absolute_evaluation_data, complete_train_esr


def test_checkpoint_stamp_selects_correct_backend(tmp_path):
    native = tmp_path / "member-0" / "model_parametric.pnam"
    native.parent.mkdir()
    assert checkpoint_stamp(tmp_path, True) is None
    ckpt = tmp_path / "resume-0.ckpt"
    ckpt.write_bytes(b"checkpoint")
    assert checkpoint_stamp(tmp_path, False)[0] == str(ckpt)
    assert checkpoint_stamp(tmp_path, True) is None
    native.write_bytes(b"weights")
    stamp = checkpoint_stamp(tmp_path, True)
    native.write_bytes(b"new weights")
    assert checkpoint_stamp(tmp_path, True) != stamp


def test_evaluation_paths_do_not_mutate_frozen_spec(tmp_path):
    spec = {"project": str(tmp_path), "data": {"train_evaluation": [
        {"x_path": "input.wav", "y_path": "output.wav"}]}}
    data = absolute_evaluation_data(spec)
    assert data["train_evaluation"][0]["y_path"] == str(tmp_path / "output.wav")
    assert spec["data"]["train_evaluation"][0]["y_path"] == "output.wav"


def test_complete_train_esr_preserves_existing_score(monkeypatch, tmp_path):
    from paranam import evaluation
    from paranam import chunk_signals
    monkeypatch.setattr(chunk_signals, "chunks_enabled", lambda _: False)
    calls = []

    class Evaluator:
        def __init__(self, data, config, net, **kwargs):
            calls.append(kwargs)
        def compute(self, net, device):
            return {"full": .10, "lite": .20}
        def close(self):
            calls.append("closed")

    monkeypatch.setattr(evaluation, "TrainEvaluator", Evaluator)
    spec = {"project": str(tmp_path), "model": {}, "preferences": {},
            "data": {"train_evaluation": [{"x_path": "x.wav", "y_path": "y.wav"}]}}
    assert complete_train_esr(spec, object(), {"full": .04, "lite": None}) == {"full": .04, "lite": .20}
    assert calls[-1] == "closed"
    calls.clear()
    assert complete_train_esr(spec, object(), {"full": .04, "lite": .20}) == {"full": .04, "lite": .20}
    assert not calls
