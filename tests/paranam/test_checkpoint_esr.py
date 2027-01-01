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



def test_scatter_axis_integer_grid_and_special_ranges():
    from paranam.checkpoint_esr_dialog import CaptureScatter

    lo, hi, ticks = CaptureScatter.axis({"min": 0, "max": 10})
    assert (lo, hi) == (0, 10)
    assert ticks == [(i, str(i)) for i in range(11)]
    assert CaptureScatter.axis({"min": -2.5, "max": 3.5})[2] == [
        (i, str(i)) for i in range(-2, 4)
    ]
    assert CaptureScatter.axis({"min": 0, "max": 0.5})[2] == [
        (0, "0"), (0.125, "0.125"), (0.25, "0.25"), (0.375, "0.375"), (0.5, "0.5")
    ]
    assert CaptureScatter.axis({"enum_names": ["Clean", "Drive"]})[2] == [
        (0, "Clean"), (1, "Drive")
    ]
    assert CaptureScatter.axis(None)[2] == [(0.5, "—")]
    assert len(CaptureScatter.axis({"min": 0, "max": 1000})[2]) <= 21


def test_checkpoint_dialog_selectors_stay_next_to_their_captions(window, qapp, tmp_path, monkeypatch):
    import json
    from PySide6.QtWidgets import QLabel
    from paranam.checkpoint_esr_dialog import CheckpointESRDialog

    spec = {"preferences": {"device": "cpu"}, "model": {"net": {"config": {"params": [
        {"name": "HI", "min": 0, "max": 10},
        {"name": "LO", "min": 0, "max": 10},
    ]}}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(CheckpointESRDialog, "refresh", lambda self: None)
    dialog = CheckpointESRDialog(tmp_path, "Test", window)
    try:
        for width in (790, 1180):
            dialog.resize(width, 560)
            dialog.show()
            qapp.processEvents()
            captions = {label.text(): label for label in dialog.findChildren(QLabel)}
            for name, combo in (("X axis", dialog.x), ("Y axis", dialog.y), ("Model", dialog.width_choice)):
                caption = captions[name]
                assert caption.buddy() is combo
                assert 0 < combo.x() - caption.geometry().right() <= 10
        assert dialog.chart.axes[0]["name"] == "HI"
        assert dialog.chart.axes[1]["name"] == "LO"
        dialog.width_choice.setCurrentIndex(dialog.width_choice.findData("lite"))
        assert dialog.chart.size == "lite"
        dialog.x.setCurrentIndex(dialog.x.findText("LO"))
        assert dialog.chart.axes[0]["name"] == "LO"
        assert dialog.chart.axes[1]["name"] == "HI"
    finally:
        dialog.close()


def test_complete_native_train_esr_preserves_existing_and_single_width(monkeypatch):
    from paranam import checkpoint_esr
    calls = []

    def rows(model, spec, *, splits):
        calls.append(splits)
        return [{"lite": .2}, {"lite": .4}, {"lite": float("nan")}]

    monkeypatch.setattr(checkpoint_esr, "evaluate_model_rows", rows)
    spec = {"preferences": {"advanced_training": {"a2_flavor": "lite"}},
            "data": {"train_evaluation": [{}]}}
    complete = checkpoint_esr.complete_native_train_esr
    import pytest
    assert complete(spec, object(), {"full": .04, "lite": None}) == pytest.approx({"full": .04, "lite": .3})
    assert calls == [("train_evaluation",)]
    calls.clear()
    assert complete(spec, object(), {"full": .04, "lite": .2}) == {"full": .04, "lite": .2}
    assert not calls
    assert complete(spec, object(), {"full": None, "lite": None}) == pytest.approx({"full": .3, "lite": .3})
