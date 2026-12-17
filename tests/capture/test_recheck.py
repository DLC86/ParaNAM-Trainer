import numpy as np
import pytest
import soundfile as sf

from nam.capture.audio import CaptureCancelled
from nam.capture.project import CaptureEntryModel, CaptureProject, KnobModel, QAModel
from nam.capture.recheck import recheck_all_captures


def test_recheck_backfills_replicate_esr_and_preserves_recording(tmp_path):
    rate = 48000
    a = np.random.default_rng(42).normal(0, .03, 9*rate).astype("float32")
    x = np.concatenate((a, np.zeros(2*rate, dtype="float32"), a))
    y = x.copy()
    y[:len(a)] *= 1.2
    for name, samples in (("x.wav", x), ("y.wav", y)):
        sf.write(tmp_path/name, samples, rate, subtype="FLOAT")
    project = CaptureProject(knobs=[], sample_rate=rate, train_input="x.wav",
        capture_type="static", entries=[CaptureEntryModel(index=0, split="train",
        params={}, y_path="y.wav", status="captured", delay=-1, validation_from_tail=True)])
    before = (tmp_path/"y.wav").read_bytes()
    report = recheck_all_captures(project, tmp_path)
    entry = project.entries[0]
    assert report["checked"] == report["warnings"] == report["limited"] == 1
    assert entry.qa.replicate_esr == pytest.approx(.04, abs=1e-7)
    assert any("Replicate ESR" in m for m in entry.qa.recheck_messages)
    assert entry.delay == -1 and entry.status == "captured"
    assert (tmp_path/"y.wav").read_bytes() == before
    assert recheck_all_captures(project, tmp_path)["warnings"] == 1
    assert len([m for m in entry.qa.recheck_messages if "Replicate ESR" in m]) == 1


def test_missing_return_and_cancel(tmp_path):
    project = CaptureProject(knobs=[], sample_rate=48000, entries=[
        CaptureEntryModel(index=0, split="train", params={}, y_path="missing.wav",
            status="captured", delay=3, qa=QAModel(peak=-12.)),
        CaptureEntryModel(index=1, split="train", params={}, y_path="mute.wav",
            status="captured", synthetic_mute=True, delay=0)])
    old = project.model_dump()
    with pytest.raises(CaptureCancelled):
        recheck_all_captures(project, tmp_path, cancel=lambda: True)
    assert project.model_dump() == old
    report = recheck_all_captures(project, tmp_path)
    assert report["checked"] == report["warnings"] == report["synthetic"] == 1
    assert project.entries[0].status == "captured"
    assert project.entries[0].qa.peak is None
    assert project.entries[1].qa is None


def test_recheck_checks_every_archived_pass(tmp_path, monkeypatch):
    from nam.capture import recheck
    from nam.capture.planner import CAPTURES_RAW_DIRNAME, RAW_MANIFEST_FILENAME
    from nam.capture.latency import LatencyResult
    import json
    x = np.random.default_rng(9).normal(0, .05, 4800).astype("float32")
    for name in ("x.wav", "y.wav"):
        sf.write(tmp_path/name, x, 48000, subtype="FLOAT")
    base = tmp_path/CAPTURES_RAW_DIRNAME
    base.mkdir()
    (base/RAW_MANIFEST_FILENAME).write_text(json.dumps({"captures": [{
        "y_path": "y.wav", "passes": [{"raw": "a.wav"}, {"raw": "b.wav"}]}]}))
    calls = []
    latency = LatencyResult(delay=0, detected=True, disagreement_too_high=False, safety_factor=0)
    def raw(base, record, rate, cancel, silent):
        calls.append(record["raw"])
        return (["Raw return clipped."] if record["raw"] == "b.wav" else [],
                [], latency, None, latency, False)
    monkeypatch.setattr(recheck, "_raw_pass", raw)
    project = CaptureProject(knobs=[], sample_rate=48000, train_input="x.wav", entries=[
        CaptureEntryModel(index=0, split="train", params={}, y_path="y.wav",
            status="captured", delay=0, capture_passes=2)])
    assert recheck_all_captures(project, tmp_path)["warnings"] == 1
    assert calls == ["a.wav", "b.wav"]
    assert project.entries[0].qa.recheck_messages == ["Pass 2: Raw return clipped."]


def test_recheck_measures_real_archived_start_and_end(tmp_path):
    from nam.capture.session import build_playback
    from nam.capture.planner import CAPTURES_RAW_DIRNAME, RAW_MANIFEST_FILENAME
    import json

    rate = 48000
    x = np.random.default_rng(37).normal(0, .02, rate*2).astype("float32")
    send, preamble = build_playback(x, rate)
    delay = 480
    raw = np.zeros_like(send)
    raw[delay:] = .5 * send[:-delay]
    # A real sample slip after the training region but before the ending blips.
    end = preamble.n_samples + len(x)
    raw[end:-6] = raw[end+6:]
    raw[-6:] = 0
    base = tmp_path/CAPTURES_RAW_DIRNAME
    base.mkdir()
    sf.write(base/"send.wav", send, rate, subtype="FLOAT")
    sf.write(base/"raw.wav", raw, rate, subtype="FLOAT")
    sf.write(tmp_path/"x.wav", x, rate, subtype="FLOAT")
    sf.write(tmp_path/"y.wav", .5*x, rate, subtype="FLOAT")
    (base/RAW_MANIFEST_FILENAME).write_text(json.dumps({"captures": [{
        "y_path": "y.wav", "raw": "raw.wav", "playback": "send.wav",
        "preamble_samples": preamble.n_samples, "input_samples": len(x),
        "postamble_samples": preamble.n_samples}]}))
    project = CaptureProject(knobs=[], sample_rate=rate, train_input="x.wav", entries=[
        CaptureEntryModel(index=0, split="train", params={}, y_path="y.wav",
            status="captured", delay=delay-1)])
    report = recheck_all_captures(project, tmp_path)
    qa = project.entries[0].qa
    assert report["warnings"] == 1
    assert qa.impulse_detected and qa.end_timing_detected
    assert qa.clock_drift_samples == pytest.approx(-6., abs=.05)
    assert any("Timing changed" in note for note in qa.recheck_messages)
    assert project.entries[0].delay == delay-1


@pytest.mark.parametrize(
    ("split", "volume", "warns"),
    [("gain", 0, False), ("gain", 1, True), ("train", 0, True)],
)
def test_near_silent_warning_respects_volume_calibration_minimum(
    tmp_path, split, volume, warns
):
    from nam.capture.latency import LatencyResult
    from nam.capture.session import CaptureSession

    rate = 48000
    y = np.full(4800, 3e-5, dtype="float32")
    for name in ("x.wav", "y.wav"):
        sf.write(tmp_path / name, y, rate, subtype="FLOAT")
    project = CaptureProject(
        knobs=[KnobModel(name="Volume", min=0, max=10, clean_volume=True)],
        train_input="x.wav",
        validation_input="x.wav",
        sample_rate=rate,
        entries=[CaptureEntryModel(
            index=0, split=split, params={"Volume": volume}, y_path="y.wav",
            status="captured", delay=0,
        )],
    )
    entry = project.entries[0]
    latency = LatencyResult(delay=0, detected=True, disagreement_too_high=False, safety_factor=0)
    entry.qa = CaptureSession(project, tmp_path)._qa(entry, y, latency)
    assert any("near-silent" in message for message in entry.qa.messages) == warns

    # Old projects may have saved the warning even at the calibrated minimum.
    entry.qa.messages.append("Capture is near-silent (peak -90.5 dBFS).")
    recheck_all_captures(project, tmp_path)
    assert not any("near-silent" in message for message in entry.qa.messages)
    assert any("near-silent" in message for message in entry.qa.recheck_messages) == warns
    assert entry.qa.peak == pytest.approx(-90.46, abs=0.01)
