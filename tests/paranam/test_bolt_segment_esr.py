"""The replacement loss keeps the project choice and runs on Bolt's CPU and GPU."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from paranam import bolt_training
from paranam.bolt_segment_esr import for_bolt, logical_spec
from tests.paranam.test_bolt_training import make_job, read, save


def test_mapping_preserves_other_modules_and_logical_resume():
    spec = dict(learning=dict(waveform_loss="segment_esr", segment_esr_min_rms_dbfs=-37,
                              rms_loss_normalization=False,
                              bolt_modules={"rms_level": {"weight": .02}}))
    frozen = for_bolt(spec)
    assert frozen["learning"]["waveform_loss"] == "mse"
    assert frozen["learning"]["bolt_modules"] == {"segment_esr": {"minimum": -37},
                                                 "rms_level": {"weight": .02}}
    assert logical_spec(frozen) == spec
    assert for_bolt(frozen) is frozen
    assert spec["learning"]["waveform_loss"] == "segment_esr"
    ordinary = dict(learning=dict(waveform_loss="mse"))
    assert for_bolt(ordinary) is ordinary
    static = dict(spec, static_captures=[{"id": "test"}])
    assert for_bolt(static) is static


@pytest.mark.parametrize("threshold", [-121, 0, float("nan"), True])
def test_bad_threshold_refused(threshold):
    with pytest.raises(ValueError, match="Segment ESR minimum target RMS"):
        for_bolt(dict(learning=dict(waveform_loss="segment_esr", segment_esr_min_rms_dbfs=threshold)))


def test_duplicate_module_refused():
    with pytest.raises(ValueError, match="duplicate"):
        for_bolt(dict(learning=dict(waveform_loss="segment_esr", bolt_modules={"segment_esr": {}})))


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT_CHECK"), reason="requires built Bolt")
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_built_segment_esr_trains(tmp_path, monkeypatch, device):
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    exe = bolt_training.BUNDLED
    catalog = json.loads(subprocess.check_output([str(exe), "help", "modules", "--json"]))
    entry = next(m for m in catalog["modules"] if m["name"] == "segment_esr")
    assert entry["replaces_waveform"] and not entry["static"]
    job = make_job(tmp_path)
    spec = read(job / "spec.json")
    spec["preferences"]["device"] = device
    spec["preferences"]["epochs"] = 1
    spec["preferences"]["advanced_training"].update(
        waveform_loss="segment_esr", segment_esr_min_rms_dbfs=-45,
        fast_cpu_vulkan=device == "gpu")
    spec["learning"].update(waveform_loss="segment_esr", segment_esr_min_rms_dbfs=-45,
                            rms_loss_normalization=False)
    save(job / "spec.json", spec)
    bolt_training.run(job)
    frozen = read(job / "spec.json")
    assert frozen["learning"]["waveform_loss"] == "mse"
    assert frozen["learning"]["bolt_modules"]["segment_esr"] == {"minimum": -45}
    assert logical_spec(frozen)["learning"]["waveform_loss"] == "segment_esr"
    progress = read(job / "progress.json")
    assert progress["status"] == "completed" and progress["completed_epoch"] == 1
    model = read(Path(progress["export"]))
    assert model["metadata"]["training"]["modules"]["segment_esr"] == {"minimum": -45}


def test_conversion_freezes_segment_esr_before_bolt_check(tmp_path):
    from paranam.bolt_convert import convert
    job = make_job(tmp_path)
    spec = read(job / "spec.json")
    spec["learning"].update(waveform_loss="segment_esr", segment_esr_min_rms_dbfs=-45)
    save(job / "spec.json", spec)
    result = convert(job, spec, None, tmp_path)
    assert result["learning"]["waveform_loss"] == "mse"
    assert read(job / "spec.json") == result
