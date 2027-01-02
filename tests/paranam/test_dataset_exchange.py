import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from paranam.dataset_exchange import DatasetManifest, import_dataset, read_manifest
from paranam.signals import asset_path
from paranam.workspace import Workspace, read_json


def _link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        import shutil
        shutil.copyfile(source, target)


@pytest.fixture
def rendered_dataset(tmp_path):
    root = tmp_path / "SpiceForge outputs"
    root.mkdir()
    _link(asset_path("input-trunc-with-validation.wav"), root / "rendered train.wav")
    _link(root / "rendered train.wav", root / "another train.wav")
    _link(asset_path("validation.wav"), root / "rendered validation.wav")
    data = dict(
        format="paranam.capture-dataset", version=1, name="Simulated amplifier",
        input_signal="trunc", input_level_dbu=18, output_level_dbu=15,
        metadata={"modeled_by": "SpiceForge"},
        controls=[
            dict(type="knob", name="Gain", min=0, max=10, step=0.5, default=5,
                 is_gain=True, description="Drive before the tone stack", metadata={"unit": "panel units"}),
            dict(type="switch", name="Bright", positions=["Off", "On"], default="Off",
                 description="Bright capacitor", metadata={"component": "C1"}),
        ],
        captures=[
            dict(split="train", params={"Gain": 2.125, "Bright": "Off"}, path="rendered train.wav", metadata={"render": "A"}),
            dict(split="train", params={"Gain": 8.375, "Bright": 1}, path="another train.wav"),
            dict(split="validation", params={"Gain": 4.75, "Bright": "Off"}, path="rendered validation.wav"),
        ],
    )
    path = root / "dataset.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


def test_import_preserves_exact_settings_audio_and_metadata_and_is_ready(rendered_dataset, tmp_path):
    source, data = rendered_dataset
    original = (source.parent / data["captures"][0]["path"]).read_bytes()
    workspace = import_dataset(source, tmp_path / "Imported project")
    assert not workspace.plan_changed()
    assert workspace.validation_matches()
    assert len(workspace.project.captured_entries()) == 3
    assert workspace.project.entries[0].params == {"Gain": 2.125, "Bright": "Off"}
    assert workspace.project.entries[1].params["Bright"] == "On"
    assert (workspace.directory / workspace.project.entries[0].y_path).read_bytes() == original
    assert workspace.project.user_metadata == data["metadata"]
    assert workspace.project.entries[0].user_metadata["dataset_metadata"] == {"render": "A"}
    assert workspace.preferences["dataset_control_metadata"]["Gain"]["description"] == data["controls"][0]["description"]
    assert workspace.project.output_level_dbu == 15
    portable = read_manifest(workspace.directory / "dataset_manifest.json")
    assert portable.controls[1].metadata == {"component": "C1"}
    assert all(not Path(capture.path).is_absolute() for capture in portable.captures)
    # Imported output files stay independent of the producer's source paths.
    (source.parent / data["captures"][0]["path"]).unlink()
    assert (workspace.directory / workspace.project.entries[0].y_path).read_bytes() == original
    reopened = Workspace(workspace.directory)
    assert not reopened.plan_changed()
    from paranam import training
    spec = read_json(training.make_job(reopened) / "spec.json")
    assert len(spec["data"]["train"]) == 2
    assert len(spec["data"]["validation"]) == 1
    assert spec["model"]["metadata"]["output_level_dbu"] == 15
    assert spec["data"]["train"][0]["params"]["Gain"] == 2.125


def test_custom_stimulus_and_portable_manifest_roundtrip(rendered_dataset, tmp_path):
    source, data = rendered_dataset
    rate = 48000
    stimulus = 0.1 * np.sin(np.arange(30 * rate) * (2 * np.pi * 440 / rate))
    sf.write(source.parent / "custom stimulus.wav", stimulus, rate, subtype="PCM_24")
    data.pop("input_signal")
    data["train_input"] = "custom stimulus.wav"
    for index in (0, 1):
        target = source.parent / data["captures"][index]["path"]
        target.unlink()
        _link(source.parent / data["train_input"], target)
    source.write_text(json.dumps(data), encoding="utf-8")
    first = import_dataset(source, tmp_path / "Custom import")
    assert first.preferences["input_mode"] == "custom"
    assert not first.plan_changed()
    second = import_dataset(first.directory / "dataset_manifest.json", tmp_path / "Second import")
    assert not second.plan_changed()
    assert first.project.control_specs() == second.project.control_specs()
    for a, b in zip(first.project.entries, second.project.entries):
        assert a.params == b.params
        assert hashlib.sha256((first.directory / a.y_path).read_bytes()).digest() == hashlib.sha256((second.directory / b.y_path).read_bytes()).digest()


@pytest.mark.parametrize("change", [
    lambda d: d.update(version=2),
    lambda d: d.update(format="another.format"),
    lambda d: d.update(train_input="extra.wav"),
    lambda d: d["captures"][0]["params"].update(Gain=11),
    lambda d: d["captures"][0]["params"].update(Gain=True),
    lambda d: d["captures"][0]["params"].update(Bright="Missing"),
    lambda d: d["captures"][0]["params"].update(Unexpected=1),
    lambda d: d["captures"][0]["params"].pop("Gain"),
    lambda d: d["controls"][1].update(name="Gain"),
    lambda d: d.update(captures=d["captures"][:2]),
])
def test_invalid_manifests_create_no_project(rendered_dataset, tmp_path, change):
    source, data = rendered_dataset
    change(data)
    source.write_text(json.dumps(data), encoding="utf-8")
    destination = tmp_path / "Must not exist"
    with pytest.raises(ValueError):
        import_dataset(source, destination)
    assert not destination.exists()


def test_missing_or_wrong_length_output_does_not_create_project(rendered_dataset, tmp_path):
    source, data = rendered_dataset
    data["captures"][0]["path"] = "missing.wav"
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        import_dataset(source, tmp_path / "Missing")
    data["captures"][0]["path"] = "rendered validation.wav"
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="expected.*samples"):
        import_dataset(source, tmp_path / "Wrong length")
    assert not (tmp_path / "Missing").exists() and not (tmp_path / "Wrong length").exists()


def test_existing_destination_and_invalid_wav_are_protected(rendered_dataset, tmp_path):
    source, data = rendered_dataset
    destination = tmp_path / "Existing"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("original")
    with pytest.raises(ValueError, match="already exists"):
        import_dataset(source, destination)
    assert sentinel.read_text() == "original"
    bad = source.parent / "wrong rate.wav"
    sf.write(bad, np.zeros(44100), 44100)
    data["captures"][0]["path"] = bad.name
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="48 kHz"):
        import_dataset(source, tmp_path / "Wrong rate")
    assert not (tmp_path / "Wrong rate").exists()


def test_copy_failure_removes_staging_without_changing_sources(rendered_dataset, tmp_path, monkeypatch):
    from paranam import dataset_exchange
    source, _ = rendered_dataset
    original = dataset_exchange.shutil.copyfile
    def fail_second_capture(src, dst, *args, **kwargs):
        if Path(dst).name == "import_00001.wav":
            raise OSError("Disk failure")
        return original(src, dst, *args, **kwargs)
    monkeypatch.setattr(dataset_exchange.shutil, "copyfile", fail_second_capture)
    with pytest.raises(OSError, match="Disk failure"):
        import_dataset(source, tmp_path / "Interrupted")
    assert not (tmp_path / "Interrupted").exists()
    assert list(tmp_path.glob(".paranam-dataset-*")) == []
    assert (source.parent / "rendered train.wav").is_file()


def test_projects_import_action_opens_ready_dataset(window, rendered_dataset, tmp_path, monkeypatch):
    source, _ = rendered_dataset
    parent = tmp_path / "Projects"
    parent.mkdir()
    monkeypatch.setattr(window, "choose_open_file", lambda *args: (str(source), ""))
    monkeypatch.setattr(window, "choose_directory", lambda *args: str(parent))
    monkeypatch.setattr(window, "notify_error", lambda error: pytest.fail(str(error)))
    window.import_dataset_button.click()
    assert window.workspace.directory == parent / "Simulated amplifier"
    assert window.pages.currentIndex() == 3
    assert not window.workspace.plan_changed()
    assert len(window.workspace.project.captured_entries()) == 3


def test_published_schema_and_example_match_the_import_protocol(rendered_dataset):
    import copy
    import jsonschema

    _, data = rendered_dataset
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "docs/schemas/capture-dataset-v1.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(data)
    read_manifest(root / "docs/examples/capture-dataset-v1.json")
    validator.validate(json.loads((root / "docs/examples/capture-dataset-v1.json").read_text()))
    for change in (
        lambda d: d.update(train_input="both-signal-definitions.wav"),
        lambda d: d.pop("input_signal"),
        lambda d: d.update(version=2),
        lambda d: d.update(unrecognized=True),
        lambda d: d["controls"][1].update(positions=["Off", "Off"]),
        lambda d: d.update(captures=d["captures"][:2]),
    ):
        invalid = copy.deepcopy(data)
        change(invalid)
        assert not validator.is_valid(invalid)


def test_nonfinite_json_and_clipped_or_nonfinite_audio_are_rejected(rendered_dataset, tmp_path):
    source, data = rendered_dataset
    data["captures"][0]["params"]["Gain"] = float("nan")
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Non-finite JSON"):
        read_manifest(source)
    data["captures"][0]["params"]["Gain"] = 5
    path = source.parent / "invalid output.wav"
    data["captures"][0]["path"] = path.name
    source.write_text(json.dumps(data))
    for value, message in ((1.2, "clipping"), (float("nan"), "non-finite audio")):
        sf.write(path, np.full(64, value), 48000, subtype="FLOAT")
        with pytest.raises(ValueError, match=message):
            import_dataset(source, tmp_path / "Rejected")
        assert not (tmp_path / "Rejected").exists()


def test_cli_imports_without_an_audio_interface_or_gui(rendered_dataset, tmp_path):
    source, _ = rendered_dataset
    destination = tmp_path / "CLI import"
    result = subprocess.run([sys.executable, "-m", "paranam.dataset_exchange", str(source), str(destination)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert str(destination) in result.stdout
    assert not Workspace(destination).plan_changed()


@pytest.mark.parametrize("text,message", [
    ('{"format":"first","format":"second"}', "Duplicate JSON key"),
    ('{"metadata":{"voltage":1e400}}', "Non-finite JSON"),
])
def test_json_parser_rejects_ambiguous_or_overflowing_values(tmp_path, text, message):
    path = tmp_path / "invalid.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_manifest(path)


def test_optional_step_adapts_to_control_units_without_snapping_capture_values(rendered_dataset):
    source, data = rendered_dataset
    knob = data["controls"][0]
    knob.update(min=0, max=0.1, default=0.05)
    knob.pop("step")
    for capture, value in zip(data["captures"], (0.0125, 0.0875, 0.0475)):
        capture["params"]["Gain"] = value
    source.write_text(json.dumps(data))
    manifest = read_manifest(source)
    assert manifest.controls[0].to_spec().step == pytest.approx(0.001)
    assert manifest.captures[0].params["Gain"] == 0.0125


def test_manifest_auto_alignment_resolves_signed_offset_and_preserves_wav(rendered_dataset, tmp_path):
    source, data = rendered_dataset
    x, rate = sf.read(source.parent / data["captures"][0]["path"],dtype="float32")
    path=source.parent/"delayed.wav"
    y=np.zeros_like(x)
    y[137:]=x[:-137]*.8
    sf.write(path,y,rate,subtype="PCM_24")
    data["captures"][0].update(path=path.name,delay="auto")
    source.write_text(json.dumps(data))
    ws=import_dataset(source,tmp_path/"Delayed import")
    entry=ws.project.entries[0]
    assert entry.delay==137
    assert (ws.directory/entry.y_path).read_bytes()==path.read_bytes()
    assert read_manifest(ws.directory/"dataset_manifest.json").captures[0].delay==137
