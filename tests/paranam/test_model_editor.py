"""Model Editor: JSON metadata, control display order and safe file writes."""

import copy
import json
from pathlib import Path

import pytest
import numpy as np

from nam.models.parametric._spec import ParamSpec
from paranam.model_editor_core import (
    apply_model_edits, editable_controls, load_model_file, write_model_file,
)


def sample_pnam(*, legacy=False, volume=True):
    params = [
        {
            "name": "Gain", "min": 0, "max": 10, "default": 5,
            "type": "continuous", "index": 1,
        },
        {
            "name": "Mode", "min": 0, "max": 2, "default": 1,
            "type": "switch", "index": 0,
            **(
                {"enum_names": ["Clean", "Crunch", "Lead"]}
                if legacy
                else {"options": [
                    {"name": "Clean", "value": 0, "index_sw": 2},
                    {"name": "Crunch", "value": 1, "index_sw": 0},
                    {"name": "Lead", "value": 2, "index_sw": 1},
                ]}
            ),
        },
    ]
    doc = {
        "version": "0.2.0",
        "architecture": "ParametricSlimmableContainer",
        "weights": [0.125, -0.25, 0.625],
        "metadata": {
            "loudness": -14.4, "gain": 0.6, "name": "Original",
            "modeled_by": "Old author", "custom_property": {"a": "b"},
        },
        "config": {
            "params": copy.deepcopy(params),
            "submodels": [
                {"name": size, "config": {"params": copy.deepcopy(params)},
                 "weight_offset": offset}
                for offset, size in ((0, "lite"), (100, "full"))
            ],
        },
    }
    if volume:
        doc["extensions"] = {
            "linear_volume": {
                "name": "Volume", "index": 2, "min": 0, "max": 10,
                "default": 10, "points": [[0, -60], [10, 0]],
            }
        }
    return doc


def test_editor_updates_only_display_metadata_and_all_hypera2_branches():
    doc = sample_pnam()
    original = copy.deepcopy(doc)
    rows = editable_controls(doc)
    assert [c["name"] for c in rows] == ["Mode", "Gain", "Volume"]
    assert sorted(row["key"] for row in rows if isinstance(row["key"], int)) == [0, 1]
    gain = next(c for c in rows if c["name"] == "Gain")
    mode = next(c for c in rows if c["name"] == "Mode")
    volume = next(c for c in rows if c["name"] == "Volume")
    gain["name"], gain["index"] = "Drive", 0
    mode["name"], mode["index"] = "Channel", 2
    volume["name"], volume["index"] = "Master", 1
    for option in mode["options"]:
        option["name"] += " v2"
        option["index_sw"] = (option["index_sw"] + 1) % 3

    edited = apply_model_edits(doc, {
        **doc["metadata"], "modeled_by": "New author", "input_z": 1_000_000,
        "gear_type": "pedal", "tone_type": "fuzz",
        "input_level_dbu": 12.5, "output_level_dbu": 7.0,
        "notes": "Editor test",
    }, rows)

    assert doc == original  # No in-place changes.
    assert edited["weights"] == doc["weights"]
    assert edited["config"]["submodels"][0]["weight_offset"] == 0
    assert edited["metadata"]["loudness"] == -14.4
    assert edited["metadata"]["custom_property"] == {"a": "b"}
    assert edited["metadata"]["gear_type"] == "pedal"
    assert edited["metadata"]["notes"] == "Editor test"
    assert edited["extensions"]["linear_volume"]["name"] == "Master"
    assert edited["extensions"]["linear_volume"]["points"] == [[0, -60], [10, 0]]
    for params in [
        edited["config"]["params"],
        *(branch["config"]["params"] for branch in edited["config"]["submodels"]),
    ]:
        assert [p["name"] for p in params] == ["Drive", "Channel"]
        assert [p["index"] for p in params] == [0, 2]
        assert params[0]["min"] == 0 and params[0]["max"] == 10
        spec = ParamSpec.from_dict(params[1])
        assert spec.enum_names == ("Clean v2", "Crunch v2", "Lead v2")
        assert spec.option_indices == (0, 1, 2)
        assert [o["value"] for o in params[1]["options"]] == [0, 1, 2]


def test_legacy_hypera2_migrates_only_when_saved_and_preserves_network_data(tmp_path):
    source = tmp_path / "legacy.pnam"
    legacy = sample_pnam()
    legacy["architecture"] = "HyperA2"
    original = copy.deepcopy(legacy)
    source.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = load_model_file(source)
    assert loaded["architecture"] == "HyperA2"
    assert json.loads(source.read_text(encoding="utf-8"))["architecture"] == "HyperA2"

    migrated = apply_model_edits(loaded, loaded["metadata"], editable_controls(loaded))
    assert migrated["architecture"] == "ParametricSlimmableContainer"
    assert migrated["weights"] == original["weights"]
    assert migrated["config"] == original["config"]
    assert migrated["extensions"] == original["extensions"]
    assert loaded == original

    write_model_file(source, source, migrated)
    saved = json.loads(source.read_text(encoding="utf-8"))
    assert saved["architecture"] == "ParametricSlimmableContainer"
    assert saved["weights"] == original["weights"]
    assert saved["config"] == original["config"]


def test_hyperwavenet_architecture_is_not_migrated_by_editor():
    legacy = sample_pnam()
    legacy["architecture"] = "HyperWaveNet"
    edited = apply_model_edits(
        legacy, legacy["metadata"], editable_controls(legacy)
    )
    assert edited["architecture"] == "HyperWaveNet"
    assert edited["weights"] == legacy["weights"]
    assert edited["config"] == legacy["config"]


def test_editor_json_export_is_minified_without_final_newline(tmp_path):
    source = tmp_path / "source.nam"
    source.write_text('{"architecture":"WaveNet","config":{},"weights":[1],"metadata":{}}')
    destination = tmp_path / "pretty.nam"
    document = load_model_file(source)
    write_model_file(source, destination, document)
    payload = destination.read_text(encoding="utf-8")
    assert payload == json.dumps(document, ensure_ascii=False, separators=(",", ":"))
    assert json.loads(payload) == document


def test_editor_refuses_normalization_changes_duplicate_names_and_neural_index_sw():
    doc = sample_pnam()
    original = editable_controls(doc)
    rows = copy.deepcopy(original)
    rows[0]["min"] = -10
    with pytest.raises(ValueError, match="min"):
        apply_model_edits(doc, doc["metadata"], rows)
    rows = copy.deepcopy(original)
    rows[0]["name"] = rows[1]["name"]
    with pytest.raises(ValueError, match="unique"):
        apply_model_edits(doc, doc["metadata"], rows)
    rows = copy.deepcopy(original)
    rows[0]["index"] = rows[1]["index"]
    with pytest.raises(ValueError, match="permutation"):
        apply_model_edits(doc, doc["metadata"], rows)
    rows = copy.deepcopy(original)
    switch = next(r for r in rows if r["type"] == "switch")
    switch["options"][0]["value"] = 10
    with pytest.raises(ValueError, match="neural values"):
        apply_model_edits(doc, doc["metadata"], rows)
    rows = copy.deepcopy(original)
    switch = next(r for r in rows if r["type"] == "switch")
    switch["options"][0]["index_sw"] = switch["options"][1]["index_sw"]
    with pytest.raises(ValueError, match="index_sw"):
        apply_model_edits(doc, doc["metadata"], rows)


def test_editor_migrates_legacy_switch_display_without_changing_numeric_values():
    doc = sample_pnam(legacy=True, volume=False)
    rows = editable_controls(doc)
    mode = next(row for row in rows if row["type"] == "switch")
    mode["options"][0]["name"] = "Off"
    mode["options"][0]["index_sw"] = 2
    mode["options"][2]["index_sw"] = 0
    changed = apply_model_edits(doc, doc["metadata"], rows)
    for params in (
        changed["config"]["params"],
        *(child["config"]["params"] for child in changed["config"]["submodels"]),
    ):
        switch = params[1]
        assert switch["enum_names"] == ["Off", "Crunch", "Lead"]
        assert [o["value"] for o in switch["options"]] == [0, 1, 2]
        assert [o["index_sw"] for o in switch["options"]] == [2, 1, 0]
        assert ParamSpec.from_dict(switch).enum_names == ("Off", "Crunch", "Lead")


def test_editor_save_copy_preserves_source_and_atomic_overwrite_keeps_backup(tmp_path):
    source = tmp_path / "Original.pnam"
    original = sample_pnam()
    source.write_text(json.dumps(original), encoding="utf-8")
    read = load_model_file(source)
    assert read == original
    copy_path = tmp_path / "Edited.pnam"
    changed = apply_model_edits(read, {**read["metadata"], "modeled_by": "New"}, editable_controls(read))
    assert write_model_file(source, copy_path, changed) == copy_path
    assert json.loads(source.read_text()) == original
    assert json.loads(copy_path.read_text())["metadata"]["modeled_by"] == "New"
    assert write_model_file(source, source, changed) == source
    assert json.loads((tmp_path / "Original.pnam.bak").read_text()) == original
    assert json.loads(source.read_text())["metadata"]["modeled_by"] == "New"
    with pytest.raises(ValueError, match="extension"):
        write_model_file(source, tmp_path / "Nope.nam", changed)


def test_editor_static_nam_metadata_preserves_submodel_loudness_and_weights():
    doc = {
        "architecture": "SlimmableContainer",
        "config": {"submodels": [
            {"model": {"metadata": {"loudness": -12, "gear_type": "amp"},
                       "weights": [1], "config": {}}},
            {"model": {"metadata": {"loudness": -13, "gear_type": "amp"},
                       "weights": [2], "config": {}}},
        ]},
        "metadata": {"loudness": -11, "gear_type": "amp"},
        "weights": [],
    }
    changed = apply_model_edits(doc, {"gear_make": "Fender", "gear_type": "amp"})
    assert changed["metadata"]["loudness"] == -11
    for child, db, weight in zip(changed["config"]["submodels"], [-12, -13], [1, 2]):
        model = child["model"]
        assert model["metadata"]["loudness"] == db
        assert model["metadata"]["gear_make"] == "Fender"
        assert model["weights"] == [weight]


def test_editor_keeps_child_specific_metadata_that_is_not_at_container_root():
    doc = {
        "architecture": "SlimmableContainer",
        "config": {"submodels": [
            {"model": {"metadata": {"gear_model": "One", "loudness": -18}}},
            {"model": {"metadata": {"gear_model": "Two", "loudness": -21}}},
        ]},
        "metadata": {"modeled_by": "Author"},
        "weights": [],
    }
    changed = apply_model_edits(doc, {"modeled_by": "Different author"})
    children = changed["config"]["submodels"]
    assert children[0]["model"]["metadata"]["gear_model"] == "One"
    assert children[1]["model"]["metadata"]["gear_model"] == "Two"
    assert children[0]["model"]["metadata"]["loudness"] == -18
    assert children[1]["model"]["metadata"]["loudness"] == -21
    assert all(
        item["model"]["metadata"]["modeled_by"] == "Different author"
        for item in children
    )


def test_editor_rejects_bad_model_files_and_invalid_metadata(tmp_path):
    path = tmp_path / "broken.pnam"
    path.write_text('{"metadata":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="structure"):
        load_model_file(path)
    path.write_text(json.dumps(sample_pnam()), encoding="utf-8")
    with pytest.raises(ValueError, match="ValidationError|greater"):
        apply_model_edits(load_model_file(path), {"input_z": -1})


@pytest.mark.parametrize("extension", [".nam", ".pnam"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_editor_compacts_imported_float32_weights_on_save(
    tmp_path, extension, overwrite
):
    weights = np.random.default_rng(42).standard_normal(4096).astype(np.float32)
    document = (
        sample_pnam()
        if extension == ".pnam"
        else {
            "architecture": "WaveNet",
            "config": {},
            "metadata": {},
        }
    )
    document["weights"] = weights.tolist()
    document["config"]["head_scale"] = 1.2345678901234567
    document["metadata"]["measurement"] = 0.12345678901234567
    source = tmp_path / ("original" + extension)
    original_bytes = json.dumps(document, separators=(",", ":")).encode("utf-8")
    source.write_bytes(original_bytes)
    loaded = load_model_file(source)
    original = copy.deepcopy(loaded)
    destination = source if overwrite else tmp_path / ("compact" + extension)

    write_model_file(source, destination, loaded)
    payload = destination.read_bytes()
    decoded = json.loads(payload)
    assert len(payload) < 0.7 * len(original_bytes)
    np.testing.assert_array_equal(
        np.asarray(decoded["weights"], dtype=np.float32).view(np.uint32),
        weights.view(np.uint32),
    )
    assert {k: v for k, v in decoded.items() if k != "weights"} == {
        k: v for k, v in original.items() if k != "weights"
    }
    assert loaded == original
    if overwrite:
        assert source.with_suffix(extension + ".bak").read_bytes() == original_bytes
    else:
        assert source.read_bytes() == original_bytes
    # A second save keeps the already compact decimals stable.
    write_model_file(destination, destination, load_model_file(destination))
    assert destination.read_bytes() == payload


def test_editor_preserves_extra_precision_and_float32_edge_bits(tmp_path):
    weights = np.array(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x3F800001,
            0x3F7FFFFF,
        ],
        dtype=np.uint32,
    ).view(np.float32)
    extra_precision = [np.pi, 1e-100, 1e100]
    document = {
        "architecture": "WaveNet",
        "config": {},
        "metadata": {},
        "weights": weights.tolist() + extra_precision,
    }
    source = tmp_path / "edges.nam"
    source.write_text(json.dumps(document))
    write_model_file(source, source, load_model_file(source))
    saved = load_model_file(source)
    np.testing.assert_array_equal(
        np.asarray(saved["weights"][: len(weights)], dtype=np.float32).view(np.uint32),
        weights.view(np.uint32),
    )
    assert saved["weights"][len(weights) :] == extra_precision


@pytest.mark.parametrize("architecture", ["SlimmableContainer", "Sequential"])
def test_editor_compacts_nested_models_without_touching_metadata(
    tmp_path, architecture
):
    child = {
        "architecture": "WaveNet",
        "config": {},
        "weights": [float(np.float32(0.1))],
    }
    document = {
        "architecture": architecture,
        "weights": [],
        "config": (
            {"submodels": [{"model": child}]}
            if architecture == "SlimmableContainer"
            else {"models": [child]}
        ),
        "metadata": {"reference": copy.deepcopy(child)},
    }
    source = tmp_path / "nested.nam"
    source.write_text(json.dumps(document))
    write_model_file(source, source, load_model_file(source))
    saved = load_model_file(source)
    saved_child = (
        saved["config"]["submodels"][0]["model"]
        if architecture == "SlimmableContainer"
        else saved["config"]["models"][0]
    )
    assert saved_child["weights"] == [0.1]
    assert saved["metadata"] == document["metadata"]


@pytest.mark.parametrize("invalid_weight", [float("nan"), float("inf"), -float("inf")])
def test_editor_weight_compaction_keeps_finite_preflight_atomic(
    tmp_path, invalid_weight
):
    source = tmp_path / "valid.nam"
    source.write_text('{"architecture":"WaveNet","config":{},"weights":[1]}')
    original_bytes = source.read_bytes()
    backup = source.with_suffix(".nam.bak")
    backup.write_bytes(b"previous backup")
    document = load_model_file(source)
    document["weights"] = [float(np.float32(0.1)), invalid_weight]
    with pytest.raises(ValueError, match="JSON compliant"):
        write_model_file(source, source, document)
    assert source.read_bytes() == original_bytes
    assert backup.read_bytes() == b"previous backup"
