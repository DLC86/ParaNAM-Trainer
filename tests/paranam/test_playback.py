import itertools
import json
import shutil
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nam.capture.project import AudioSettingsModel, CaptureProject
from nam.models.parametric import HyperA2, export_parametric
from paranam.playback import (
    NativeModel,
    PlayWorker,
    runtime_path,
    send_gain,
    validate_route,
)
from paranam.calibration import LevelCalibrationDialog


def test_instrument_voltage_calibration_is_separate_from_return(qapp):
    dialog = LevelCalibrationDialog(
        SimpleNamespace(name="Interface"),
        1,
        2,
        128,
        instrument_channel=3,
        instrument_name="Hi-Z",
    )
    measured = []
    returned = []
    dialog.instrument_calibrated.connect(measured.append)
    dialog.return_calibrated.connect(returned.append)
    dialog.volts.setValue(0.775)
    dialog.apply_send()
    dialog.measure_input.setCurrentIndex(1)
    dialog.direct.setChecked(True)
    dialog.worker = SimpleNamespace(stopping=threading.Event())
    dialog.measured(
        dict(valid=True, clipping=False, dbfs=-20.0, frequency=1000.0, level=0.0)
    )
    assert dialog.use_input.isEnabled()
    assert dialog.use_input.text() == "Apply instrument calibration"
    dialog.apply_selected_input()
    assert not returned
    assert measured == pytest.approx([20.0])
    dialog.measured(
        dict(valid=True, clipping=True, dbfs=0.0, frequency=1000.0, level=0.0)
    )
    assert not dialog.use_input.isEnabled()
    dialog.worker = None
    dialog.close()


def test_reamp_gain_uses_instrument_reference_and_capture_attenuation():
    project = CaptureProject(
        name="Test", knobs=[], input_level_dbu=6, capture_level_dbfs=-12
    )
    # 18 dBu at digital full scale on both converters -> unity send, despite -12 dB capture attenuation.
    assert send_gain(project, 18) == pytest.approx(1)
    assert send_gain(project, 12) == pytest.approx(10 ** (-6 / 20))
    project.capture_level_dbfs = None
    assert send_gain(project, 18) == 0


def test_play_route_rejects_feedback_and_unconfigured_channels():
    device = SimpleNamespace(max_input_channels=4, max_output_channels=4)
    audio = AudioSettingsModel(
        instrument_input_channel=3, monitor_output_left=3, monitor_output_right=4
    )
    validate_route(device, audio)
    audio.monitor_output_left = 1
    with pytest.raises(ValueError, match="three different"):
        validate_route(device, audio)
    audio.monitor_output_left = 3
    audio.instrument_input_channel = 1
    with pytest.raises(ValueError, match="different channels"):
        validate_route(device, audio)


def test_play_uses_current_calibration_without_rewriting_captured_levels(
    window, workspace
):
    workspace.project.input_level_dbu = 18.0
    workspace.project.output_level_dbu = 12.0
    workspace.save()
    window._attach(workspace)
    window._set_capture_level(-12.0)
    window._apply_level_calibration(window.input_calibration, window.input_dbu, 6.0)
    window.apply_instrument_calibration(19.123)
    live = window.playback_project()
    assert live.capture_level_dbfs == -12
    assert live.input_level_dbu == 6
    assert workspace.project.capture_level_dbfs == 0
    assert workspace.project.input_level_dbu == 18
    assert window.instrument_reference() == pytest.approx(19.123)
    assert send_gain(live, 19.123) == pytest.approx(10 ** (1.123 / 20))


def require_native():
    try:
        runtime_path()
    except RuntimeError:
        pytest.skip("Build the native playback engine first")


def test_native_full_lite_multiple_switch_combinations_and_calibration(tmp_path):
    require_native()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    model = HyperA2.init_from_config(
        dict(
            sample_rate=48000,
            params=[
                dict(name="Gain", type="continuous", min=0, max=10, default=5),
                dict(
                    name="Bright",
                    type="switch",
                    enum_names=["Off", "On"],
                    min=0,
                    max=1,
                    default=0,
                ),
                dict(
                    name="Mode",
                    type="switch",
                    enum_names=["A", "B", "C"],
                    min=0,
                    max=2,
                    default=0,
                ),
            ],
            hypernet=dict(hidden_sizes=[4], mode="full", selector={}),
        )
    ).eval()
    metadata = dict(input_level_dbu=18, output_level_dbu=12)
    export_parametric(model, tmp_path, other_metadata=metadata)
    exported_path = tmp_path / "model.pnam"
    exported = json.loads(exported_path.read_text())

    def loudness(node, remove=False):
        metadata = node.setdefault("metadata", {})
        if remove:
            for key in ("loudness", "output_level_dbu", "output_dbu"):
                metadata.pop(key, None)
        else:
            metadata["loudness"] = -24
        for child in node.get("config", {}).get("submodels", []):
            loudness(child.get("model", child), remove)

    loudness(exported)
    exported_path.write_text(json.dumps(exported), encoding="utf8")
    unicode_path = tmp_path / "modèle-音.pnam"
    shutil.copy2(tmp_path / "model.pnam", unicode_path)
    unicode_model = NativeModel(unicode_path)
    unicode_model.close()
    x = np.random.default_rng(2).normal(0, 0.1, 256).astype(np.float32)
    for size, (bright, mode) in itertools.product(
        ("full", "lite"), itertools.product(range(2), range(3))
    ):
        native = NativeModel(
            tmp_path / "model.pnam", block_size=64, lite=size == "lite"
        )
        try:
            assert [p["name"] for p in native.info["controls"]] == [
                "Gain",
                "Bright",
                "Mode",
            ]
            values = [7.0, float(bright), float(mode)]
            native.parameters(values)
            model.set_size(size)
            with torch.no_grad():
                reference = model(torch.from_numpy(x), torch.tensor(values)).numpy()
            np.testing.assert_allclose(
                native.process(x), reference, rtol=2e-4, atol=2e-5
            )
            assert native.calibration(24, 18) == pytest.approx(
                (10 ** (0.3), 10 ** (-0.3))
            )
            assert native.calibration(24, 18, "raw") == pytest.approx((10**0.3, 1))
            assert native.calibration(24, None, "calibrated") == pytest.approx(
                (10**0.3, 1)
            )
            assert native.calibration(24, None, "normalized") == pytest.approx(
                (10**0.3, 10**0.3)
            )
        finally:
            native.close()
    loudness(exported, remove=True)
    exported_path.write_text(json.dumps(exported), encoding="utf8")
    native = NativeModel(exported_path)
    try:
        assert native.calibration(24, 18, "calibrated") == pytest.approx((10**0.3, 1))
        assert native.calibration(24, 18, "normalized") == pytest.approx((10**0.3, 1))
    finally:
        native.close()


def test_compare_outer_calibration_and_selected_loudness_for_both_model_types(tmp_path):
    """Compare must use root input/output dBu and selected Lite/Full loudness.

    These synthetic NAM/PNAM files reproduce the metadata layout of real
    SlimmableContainer exports without committing a user's captured model.
    """
    require_native()
    from nam.models.parametric import bake

    torch.set_num_threads(1)
    torch.manual_seed(43)
    model = HyperA2.init_from_config(
        dict(
            sample_rate=48000,
            params=[dict(name="Gain", type="continuous", min=0, max=10, default=5)],
            hypernet=dict(hidden_sizes=[4], mode="full", selector={}),
        )
    ).eval()
    root_metadata = dict(
        input_level_dbu=18.0,
        output_level_dbu=12.0,
        loudness=-20.0,  # fallback only
        gear_type="amp_cab",
    )
    child_loudness = {"lite": -24.0, "full": -22.0}

    export_parametric(model, tmp_path, basename="base")
    parametric = json.loads((tmp_path / "base.pnam").read_text(encoding="utf8"))
    parametric["metadata"] = root_metadata.copy()
    for size, entry in zip(("lite", "full"), parametric["config"]["submodels"]):
        # HyperA2 branch metadata lives on the submodel entry itself.
        entry["metadata"] = {"loudness": child_loudness[size]}

    static_children = []
    for size, maximum in (("lite", 0.5), ("full", 1.0)):
        fixed = bake(model.branch(size), [5.0])
        fixed.export(tmp_path, basename=f"baked-{size}")
        child = json.loads(
            (tmp_path / f"baked-{size}.nam").read_text(encoding="utf8")
        )
        # Real-world SlimmableContainer: child metadata contains loudness,
        # NOT input_level_dbu or output_level_dbu.
        child["metadata"] = {"loudness": child_loudness[size]}
        static_children.append({"max_value": maximum, "model": child})
    static = dict(
        version=static_children[-1]["model"]["version"],
        architecture="SlimmableContainer",
        sample_rate=48000,
        weights=[],
        config={"submodels": static_children},
        metadata=root_metadata.copy(),
    )

    for architecture, base in (("parametric", parametric), ("static", static)):
        for missing in (None, "missing", "invalid"):
            document = json.loads(json.dumps(base))
            if missing:
                entry = document["config"]["submodels"][0]
                metadata = (
                    entry["model"]["metadata"]
                    if architecture == "static"
                    else entry["metadata"]
                )
                if missing == "missing":
                    metadata.pop("loudness")
                else:
                    metadata["loudness"] = None
            model_path = tmp_path / f"{architecture}-{missing or 'children'}.nam"
            model_path.write_text(json.dumps(document), encoding="utf8")
            for lite, size in ((True, "lite"), (False, "full")):
                native = NativeModel(model_path, block_size=64, lite=lite)
                try:
                    assert native.info["size_selection"]
                    expected_loudness = (
                        root_metadata["loudness"]
                        if lite and missing
                        else child_loudness[size]
                    )
                    # Input calibration must change drive; no change to the
                    # calibrated output reference is allowed.
                    assert native.calibration(12, 18, "calibrated") == pytest.approx(
                        (10 ** (-6 / 20), 10 ** (-6 / 20))
                    )
                    assert native.calibration(24, 18, "calibrated") == pytest.approx(
                        (10 ** (6 / 20), 10 ** (-6 / 20))
                    )
                    assert native.calibration(24, 18, "raw") == pytest.approx(
                        (10 ** (6 / 20), 1.0)
                    )
                    assert native.calibration(24, 18, "normalized") == pytest.approx(
                        (
                            10 ** (6 / 20),
                            10 ** ((-18 - expected_loudness) / 20),
                        )
                    )
                    # No interface input calibration means no input trim.
                    assert native.calibration(None, 18, "calibrated") == pytest.approx(
                        (1.0, 10 ** (-6 / 20))
                    )
                finally:
                    native.close()


def test_play_callback_routes_only_send_and_stereo_monitors(qapp, monkeypatch):
    from paranam import playback
    import sounddevice
    from nam.capture import audio as capture_audio
    from contextlib import nullcontext

    monkeypatch.setattr(capture_audio, "asio_com_apartment", nullcontext)
    project = CaptureProject(
        name="Test",
        knobs=[],
        audio=AudioSettingsModel(
            instrument_input_channel=3, monitor_output_left=3, monitor_output_right=4
        ),
    )
    device = SimpleNamespace(
        name="Interface",
        index=0,
        max_input_channels=4,
        max_output_channels=6,
        host_api="Test",
    )

    class Model:
        info = {"controls": [], "size_selection": False}

        def __init__(self, *args):
            pass

        def calibration(self, *args):
            return 2, 0.5

        def process(self, x):
            return x * 3

        def parameters(self, values):
            pass

        def close(self):
            pass

    monkeypatch.setattr(playback, "NativeModel", Model)
    outputs = []
    worker = PlayWorker("unused.nam", device, project)
    worker.settings.update(source="model", output_db=0)

    class Stream:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]

        def __enter__(self):
            frames = 4800
            incoming = np.zeros((frames, 4), dtype=np.float32)
            incoming[:, 2] = 0.1
            incoming[:, 0] = 0.2
            for source, block_count in (("model", 10), ("gear", 1)):
                worker.settings = {**worker.settings, "source": source}
                blocks = []
                for _ in range(block_count):
                    outgoing = np.empty((frames, 6), dtype=np.float32)
                    self.callback(incoming, outgoing, frames, None, False)
                    blocks.append(outgoing)
                outputs.append(np.concatenate(blocks))
            worker.stopping.set()
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(sounddevice, "Stream", Stream)
    errors = []
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors
    np.testing.assert_allclose(outputs[0][-1, 0], 0.1, atol=1e-6)
    assert np.max(outputs[0][:, 2]) > 0.05  # Model signal reached the monitor.
    np.testing.assert_allclose(outputs[0][-1, 2:4], 0, atol=1e-6)  # Its DC decayed.
    assert outputs[1][-1, 2] == pytest.approx(0.2)
    for output in outputs:
        assert not output[:, [1, 4, 5]].any()
        np.testing.assert_array_equal(output[:, 2], output[:, 3])


def test_compare_uses_plugin_weight_update_cadence_while_controls_move(tmp_path):
    require_native()
    torch.manual_seed(151)
    model = HyperA2.init_from_config(dict(
        sample_rate=48000,
        params=[dict(name="Gain", min=0, max=10, default=5)],
        hypernet=dict(hidden_sizes=[4], mode="full"),
    )).eval()
    with torch.no_grad():
        for size in model.sizes:
            model.branch(size)._hypernet._final.weight.normal_(0, 0.02)
    export_parametric(model, tmp_path)
    x = np.random.default_rng(34).normal(0, .15, 16000).astype(np.float32)
    movement = 1500
    first_update_after = 4800  # The plugin's fixed cadence is 100 ms at 48 kHz.

    def render(next_change, lite, move=True):
        native = NativeModel(tmp_path / "model.pnam", block_size=257, lite=lite)
        try:
            result = [native.process(x[:movement])]
            if move:
                native.parameters([10.0])
            result.append(native.process(x[movement:next_change]))
            if move:
                native.parameters([0.0])
            result.append(native.process(x[next_change:]))
            return np.concatenate(result)
        finally:
            native.close()

    for lite in (False, True):
        early = render(movement + 1100, lite)
        scheduled = render(movement + first_update_after, lite)
        stationary = render(movement + first_update_after, lite, move=False)
        np.testing.assert_allclose(early, scheduled, atol=3e-6, rtol=3e-5)
        assert abs(early[movement] - stationary[movement]) < 5e-5
        assert np.max(np.abs(early - stationary)) > 1e-4


@pytest.mark.parametrize("lite", [False, True])
def test_native_static_a2_matches_python_at_irregular_block_sizes(tmp_path, lite):
    require_native()
    from nam.models.parametric import bake

    torch.set_num_threads(1)
    torch.manual_seed(321)
    model = HyperA2.init_from_config(dict(
        sample_rate=48000,
        params=[dict(name="Gain", type="continuous", min=0, max=10, default=5)],
        hypernet=dict(hidden_sizes=[4], mode="full"),
    )).eval()
    size = "lite" if lite else "full"
    fixed = bake(model.branch(size), [5.0]).eval()
    fixed.export(tmp_path, basename="static")
    x = np.random.default_rng(38).normal(0, 0.1, 997).astype(np.float32)
    native = NativeModel(tmp_path / "static.nam", block_size=73)
    try:
        # Non-aligned blocks exercise the vector tails, too.
        chunks = [x[:1], x[1:32], x[32:129], x[129:]]
        actual = np.concatenate([native.process(chunk) for chunk in chunks])
        with torch.no_grad():
            expected = fixed(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    finally:
        native.close()
