import json

import numpy as np
import pytest

from paranam import cpugrad_tuning as tuning
from paranam import hardware_optimization as opt
from paranam import fast_cpu_options as devices


def test_tuning_decisions_and_epoch_estimate():
    assert tuning.choose_uniform(100, 97) is True
    assert tuning.choose_uniform(100, 99) is False
    assert tuning.choose_limit({0: 100, 32: 89}) == 32
    assert tuning.choose_limit({0: 100, 32: 95}) == 0
    assert tuning.choose_limit({0: None, 32: 1}) == 0
    assert tuning.epoch_seconds(10, 100, 1, True) > tuning.epoch_seconds(10, 100, 2, True)


def test_signal_and_window_alignment():
    n = 2048
    data = tuning.signal(5*n + tuning.gpu.RECEPTIVE_FIELD)
    np.testing.assert_array_equal(data, tuning.signal(len(data)))
    x, y = tuning.batches(data, n, 2, 4)[0]
    np.testing.assert_array_equal(y, x[:, tuning.gpu.RECEPTIVE_FIELD:])


@pytest.mark.parametrize("gpu_status", ["measured", "unavailable"])
def test_combined_benchmark_reuses_cpu_measurements(monkeypatch, tmp_path, gpu_status):
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("PARANAM_VULKAN_DEVICES", raising=False)
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, "host", "engine"])
    calls = []

    def measure(use_gpu, devices, *, allow_missing_gpu, frames, batch):
        calls.append((use_gpu, devices, allow_missing_gpu, frames, batch))
        return [dict(channels=c, frames=frames, batch=batch, threads=8, half=half,
                     cpu_step_ms=10., cpu_validation_ms=5., cpu_epoch_s=2.,
                     gpu_status=gpu_status)
                for c in (3, 8) for half in (False, True)]

    monkeypatch.setattr(tuning, "run", measure)
    assert opt.run(frames=48000, batch=8) == 0
    assert calls == [(True, None, True, 48000, 8)]
    assert [row["channels"] for row in opt.load("cpu")["results"]] == [3, 8]
    profile = opt.load("vulkan")
    if gpu_status == "measured":
        assert len(profile["results"]) == 4
    else:
        assert profile is None


def test_auto_uses_complete_matching_benchmark(monkeypatch, tmp_path):
    from paranam.fast_cpu_training import effective_engine
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, "host", "engine"])
    monkeypatch.setattr(devices, "_automatic_gpu_name", lambda: "Test GPU")
    prefs = {"device": "auto", "batch_size": 16, "advanced_training": {"ny": 8192}}
    assert devices.resolve_automatic_device(prefs) == "gpu"
    rows = [dict(channels=c, frames=8192, batch=16, half=True, device="Test GPU",
                 device_index=None, gpu_status="measured", cpu_epoch_s=2., gpu_epoch_s=3.,
                 uniform=False, max_sums=0) for c in (3, 8)]
    with __import__("tempfile").TemporaryDirectory() as folder:
        opt._publish("vulkan", rows, folder, engine="cpugrad")
    assert devices.resolve_automatic_device(prefs) == "cpu"
    assert effective_engine(prefs["advanced_training"], "auto", prefs) == "cpu"
    assert opt.gpu_tuning(8192, 16, 3, True, "Test GPU", None) == (False, 0)
    assert opt.gpu_tuning(4096, 16, 3, True, "Test GPU", None) is None
    assert devices.resolve_automatic_device(dict(prefs, batch_size=8)) == "gpu"
    rows[1]["gpu_epoch_s"] = .1
    rows[0]["gpu_epoch_s"] = .1
    with __import__("tempfile").TemporaryDirectory() as folder:
        opt._publish("vulkan", rows, folder, engine="cpugrad")
    assert devices.resolve_automatic_device(prefs) == "gpu"
    assert effective_engine(prefs["advanced_training"], "auto", prefs) == "vulkan"
    monkeypatch.setattr(devices, "_automatic_gpu_name", lambda: None)
    assert devices.resolve_automatic_device(prefs) == "cpu"


def test_gpu_step_options_match_geometry_and_allow_explicit_overrides(monkeypatch):
    row = dict(gpu_status="measured", frames=8192, batch=16, channels=3, half=True,
               device="Test GPU", device_index=None, step_options={"level": True, "reuse": False})
    monkeypatch.setattr(opt, "load", lambda _: {"engine": "cpugrad", "results": [row]})
    for key in ("PARANAM_CPUGRAD_TUNING", "PARANAM_CPUGRAD_GPU_LEVEL",
                "PARANAM_CPUGRAD_REUSE_COMMANDS"):
        monkeypatch.delenv(key, raising=False)
    geometry = (8192, 16, 3, True, "Test GPU", None)
    row["step_options"].update(hyper=True, adam=False, prefetch="invalid")
    assert opt.gpu_benchmark_options(*geometry) == {"level": True, "reuse": False, "hyper": True, "adam": False}
    assert opt.gpu_benchmark_options(2048, *geometry[1:]) == {}
    assert opt.gpu_step_options(*geometry) == {"level": True, "reuse": False}
    assert opt.gpu_step_options(2048, *geometry[1:]) is None
    monkeypatch.setenv("PARANAM_CPUGRAD_GPU_LEVEL", "0")
    monkeypatch.setenv("PARANAM_CPUGRAD_REUSE_COMMANDS", "1")
    assert opt.gpu_step_options(*geometry) == {"level": False, "reuse": True}


def test_auto_preserved_when_loading_and_cloud_ignores_tuning(monkeypatch):
    prefs = {"device": "auto"}
    assert devices.migrate_preferences(prefs, resolve_auto=False) == []
    assert prefs["device"] == "auto"
    monkeypatch.setenv("PARANAM_CPUGRAD_TUNING", "1")
    with opt.training_profile({"device": "colab_auto"}):
        assert __import__("os").environ["PARANAM_CPUGRAD_TUNING"] == "0"
    assert __import__("os").environ["PARANAM_CPUGRAD_TUNING"] == "1"


def test_cpugrad_profile_editor_and_portable_roundtrip(monkeypatch, tmp_path):
    from paranam import hardware_profile_editor as editor, hardware_profile_io as portable
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path / "profiles"))
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, "host", "engine"])
    row = dict(channels=8, frames=8192, batch=16, threads=8, half=True,
               device="Test GPU", device_index=None, gpu_status="measured",
               cpu_step_ms=10., cpu_epoch_s=2., gpu_epoch_s=1., uniform=False, max_sums=0)
    with __import__("tempfile").TemporaryDirectory() as folder:
        opt._publish("vulkan", [row], folder, engine="cpugrad")
    profile = opt.load("vulkan")
    rec = editor.records("vulkan", profile)[0]
    assert editor.save("vulkan", profile, {(rec["kind"], rec["key"]): [1, 32]})
    assert opt.gpu_tuning(8192, 16, 8, True, "Test GPU", None) == (True, 32)
    path = tmp_path / "profile.json"
    portable.export_profile("vulkan", path)
    assert json.loads(path.read_text())["native"] == []
    opt.reset()
    assert portable.import_profile(path) == "vulkan"
    assert opt.gpu_tuning(8192, 16, 8, True, "Test GPU", None) == (True, 32)


def test_parametric_benchmark_preserves_vulkan_shape_order(monkeypatch):
    seen = []
    passes = []

    def measure(channels, train, validation, threads, use_gpu, device, *,
                frames, batch, workload, half_modes):
        seen.append((workload, channels, frames, batch, half_modes[0]))
        return [dict(workload=workload, channels=channels, frames=frames, batch=batch,
                     half=half_modes[0], device_index=device, cpu_step_ms=10., gpu_status="measured",
                     gpu_step_ms=1., recommended="gpu")]

    def isolated(workload, channels, half, device):
        assert len(seen) == 2 + 2 * (len(opt.VULKAN_CASES) - 1 + 4)
        passes.append((workload, channels, half, device))
        return {}, {}

    monkeypatch.setattr(tuning, "_benchmark_resident_parametric", lambda rows: None)
    monkeypatch.setattr(tuning, "_parametric_passes", isolated)
    monkeypatch.setattr(tuning, "tune_size", measure)
    monkeypatch.setattr(tuning, "_geometry_inputs", lambda *_: (None, None))
    monkeypatch.setattr(tuning.time, "monotonic", lambda: 0.)
    tuning.run(True, allow_missing_gpu=True, frames=4096, batch=4)
    for workload in ("hyper", "film"):
        shapes = [entry[1:] for entry in seen if entry[0] == workload]
        old = [(c, ny, batch, bool(half)) for c, ny, batch, half in opt.VULKAN_CASES if c in (3, 8)]
        assert shapes[:len(old)] == old
        assert shapes[-4:] == [(c, 4096, 4, half) for half in (False, True) for c in (8, 3)]
    assert len(set(passes)) == len(passes) == 8


def test_parametric_profiles_and_editor_choices_are_independent(monkeypatch, tmp_path):
    from paranam import hardware_profile_editor as editor
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("PARANAM_CPUGRAD_TUNING", raising=False)
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, "host", "engine"])
    row = dict(channels=8, frames=8192, batch=16, threads=8, half=True,
               device="Test GPU", device_index=None, gpu_status="measured",
               cpu_step_ms=10., cpu_epoch_s=2., gpu_epoch_s=1., uniform=False, max_sums=0)
    rows = [dict(row, workload="static", step_options={"resident": True}),
            dict(row, workload="hyper", step_options={"resident": False, "hyper": True})]
    with __import__("tempfile").TemporaryDirectory() as folder:
        opt._publish("vulkan", rows, folder, engine="cpugrad")
    profile = opt.load("vulkan")
    static, parametric = editor.records("vulkan", profile)
    assert static["label"].startswith("Static")
    assert parametric["label"].startswith("Parametric (HyperA2)")
    assert parametric["options"] == ["resident", "hyper"]
    geometry = (8192, 16, 8, True, "Test GPU", None)
    assert opt.gpu_benchmark_options(*geometry, workload="film") == {}
    assert editor.save("vulkan", profile, {(parametric["kind"], parametric["key"]): [1, 32, 1, 0]})
    assert opt.gpu_benchmark_options(*geometry) == {"resident": True}
    assert opt.gpu_benchmark_options(*geometry, workload="hyper") == {"resident": True, "hyper": False}
    assert opt.gpu_tuning(*geometry, workload="hyper") == (True, 32)


def test_audio_cache_skips_captures_outside_available_vram(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("PARANAM_VULKAN_AUDIO_CACHE_MB", raising=False)
    x, y = np.arange(10, dtype=np.float32), np.zeros(10, np.float32)
    captures = [(x, y, None), (x, y, None)]
    candidates = list(tuning.gpu.audio_cache_candidates(captures, pair=SimpleNamespace(data_budget_bytes=80)))
    block, inputs, targets = candidates[0]
    assert block.nbytes == 80
    assert tuning.gpu.cache_offsets((inputs, targets), 0, [(0, 0)], 1).tolist() == [[0, 11]]
    assert tuning.gpu.cache_offsets((inputs, targets), 1, [(1, 0)], 1) is None
    assert list(tuning.gpu.audio_cache_candidates(captures, pair=SimpleNamespace(data_budget_bytes=79))) == []


def test_cpu_isa_loader_requires_os_support_and_installed_library(monkeypatch, tmp_path):
    from paranam import gpugrad_model as gm

    base = tmp_path / gm.library_filename()
    variant = base.with_name(base.stem + "_avx512" + base.suffix)
    variant.touch()
    monkeypatch.delenv("PARANAM_CPUGRAD_LIBRARY", raising=False)
    monkeypatch.setattr(gm, "library_path", lambda: base)
    monkeypatch.setattr("paranam.fast_cpu_model._isa_supported", lambda _: False)
    assert gm.cpu_library_path("avx512") == base
    monkeypatch.setattr("paranam.fast_cpu_model._isa_supported", lambda _: True)
    assert gm.cpu_library_path("avx512") == variant
    variant.unlink()
    assert gm.cpu_library_path("avx512") == base
    monkeypatch.setenv("PARANAM_CPUGRAD_LIBRARY", str(base))
    variant.touch()
    assert gm.cpu_library_path("avx512") == base


def test_cpu_profile_keeps_saved_isa_and_explicit_overrides(monkeypatch):
    row = dict(workload="static", channels=8, frames=8192, batch=16,
               cpu_isa="baseline", cpu_isa_ms={"baseline": 2., "avx512": 1.}, cpu_amx=False)
    monkeypatch.setattr(opt, "load", lambda _: dict(engine="cpugrad", results=[row]))
    for key in ("PARANAM_CPUGRAD_CPU_ISA", "PARANAM_FAST_CPU_ISA",
                "PARANAM_CPUGRAD_CPU_AMX", "PARANAM_FAST_CPU_AMX"):
        monkeypatch.setenv(key, "auto")
        monkeypatch.delenv(key, raising=False)
    opt.cpu_choices({}, 8192, 16, 8, "native-audiofft", {})
    import os
    assert os.environ["PARANAM_CPUGRAD_CPU_ISA"] == "baseline"
    assert os.environ["PARANAM_CPUGRAD_CPU_AMX"] == "0"
    monkeypatch.setenv("PARANAM_CPUGRAD_CPU_ISA", "avx512")
    monkeypatch.setenv("PARANAM_CPUGRAD_CPU_AMX", "1")
    opt.cpu_choices({}, 8192, 16, 8, "native-audiofft", {})
    assert os.environ["PARANAM_CPUGRAD_CPU_ISA"] == "avx512"
    assert os.environ["PARANAM_CPUGRAD_CPU_AMX"] == "1"
