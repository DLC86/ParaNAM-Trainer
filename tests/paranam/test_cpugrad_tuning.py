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
    assert rec["options"] == ["resident_audio_half"]
    assert editor.save("vulkan", profile, {(rec["kind"], rec["key"]): [1, 32, 1]})
    assert opt.gpu_benchmark_options(8192, 16, 8, True, "Test GPU", None)["resident_audio_half"] is True
    assert opt.gpu_tuning(8192, 16, 8, True, "Test GPU", None) == (True, 32)
    path = tmp_path / "profile.json"
    portable.export_profile("vulkan", path)
    assert json.loads(path.read_text())["native"] == []
    opt.reset()
    assert portable.import_profile(path) == "vulkan"
    assert opt.gpu_tuning(8192, 16, 8, True, "Test GPU", None) == (True, 32)
    assert opt.gpu_benchmark_options(8192, 16, 8, True, "Test GPU", None)["resident_audio_half"] is True


def test_packed_cases_use_factory_presets(monkeypatch):
    from paranam import packed_tuning as packed
    from types import SimpleNamespace
    seen = []
    def work(name):
        batch, options = packed.defaults(name)
        return SimpleNamespace(name=name, batch=batch, frames=options["ny"])
    def cpu(w):
        seen.append((w.name, "cpu", w.frames, w.batch))
        return {"packed":True, "workload":w.name}, None
    def gpu(w, row, ref, device, half):
        seen.append((w.name, half, w.frames, w.batch))
        return dict(row, gpu_status="measured", half=half)
    monkeypatch.setattr(packed, "Workload", work)
    monkeypatch.setattr(packed, "cpu_case", cpu)
    monkeypatch.setattr(packed, "gpu_case", gpu)
    rows = tuning.run(True, allow_missing_gpu=True, frames=4096, batch=4)
    assert len(rows) == 6
    assert seen == [
        ("static","cpu",8192,16), ("static",False,8192,16), ("static",True,8192,16),
        ("hyper","cpu",8192,16), ("hyper",False,8192,16), ("hyper",True,8192,16),
        ("film","cpu",8192,16), ("film",False,8192,16), ("film",True,8192,16)]
    assert len(tuning.run(False)) == 3


def test_packed_search_confirms_combined_choices(monkeypatch):
    from paranam import packed_tuning as packed
    def compare(work, base, candidate, reference, device, half, *, final=False, reverse=False):
        score = 100 - 10*sum(candidate.values())
        faster = score < 100 - 10*sum(base.values())
        return faster, {"status":"eligible" if faster else "below_margin",
                        "candidate_ms":score, "baseline_ms":100-10*sum(base.values())}
    monkeypatch.setattr(packed, "compare", compare)
    monkeypatch.setattr(packed, "measure", lambda work, cfg, *a, **k:
                        dict(step_ms=100-10*sum(cfg.values()), stable=True, state=[np.ones(2)]))
    from paranam import native_autotune
    monkeypatch.setattr(native_autotune, "equivalent", lambda *a: True)
    result, reports, history = packed.search(None, {"a":False,"b":False},
             [("a",[{"a":True}]),("b",[{"b":True}])], None)
    assert result == {"a":True,"b":True}
    assert any(r["option"] == "final" for r in history)
    def reject_final(*args, **kwargs):
        return (False, {"status":"unstable"}) if kwargs.get("final") else compare(*args, **kwargs)
    monkeypatch.setattr(packed, "compare", reject_final)
    result, _, _ = packed.search(None, {"a":False,"b":False},
             [("a",[{"a":True}]),("b",[{"b":True}])], None)
    assert result == {"a":False,"b":False}


def test_packed_profile_shares_widths_and_geometry(monkeypatch, tmp_path):
    from paranam import hardware_profile_editor as editor
    from paranam import hardware_profile_io as portable
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("PARANAM_CPUGRAD_TUNING", raising=False)
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, "host", "engine"])
    row = dict(packed=True, channels=8, frames=8192, batch=16, threads=8, half=True,
               device="Test GPU", device_index=None, gpu_status="measured", workload="hyper",
               cpu_step_ms=10., cpu_epoch_s=2., gpu_epoch_s=1., uniform=True, max_sums=32,
               host_threads=4, step_options={"resident":True})
    with __import__("tempfile").TemporaryDirectory() as folder:
        opt._publish("vulkan", [row], folder, engine="cpugrad")
    for width in (3,8):
        assert opt.gpu_tuning(4096, 8, width, True, "Test GPU", None, workload="hyper") == (True,32)
        assert opt.gpu_host_threads(4096, 8, width, True, "Test GPU", None, workload="hyper") == 4
        assert opt.gpu_benchmark_options(4096,8,width,True,"Test GPU",None,workload="hyper") == {"resident":True}
    assert opt.gpu_tuning(8192,16,8,False,"Test GPU",None,workload="hyper") is None
    profile = opt.load("vulkan")
    rec, = editor.records("vulkan",profile)
    assert rec["label"].startswith("GPU HyperA2")
    values = rec["values"][:]
    values[-1] = 2
    assert editor.save("vulkan",profile,{(rec["kind"],rec["key"]):values})
    assert opt.gpu_host_threads(8192,16,3,True,"Test GPU",None,workload="hyper") == 2
    file = tmp_path / "packed.json"
    portable.export_profile("vulkan", file)
    opt.reset()
    assert portable.import_profile(file) == "vulkan"
    assert opt.gpu_host_threads(8192,16,8,True,"Test GPU",None,workload="hyper") == 2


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
    assert parametric["options"] == ["resident", "resident_audio_half", "hyper"]
    geometry = (8192, 16, 8, True, "Test GPU", None)
    assert opt.gpu_benchmark_options(*geometry, workload="film") == {}
    assert editor.save("vulkan", profile, {(parametric["kind"], parametric["key"]): [1, 32, 1, 1, 0]})
    assert opt.gpu_benchmark_options(*geometry) == {"resident": True}
    assert opt.gpu_benchmark_options(*geometry, workload="hyper") == {"resident": True, "resident_audio_half": True, "hyper": False}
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


def test_upstream_reference_configs_and_bounded_search(monkeypatch):
    from paranam import packed_tuning as packed, native_autotune
    from types import SimpleNamespace
    _, static = packed.defaults("static")
    assert static["weight_decay"] == 0 and not static["gradient_clipping"]
    assert static["mrstft_spectral_convergence"] is False
    for name in ("hyper", "film"):
        _, options = packed.defaults(name)
        assert options["weight_decay"] == 4e-5 and options["gradient_clipping"]
        assert options["check_nonfinite_gradients"] and options["mrstft_spectral_convergence"]
        assert options["dual_pre_emphasis"] == 0 and options["ny"] == 8192
    for name in packed.WORKLOADS:
        work = SimpleNamespace(name=name, batch=16)
        cfg = packed.gpu_reference(work, {})
        assert cfg["arithmetic"] == "conventional" and cfg["reuse"] and cfg["resident"]
        assert cfg["spectra_cache"] == cfg["cpu_validation"] == (name == "static")
        assert cfg["uniform"] is True
        assert not any(cfg[k] for k in ("adam", "hyper", "film", "double_buffer", "parametric_resident"))
    calls = []
    def measure(work, cfg, *a, **k):
        calls.append(cfg)
        return dict(step_ms=10., stable=True, state=[])
    monkeypatch.setattr(packed, "measure", measure)
    monkeypatch.setattr(native_autotune, "equivalent", lambda *a: True)
    groups = [("a", [{"a":i} for i in range(1,30)])]
    cfg, _, history = packed.search(None, {"a":0}, groups, [], budget=100.)
    assert cfg == {"a":0}
    assert len(history) == packed.MAX_CANDIDATES
    assert len(calls) == 2 * packed.MAX_CANDIDATES


def test_reset_uses_reference_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("PARANAM_FAST_CPU_REUSE_ACTIVATIONS", raising=False)
    monkeypatch.delenv("PARANAM_FAST_CPU_PREFETCH", raising=False)
    monkeypatch.delenv("PARANAM_CPUGRAD_CPU_AMX", raising=False)
    opt.reset()
    opt.cpu_choices({}, 8192, 16, 8, "native-audiofft", {}, workload="static")
    import os
    assert os.environ["PARANAM_FAST_CPU_REUSE_ACTIVATIONS"] == "0"
    assert os.environ["PARANAM_FAST_CPU_PREFETCH"] == "0"
    assert opt.reference_gpu_options("static")["spectra_cache"]
    assert not opt.reference_gpu_options("hyper")["spectra_cache"]


def test_edit_reference_without_benchmark(monkeypatch, tmp_path):
    from paranam import gpugrad_model as gpu, hardware_profile_editor as editor
    from paranam import hardware_profile_io as portable
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("PARANAM_CPUGRAD_TUNING", raising=False)
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, "host", "engine"])
    monkeypatch.setattr(gpu, "device_name", lambda *a: "Test GPU")
    monkeypatch.setattr(gpu, "cpu_library_path", lambda *a: "baseline")
    monkeypatch.setattr(gpu, "_library", lambda *a: type("Lib", (), {"has":lambda self,k:False})())
    p = opt.reference_profile("vulkan")
    assert len(editor.records("vulkan", p)) == 6 and opt.load("vulkan") is None
    assert len(editor.records("cpu", opt.reference_profile("cpu"))) == 3
    r = editor.records("vulkan",p)[0]
    values = r["values"][:]
    assert all(record["values"][0] == 1 for record in editor.records("vulkan", p))
    values[0] = 0
    assert editor.save("vulkan",p,{(r["kind"],r["key"]):values})
    assert opt.gpu_tuning(8192,16,8,False,"Test GPU",None) == (False,0)
    assert opt.benchmark_device({}, "Test GPU") is None
    file = tmp_path / "reference.json"
    portable.export_profile("vulkan",file)
    opt.reset()
    assert portable.import_profile(file) == "vulkan"
    assert opt.gpu_tuning(8192,16,8,False,"Test GPU",None) == (False,0)
    opt.reset()
    assert opt.load("vulkan") is None


def test_warmup_requires_plateau(monkeypatch):
    from paranam import packed_tuning as packed
    clock = [0.]
    values = iter([20., 15., 11., 10., 10.1, 10.2])
    def block(trial, duration):
        clock[0] += .5
        return next(values)
    monkeypatch.setattr(packed.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(packed, "timed_block", block)
    assert packed.warmup(None, minimum=2., maximum=5.)
    assert clock[0] == 3.


def test_packed_gpu_search_tests_resident_host_prefetch_and_companions():
    from types import SimpleNamespace
    from paranam import packed_tuning as packed
    work = SimpleNamespace(name="hyper", template={})
    base = packed.gpu_reference(SimpleNamespace(name="hyper", batch=16), {})
    groups = dict(packed.gpu_groups(work, base, dict(shared_context=True, conditioner=True,
                                                    gpu_adam_coupled=True, prefetch=True)))
    assert groups["uniform"] == [{"uniform":False}]
    assert groups["gpu_companions"] == [{"hyper":True, "adam":True}]
    assert groups["prefetch"] == [{"prefetch":True}]
    candidate = {**base, **groups["prefetch"][0]}
    assert candidate["resident"] and candidate["shared_context"]
    assert not candidate["double_buffer"]



def test_resident_audio_precision_is_editable_without_measurement(monkeypatch):
    from types import SimpleNamespace
    from paranam import gpugrad_model as gm, hardware_profile_editor as editor
    pair = SimpleNamespace(benchmark_options={"resident_audio_half": True},
                           lib=SimpleNamespace(has=lambda name: name == "pnam_gpu_set_training_data_fp16"))
    assert gm.resident_audio_dtype(pair) == np.dtype(np.float16)
    pair.benchmark_options["resident_audio_half"] = False
    assert gm.resident_audio_dtype(pair) == np.dtype(np.float32)
    assert opt.reference_gpu_options("hyper")["resident_audio_half"] is False
    record = {"kind": "cpugrad-gpu", "options": ["resident_audio_half"]}
    assert editor.fields(record)[2] == ("Resident audio precision", ((None, "Default"), (0, "FP32"), (1, "FP16")))
