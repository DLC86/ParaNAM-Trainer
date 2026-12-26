import json
import os

import pytest

from paranam import hardware_optimization as opt


@pytest.fixture
def profile_root(monkeypatch, tmp_path):
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(opt, "identity", lambda backend: [1, backend, "hardware"])
    return tmp_path


def test_profile_cpu_persistent_exact_shape_and_cloud_defaults(profile_root):
    opt._publish("cpu", [dict(frames=8192,batch=16,workers=6,fft="native-pffft")])
    args = (8192,16,8,"native-audiofft",{})
    assert opt.cpu_choices({"device":"fast_cpu"},*args)==(6,"native-pffft")
    assert opt.cpu_choices({"device":"fast_cpu"},2048,*args[1:])==(8,"native-audiofft")
    for device in ("kaggle","colab","colab_auto"):
        assert opt.cpu_choices({"device":device},*args)==(8,"native-audiofft")
    assert opt.cpu_choices({"device":"fast_cpu"},*args,deterministic=True)==(8,"native-audiofft")
    opt.reset()
    assert opt.load("cpu") is None


def test_profile_native_read_only_and_cloud_isolation(profile_root, tmp_path, monkeypatch):
    folder=tmp_path/"candidate"
    folder.mkdir()
    (folder/"acoustic-test.tune").write_text("choice")
    opt._publish("vulkan", [dict(winner="calibrated")], folder)
    monkeypatch.setenv(opt.ENV_CACHE,"old")
    with opt.training_profile({"device":"vulkan"}):
        assert os.environ[opt.ENV_READONLY]=="1"
        assert (opt.root()/opt.load("vulkan")["generation"]/"acoustic-test.tune").is_file()
    assert os.environ[opt.ENV_CACHE]=="old"
    for device in ("kaggle","colab","colab_auto"):
        with opt.training_profile({"device":device}):
            assert opt.ENV_CACHE not in os.environ
            assert opt.ENV_READONLY not in os.environ
    with opt.training_profile({"device":"vulkan"},True):
        assert opt.ENV_CACHE not in os.environ
    monkeypatch.setattr(opt,"identity",lambda backend:[2,backend])
    assert opt.load("vulkan") is None


def test_retired_job_setting_never_enables_benchmarks(monkeypatch):
    from paranam.fast_cpu_training import _native_autotune_policy
    from paranam.native_autotune import enabled
    monkeypatch.setenv("PARANAM_NATIVE_AUTOTUNE","1")
    for old in (True,False,None):
        with _native_autotune_policy({"fast_cpu_autotune":old}):
            assert not enabled()
            assert os.environ["PARANAM_VULKAN_AUTOTUNE"]=="0"
    assert enabled()


def test_benchmark_gains_against_default():
    assert opt.benchmark_gains("vulkan", {"seconds": {"default": .008, "calibrated": .004},
                                           "winner": "calibrated"}) == {"Step": 100.0}
    assert opt.benchmark_gains("vulkan", {"seconds": {"default": .008},
                                           "winner": "default"}) == {"Step": 0.0}
    assert opt.benchmark_gains("cpu", {"default_workers": 8, "workers": 4,
        "worker_seconds": {"8": 2, "4": 1}, "fft": "native-pffft",
        "fft_seconds": {"native-audiofft": 2, "native-pffft": 1}}) == {"Workers": 100., "MRSTFT": 100.}
    assert opt.benchmark_gains("vulkan", {}) == {"Step": None}


@pytest.mark.parametrize("baseline,candidate,tolerance", [
    (7, 7, 1e-4),   # same conventional arithmetic
    (7, 15, 1e-3),  # packed FP16
    (7, 47, 1e-3),  # packed FP16 with FP32 accumulation
    (7, 23, 1e-3),  # cooperative matrix
    (15, 15, 1e-4), # layout-only changes within packed arithmetic
    (23, 23, 1e-4), # layout-only changes within cooperative arithmetic
    (3, 7, 1e-5),   # storage change is not an arithmetic exception
    (3, 15, 1e-5),
])
def test_vulkan_step_precision_tolerance(baseline, candidate, tolerance):
    import numpy as np
    from paranam.native_autotune import equivalent
    actual = opt.vulkan_step_tolerance(baseline, candidate)
    assert actual == tolerance
    ref = np.ones(8, dtype=np.float64)
    assert equivalent(ref * (1 + actual * .99), ref, actual)
    assert not equivalent(ref * (1 + actual * 1.01), ref, actual)
    assert not equivalent(np.full_like(ref, np.nan), ref, actual)


@pytest.mark.parametrize("flags,error,expected", [
    (7, .0005, "default"), (7, .00005, "calibrated"), (7, .0002, "default"),
    (15, .0005, "calibrated"), (47, .0005, "calibrated"), (23, .0005, "calibrated"),
    (15, .0011, "default"), (47, .0011, "default"), (23, .0011, "default"),
])
def test_offline_vulkan_step_guard_retains_precision_policy(monkeypatch, flags, error, expected):
    import numpy as np
    from paranam import native_autotune as tune
    monkeypatch.setenv("PARANAM_NATIVE_AUTOTUNE", "1")
    ref = np.ones(8)
    def trial(choice):
        return (ref, 1.) if choice == "default" else (ref * (1 + error), .5)
    choice, _ = tune.choose("offline-vulkan-step", [], "default", ["calibrated"],
        trial, cache=False, tolerance=opt.vulkan_step_tolerance(7, flags), margin=.03)
    assert choice == expected


@pytest.mark.parametrize("duration,error,status", [
    (.98, 0., "eligible"), (.995, 0., "below_margin"),
    (.5, .0011, "numerical_mismatch"), (.5, float("nan"), "numerical_mismatch"),
])
def test_complete_step_reports_rejected_modes(duration, error, status):
    import numpy as np
    reference = np.ones(8)
    def measure(engine):
        return (reference.copy(), 1.) if engine == "baseline" else (reference*(1+error), duration)
    report = opt.compare_vulkan_step("baseline", "candidate", measure, reference, .001)
    assert report["status"] == status
    assert report["observed_seconds"]["candidate"] == duration
    assert report["gradient_error"] is None if np.isnan(error) else abs(report["gradient_error"]-error)<1e-10
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("kernel_error", [0., .0005])
def test_full_step_benchmarks_all_arithmetic_and_publishes_only_winner(monkeypatch, tmp_path, kernel_error):
    import numpy as np
    from paranam import vulkan_model, native_autotune as tune
    tested = []
    # Advance only one shape, finishing all four arithmetic modes.
    clock = iter([0.,0.,4.,1000.])
    monkeypatch.setattr(opt.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(opt, "_weights", lambda c,count,rng: np.ones(count,np.float32))
    monkeypatch.setattr(vulkan_model, "physical_engine", lambda e: True)
    class Fake:
        count = 2
        device = "GPU"
        driver = "driver"
        def __init__(self,*args,**kwargs):
            path = os.environ.get(opt.ENV_CACHE)
            recording_defaults = bool(os.environ.get("PARANAM_VULKAN_RECORD_DEFAULTS"))
            if path and recording_defaults:
                from pathlib import Path
                mode = 0
                (Path(path)/"arithmetic-v3-test.tune").write_text("0")
                (Path(path)/"default-only.tune").write_text("default")
            elif path and os.environ.get(opt.ENV_READONLY) != "1":
                mode = int(os.environ["PARANAM_VULKAN_BENCHMARK_ARITHMETIC"])
                tested.append(mode)
                from pathlib import Path
                (Path(path)/"arithmetic-v3-test.tune").write_text(str(mode))
                (Path(path)/"acoustic-test.tune").write_text("tuned")
            elif path:
                from pathlib import Path
                mode = int((Path(path)/"arithmetic-v3-test.tune").read_text())
            else:
                mode = 0
            self.mode=mode
            self.is_default=path is None or recording_defaults
            from pathlib import Path
            self.tuned=bool(path and (Path(path)/"acoustic-test.tune").exists())
            self.precision_flags=[7,15,47,23][mode]
        def kernel_config(self):
            return {"precision_check": int(self.mode!=0), "tuned": self.tuned}
        def precision_errors(self):
            return {"output":0., "gradient":0.}
        def forward(self,w,x):
            return np.ones((1,2))
        def resident_step(self,*args):
            return np.ones(2)*(1.002 if self.mode==3 else
                               1.+kernel_error if self.mode==2 and self.tuned else 1.)
    monkeypatch.setattr(vulkan_model,"VulkanA2",Fake)
    # Timing is determined by the engine being measured, not by launch order.
    def measure(call):
        e=call.__defaults__[0] if call.__defaults__ else None
        # The callback closes over that engine in _vulkan.measure.
        if e is None:
            e=next(cell.cell_contents for cell in call.__closure__ if isinstance(cell.cell_contents,Fake))
        return call(), 1. if e.is_default else [1.01,.98,.85,.7][e.mode]
    monkeypatch.setattr(tune,"measure",measure)
    monkeypatch.setenv("PARANAM_VULKAN_DEVICES", "")
    # This test exercises arithmetic selection on one 16-bit shape; case
    # ordering and coverage are covered separately below.
    monkeypatch.setattr(opt, "VULKAN_CASES", ((8,8192,16,1),))
    rows=opt._vulkan(180.,tmp_path)
    assert tested==[0,1,2,3]
    assert len(rows)==1
    row=rows[0]
    assert row["winner"]=="packed_fp32_accumulation"
    assert row["precision_flags"]==47
    assert row["candidates"]["packed_fp16"]["status"]=="not_selected"
    assert row["candidates"]["cooperative_matrix"]["status"]=="numerical_mismatch"
    assert row["candidates"]["fp32"]["status"]=="below_margin"
    assert (tmp_path/"arithmetic-v3-test.tune").read_text()=="2"
    assert (tmp_path/"default-only.tune").read_text()=="default"
    packed=row["candidates"]["packed_fp32_accumulation"]
    assert bool(packed.get("kernel_fallback")) == bool(kernel_error)
    assert (tmp_path/"acoustic-test.tune").exists() == (not kernel_error)
    assert packed["kernel_errors"]["gradient"] == pytest.approx(kernel_error)
    if kernel_error:
        assert packed["fallback_kernel_errors"]["gradient"] == 0.
        assert packed["rejected_kernel_config"]["tuned"]
    assert packed["kernel_confirmation_errors"]["gradient"] == 0.
    json.dumps(rows,allow_nan=False)


def test_benchmark_ignores_kernel_overrides_and_restores_them(monkeypatch, tmp_path):
    names = ("PARANAM_VULKAN_WGRAD_ADAPTIVE_C8", "PARANAM_VULKAN_FORWARD_WG", "PARANAM_VULKAN_MRSTFT_WG",
             "PARANAM_VULKAN_PACKED")
    for name in names:
        monkeypatch.setenv(name, "64")
    seen = {}
    order = []
    deadlines = {}
    clock = [0.]
    monkeypatch.setattr(opt.time, "monotonic", lambda: clock[0])
    def benchmark(deadline, directory):
        seen.update({name: os.environ.get(name) for name in names})
        order.append("acoustic")
        deadlines["acoustic"] = deadline
        clock[0] = deadline  # acoustic shapes consume their whole budget
        return [{}]
    def dense(directory, deadline):
        order.append("dense")
        deadlines["dense"] = deadline
        return []
    monkeypatch.setattr(opt, "_vulkan", benchmark)
    monkeypatch.setattr(opt, "_dense_vulkan", dense)
    monkeypatch.setattr(opt, "_publish", lambda *args: None)
    assert opt._run_legacy("vulkan") == 0
    assert seen == dict.fromkeys(names)
    assert all(os.environ[name] == "64" for name in names)
    # Acoustic shapes run first; the dense probe keeps its reserved budget
    # at the end of the same soft deadline.
    assert order == ["acoustic", "dense"]
    assert deadlines["dense"] - deadlines["acoustic"] == pytest.approx(
        opt.DENSE_BUDGET_SECONDS, abs=1)


def test_vulkan_benchmark_cases_cover_packed_static_fp32_first():
    # Both packed branches at the default static geometry, FP32 before
    # 16-bit, ahead of every secondary shape.
    assert opt.VULKAN_CASES[:4] == ((8,8192,16,0),(3,8192,16,0),
                                    (8,8192,16,1),(3,8192,16,1))
    assert len(set(opt.VULKAN_CASES)) == len(opt.VULKAN_CASES)


def test_benchmark_clears_every_override_of_the_native_search():
    import re
    from pathlib import Path
    source = (Path(__file__).parents[2]/"native/vulkan_a2/engine.cpp").read_text(encoding="utf-8")
    knobs = re.search(r"for \(const char\* knob : \{(.*?)\}\)", source, re.S)[1]
    native = {"PARANAM_VULKAN_"+k for k in re.findall(r'"(\w+)"', knobs)}
    assert native and native <= set(opt.VULKAN_KERNEL_KNOBS)


@pytest.mark.parametrize("output_error,gradient_error,valid", [
    (.00009,.00009,True), (.00011,0.,False), (0.,.00011,False),
    (0.,float("nan"),False),
])
def test_kernel_guard_is_strict_within_any_arithmetic(output_error, gradient_error, valid):
    import numpy as np
    reference=np.ones(8)
    passed, errors=opt.kernel_step_errors(reference*(1+output_error),
                                          reference*(1+gradient_error), reference, reference)
    assert passed == valid
    json.dumps(errors,allow_nan=False)


def test_profile_survives_software_upgrade_but_not_hardware_change(profile_root, monkeypatch):
    hardware=["Windows","old","AMD64","CPU",16,"old-numpy"]
    monkeypatch.setattr(opt,"identity",lambda _: [3,hardware,[["engine","old"]]])
    opt._publish("cpu",[dict(frames=8192,batch=16,channels=[8],workers=6,fft="native-audiofft",isa="baseline")])
    upgraded=["Windows","new","AMD64","CPU",16,"new-numpy"]
    monkeypatch.setattr(opt,"identity",lambda _: [3,upgraded,[["engine","new"]]])
    assert opt.load("cpu") is not None
    upgraded[3]="Different CPU"
    assert opt.load("cpu") is None


def test_manual_cpu_profile_preserves_original_benchmark(profile_root):
    from paranam import hardware_profile_editor as editor
    opt._publish("cpu",[dict(frames=8192,batch=16,channels=[8],workers=6,fft="native-audiofft",isa="baseline")])
    p=opt.load("cpu")
    assert editor.save("cpu",p,{("cpu-case","0"):[3,"native-pffft"]})
    changed=opt.load("cpu")
    assert changed["manual"]
    assert changed["benchmark_results"][0]["workers"]==6
    args=(8192,16,8,"native-audiofft",{})
    assert opt.cpu_choices({"device":"fast_cpu"},*args,channels=[8])==(3,"native-pffft")
    assert opt.cpu_choices({"device":"kaggle"},*args,channels=[8])==(8,"native-audiofft")
    with pytest.raises(ValueError):
        editor.save("cpu",changed,{("cpu-case","0"):[99,"native-pffft"]})


def test_manual_vulkan_migrates_legacy_cache_and_keeps_old_generation(profile_root,tmp_path):
    from paranam import hardware_profile_editor as editor
    folder=tmp_path/"candidate"
    folder.mkdir()
    key="GPU|Driver|4098:123:456:8:8192:16:1:0:0:0:0:64:0:1:-1"
    vals=[1,0,0,0,0,0,64,0,64,64,0,4,1,0,0,0]
    old=folder/"acoustic-v5-123.tune"
    old.write_text('"'+key+'" '+' '.join(map(str,vals)),encoding="utf-8")
    opt._publish("vulkan",[dict(winner="default")],folder)
    p=opt.load("vulkan")
    r=editor.records("vulkan",p)[0]
    assert r["kind"]=="acoustic-v6" and r["values"]==vals+[0,0,0]
    edited=r["values"].copy()
    edited[16]=1
    assert editor.save("vulkan",p,{(r["kind"],r["key"]):edited})
    new=opt.load("vulkan")
    assert new["generation"]!=p["generation"]
    assert editor.records("vulkan",new)[0]["values"]==edited
    assert (opt.root()/p["generation"]/old.name).read_text()==old.read_text()
    with opt.training_profile({"device":"colab"}):
        assert opt.ENV_CACHE not in os.environ
    with opt.training_profile({"device":"vulkan"}):
        assert os.environ[opt.ENV_CACHE]==str(opt.root()/new["generation"])


def test_cpu_profile_portable_roundtrip_and_rejects_bad_values(profile_root, tmp_path, monkeypatch):
    from paranam import hardware_profile_io as portable
    hardware = ["Windows", "old-os-version", "AMD64", "CPU", 16, "old-numpy"]
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, hardware, [["engine", "old"]]])
    opt._publish("cpu", [dict(frames=8192,batch=16,channels=[8],workers=6,
                             fft="native-audiofft",isa="baseline")])
    path = tmp_path / "export.json"
    original = opt.load("cpu")
    portable.export_profile("cpu", path)
    opt.reset()
    assert portable.import_profile(path) == "cpu"
    restored = opt.load("cpu")
    assert restored["results"] == original["results"]
    assert restored["generation"] != original["generation"]
    assert restored["imported"] and restored["manual"]
    content = json.loads(path.read_text())
    content["profile"]["results"][0]["workers"] = 100
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        portable.import_profile(path)
    assert opt.load("cpu") == restored
    content["profile"]["results"][0]["workers"] = 6
    path.write_text(json.dumps(content))
    # An app, OS patch or NumPy update must not invalidate the profile.
    upgraded = ["Windows", "new-os-version", "AMD64", "CPU", 16, "new-numpy"]
    monkeypatch.setattr(opt, "identity", lambda _: [opt.SCHEMA, upgraded, [["engine", "new"]]])
    assert portable.import_profile(path) == "cpu"
    restored = opt.load("cpu")
    assert restored["results"] == original["results"]
    assert restored["identity"][1] == upgraded
    assert restored["source_identity"] == original["identity"]
    profile_file = profile_root / "cpu.json"
    unchanged = profile_file.read_bytes()
    # OS family, architecture, processor or CPU affinity changes are incompatible.
    for index, value in ((0, "Linux"), (2, "ARM64"), (3, "Different CPU"), (4, 8)):
        changed = upgraded.copy()
        changed[index] = value
        monkeypatch.setattr(opt, "identity", lambda _, host=changed: [opt.SCHEMA, host, [["engine", "new"]]])
        with pytest.raises(ValueError, match="does not match"):
            portable.import_profile(path)
        assert profile_file.read_bytes() == unchanged


def test_vulkan_portable_keeps_exact_keys_and_rejects_path_injection(profile_root, tmp_path, monkeypatch):
    from paranam import hardware_profile_io as portable, hardware_profile_editor as editor
    folder = tmp_path / "profile"
    folder.mkdir()
    key = "GPU|Driver|4098:123:456:8:8192:16:1:0:0:0:0:64:0:1:-1"
    values = [1,0,0,0,0,0,64,0,64,64,0,4,1,0,0,0,0,0,0]
    (folder / editor._filename("acoustic-v6",key)).write_text('"'+key+'" '+' '.join(map(str,values)))
    opt._publish("vulkan", [dict(channels=8,frames=8192,batch=16,winner="default")],folder)
    path = tmp_path / "vulkan-export.json"
    portable.export_profile("vulkan", path)
    old = opt.load("vulkan")
    monkeypatch.setattr(opt, "identity", lambda backend:[1,backend,"another computer"])
    assert portable.import_profile(path) == "vulkan"
    new = opt.load("vulkan")
    assert new["generation"] != old["generation"] and new["source_identity"] == old["identity"]
    assert editor.records("vulkan",new)[0]["key"] == key
    assert editor.records("vulkan",new)[0]["values"] == values
    assert (opt.root()/old["generation"]).is_dir()
    with opt.training_profile({"device":"vulkan"}):
        assert os.environ["PARANAM_VULKAN_VALIDATE_PROFILE"] == "1"
    content=json.loads(path.read_text())
    content["native"][0]["kind"]="../escape"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        portable.import_profile(path)
    assert opt.load("vulkan")==new
