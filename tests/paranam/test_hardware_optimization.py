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
