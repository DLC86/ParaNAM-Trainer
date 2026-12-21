import numpy as np
from types import SimpleNamespace
from paranam import native_autotune as tune


def test_job_scoped_guarded_choice(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    monkeypatch.setenv("PARANAM_AUTOTUNE_CACHE",str(tmp_path))
    def trial(choice):
        return np.array([3. if choice=="wrong" else 1.]), {"normal":1.,"wrong":.1,"fast":.5,"near":.49}[choice]
    with tune.native_cache_scope():
        directory=Path(os.environ["PARANAM_VULKAN_TUNE_CACHE_DIR"])
        selected,times=tune.choose("test",[123],"normal",["wrong","fast","near"],trial)
        assert selected=="fast" and "wrong" not in times
        assert tune.choose("test",[123],"normal",["wrong","fast","near"],lambda _:1/0)==("fast",{})
        assert tune.cached("test",[321],["fast"]) is None
        (directory/"test.tune").write_text("no persistence")
    assert not directory.exists()
    with tune.native_cache_scope():
        assert tune.cached("test",[123],["fast"]) is None
    assert not list(tmp_path.iterdir())


def test_invalid_result_and_cache_disabled(tmp_path,monkeypatch):
    monkeypatch.setenv("PARANAM_AUTOTUNE_CACHE","0")
    with tune.native_cache_scope():
        selected,_=tune.choose("test",[1],"normal",["nonfinite"],
            lambda c:(np.array([np.nan if c=="nonfinite" else 1.]),.1 if c=="nonfinite" else 1.))
        assert selected=="normal"
        assert tune.cached("test",[1],["normal"]) is None


def test_balanced_compare_rejects_order_bias(monkeypatch):
    # Equal kernels, clock ramps up after the baseline and then stabilizes.
    times=iter([1.2,1.1,1.,1.,1.,1.,1.,1.,1.])
    with tune.native_cache_scope():
        winner,_=tune.choose("test",[],"old",["new"],lambda c:(np.ones(1),next(times)))
        assert winner=="old"


def test_unstable_comparison_not_cached():
    with tune.native_cache_scope():
        times=iter([1.,1.,.5,.9,1.,1.,.5,.9,1.])
        winner,_=tune.choose("test",[],"old",["new"],lambda c:(np.ones(1),next(times)))
        assert winner=="old"
        assert tune.cached("test",[],["old"]) is None


def test_throughput_watch():
    watch=tune.ThroughputWatch()
    assert [watch.observe(137) for _ in range(5)]==[False]*4+[True]
    assert not any(watch.observe(137) for _ in range(19))
    assert not watch.observe(148)
    assert not watch.observe(148)
    assert watch.observe(148)
    assert not watch.observe(148)


def test_live_partition_hysteresis():
    from paranam.vulkan_model import VulkanPair
    pair=SimpleNamespace(batch=8,devices=[0,1],sizes=[4,4],balance_samples=[[4.,12.]]*12)
    assert VulkanPair.balance_proposal(pair)==[6,2]
    pair.balance_samples=[[10.,10.1]]*12
    assert VulkanPair.balance_proposal(pair) is None
