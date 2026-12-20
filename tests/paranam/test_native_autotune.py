import numpy as np
from types import SimpleNamespace
from paranam import native_autotune as tune


def test_persistent_guarded_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_AUTOTUNE_CACHE",str(tmp_path))
    def trial(choice):
        return np.array([3. if choice=="wrong" else 1.]), {"normal":1.,"wrong":.1,"fast":.5,"near":.49}[choice]
    selected,times=tune.choose("test",[123],"normal",["wrong","fast","near"],trial)
    assert selected=="fast" and "wrong" not in times
    assert tune.choose("test",[123],"normal",["wrong","fast","near"],lambda _:1/0)==("fast",{})
    assert tune.cached("test",[321],["fast"]) is None
    assert tune.cached("test",[123],["normal"]) is None


def test_invalid_result_and_cache_disabled(tmp_path,monkeypatch):
    monkeypatch.setenv("PARANAM_AUTOTUNE_CACHE","0")
    selected,_=tune.choose("test",[1],"normal",["nonfinite"],
        lambda c:(np.array([np.nan if c=="nonfinite" else 1.]),.1 if c=="nonfinite" else 1.))
    assert selected=="normal"
    assert tune.cached("test",[1],["normal"]) is None


def test_live_partition_hysteresis():
    from paranam.vulkan_model import VulkanPair
    pair=SimpleNamespace(batch=8,devices=[0,1],sizes=[4,4],balance_samples=[[4.,12.]]*12)
    assert VulkanPair.balance_proposal(pair)==[6,2]
    pair.balance_samples=[[10.,10.1]]*12
    assert VulkanPair.balance_proposal(pair) is None
