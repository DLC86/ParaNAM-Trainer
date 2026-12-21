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


def test_live_recheck_film_and_trainable_ir(monkeypatch):
    from paranam import fast_cpu_training as training

    # A stable speed advantage must permit the candidate, but disagreement
    # in the IR tail or shared FiLM derivative must retain the old engines.
    # No actual optimizer step is allowed, including for GPU-resident FiLM.
    for architecture, waveform, spectral, active in (
        ("ir", "mse", 0., (0, 1)),
        ("ir", "dual_file_esr", 0., (1,)),
        ("ir", "dual_file_esr", .0005, (0,)),
        ("film-cpu", "dual_file_esr", .0005, (0, 1)),
        ("film-gpu", "mse", 0., (1,)),
        ("film-gpu", "dual_file_esr", .0005, (0,)),
    ):
        for mismatch in (False, True):
            taps = 16 if architecture == "ir" else 0
            is_film = architecture.startswith("film")
            context = 6346 + max(0, taps-1)
            frames, batch = 32, 2
            weights = [np.ones(20+taps, np.float32), np.ones(30+taps, np.float32)]
            moments = [(np.full_like(w, .1), np.full_like(w, .2)) for w in weights]
            snapshot = [a.copy() for a in [*weights, *(x for mv in moments for x in mv)]]
            model = SimpleNamespace(ir_taps=taps, film=is_film, context=context,
                                    forward=lambda _: weights, backward=lambda g: [sum(np.sum(x) for x in g)])
            candidate = SimpleNamespace(batch=batch, devices=[0, 1], sizes=[1, 1],
                                        single_submit=False, split_submit=False,
                                        spectral=[object(), object()] if spectral else [None,None],
                                        active_sides=active)
            pair = SimpleNamespace(**vars(candidate))
            pair.clone_partition = lambda _: candidate
            pair.balance_proposal = lambda: None
            audio = training.Audio(model, frames)
            audio.active_sides, audio.gpu = active, pair
            calls = []
            def acoustic(probe, w):
                calls.append(probe.gpu)
                assert probe is not audio
                results = [np.ones_like(v) if i in active else np.zeros_like(v)
                           for i, v in enumerate(w)]
                if mismatch and probe.gpu is candidate:
                    results[active[-1]][-1] += 10.
                return results
            def mse(probe, w, x, y, multiplier, pool):
                assert waveform == "mse"
                return acoustic(probe, w)
            def recipe(pool, probe, w, x, y, learning, energies, synthetic,
                       mse_scale, spectral_weight, reduction, spectral_scale, **kw):
                assert waveform != "mse" and spectral_weight == spectral
                return acoustic(probe, w)
            monkeypatch.setattr(training.Audio, "gpu_mse_gradients", mse)
            monkeypatch.setattr(training, "parametric_gradients", recipe)
            # Use the real numerical guard and deterministic timing data.
            def measure(call):
                result = call()
                return result, .5 if calls[-1] is candidate else 1.
            monkeypatch.setattr(tune, "measure", measure)
            released = []
            film_net = None
            if architecture == "film-gpu":
                film_net = SimpleNamespace(forward=model.forward,
                    backward=lambda *g: sum(np.sum(x*x) for x in g),
                    release=lambda: released.append(True),
                    update=lambda *a: (_ for _ in ()).throw(AssertionError("probe updated Adam")))
            signal = np.zeros(context+frames*batch, np.float32)
            train = [(signal, signal, np.ones(1, np.float32))]
            with tune.native_cache_scope():
                result = training.rebalance_training(audio, model, moments, {}, None, train,
                    [(0, 0), (0, frames)], None, None, None, spectral,
                    {"waveform_loss": waveform}, [1.], [1.], [1.], 1., set(), True, True,
                    waveform, recheck=True, film_net=film_net)
            assert audio.gpu is pair  # only the caller may replace live engines
            assert any(g is candidate for g in calls)
            if mismatch:
                assert result is None
            else:
                assert result[0] is candidate
            if film_net is not None:
                assert released == [True]
            for a,b in zip([*weights, *(x for mv in moments for x in mv)], snapshot):
                np.testing.assert_array_equal(a,b)


def test_live_arithmetic_retry_keeps_storage_and_overrides(monkeypatch):
    from paranam.fast_cpu_training import live_arithmetic_candidates
    from paranam import vulkan_model
    import os
    flags = 1 | 2 | 4 | 8
    for name in ("PARANAM_VULKAN_PACKED","PARANAM_VULKAN_COOP"):
        monkeypatch.delenv(name, raising=False)
    pair = SimpleNamespace(active_sides=(1,), devices=None, device_index=0,
        scales=(.01,.01), frames=8192, batch=16, activation="LeakyReLU",
        ir_taps=0, channels=(3,8), spectral=[None,None], split_submit=False,
        _side_engines=lambda _: [SimpleNamespace(precision_flags=flags)])
    assert live_arithmetic_candidates(pair) == (True, False)
    clone = vulkan_model.VulkanPair.clone_partition
    def make(*a, **kw):
        assert os.environ["PARANAM_VULKAN_FP16"] == "1"
        assert os.environ["PARANAM_VULKAN_PACKED"] == "0"
        assert os.environ["PARANAM_VULKAN_COOP"] == "0"
        return SimpleNamespace(split_submit=False,
            _side_engines=lambda _: [SimpleNamespace(precision_flags=flags & ~(8|16|32))])
    monkeypatch.setattr(vulkan_model, "VulkanPair", make)
    result = clone(pair,None,conventional=True)
    assert result._side_engines(1)[0].precision_flags == 7
    assert "PARANAM_VULKAN_PACKED" not in os.environ
    assert "PARANAM_VULKAN_COOP" not in os.environ
    monkeypatch.setenv("PARANAM_VULKAN_PACKED","2")
    assert live_arithmetic_candidates(pair) == (False,)
    import pytest
    with pytest.raises(RuntimeError, match="explicit arithmetic override"):
        clone(pair,None,conventional=True)
    assert os.environ["PARANAM_VULKAN_PACKED"] == "2"


def test_disabled_native_policy_no_timed_trials(monkeypatch):
    import os
    from paranam.fast_cpu_training import _native_autotune_policy
    from paranam import native_autotune as tune
    monkeypatch.setenv("PARANAM_NATIVE_AUTOTUNE","1")
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","2")
    monkeypatch.delenv("PARANAM_VULKAN_HEURISTIC",raising=False)
    def trial(_):
        raise AssertionError("disabled autotuning must not measure")
    with _native_autotune_policy({"fast_cpu_autotune":False}):
        assert not tune.enabled()
        assert os.environ["PARANAM_VULKAN_AUTOTUNE"]=="0"
        assert os.environ["PARANAM_VULKAN_BALANCE"]=="0"
        assert os.environ["PARANAM_VULKAN_HEURISTIC"]=="1"
        assert tune.choose("vulkan-test",[],"safe",["fast"],trial)==("safe",{})
    assert tune.enabled() and os.environ["PARANAM_VULKAN_AUTOTUNE"]=="2"
    assert "PARANAM_VULKAN_HEURISTIC" not in os.environ

def test_mixed_reuse_budget_bounds_shuffled_geometry_and_rejections():
    budget=tune.MixedReuseBudget()
    for i in range(100):
        assert not budget.claim((i,False),1,16)  # too little reuse
    shape=((0,1,8),(0,2,4))
    key=(shape,False)
    assert not budget.claim(key,4,16)
    assert not budget.claim(key,4,16)
    assert budget.claim(key,4,16)
    for i in range(100):
        assert not budget.claim((i,True),8,16)
    assert not budget.claim(key,4,16)


def test_periodic_multi_gpu_audit_uses_worker_cooldown():
    watch=tune.ThroughputWatch()
    checks=[n for n in range(1,86) if watch.observe(143.,periodic=True)]
    assert checks==[5,25,45,65,85]


def test_vulkan_probe_scope_skips_recursive_native_tuning(monkeypatch):
    import os
    monkeypatch.setenv("PARANAM_VULKAN_AUTOTUNE","2")
    monkeypatch.delenv("PARANAM_VULKAN_HEURISTIC",raising=False)
    with tune.vulkan_probe_scope():
        assert os.environ["PARANAM_VULKAN_AUTOTUNE"]=="0"
        assert os.environ["PARANAM_VULKAN_HEURISTIC"]=="1"
    assert os.environ["PARANAM_VULKAN_AUTOTUNE"]=="2"
    assert "PARANAM_VULKAN_HEURISTIC" not in os.environ


def test_full_step_probe_restores_params_and_moments_even_on_failure():
    arrays=[np.array([.5, .25],np.float32),np.array([.1,.2],np.float32)]
    initial=[x.copy() for x in arrays]
    releases=[]
    def release():
        releases.append(True)
    def run():
        for v in arrays:
            v+=1.
    output=tune.isolated_optimizer_probe(arrays,run,release)
    for result,original,value in zip(output,initial,arrays):
        np.testing.assert_array_equal(result,original+1.)
        np.testing.assert_array_equal(value,original)
    import pytest
    def fail():
        run()
        raise RuntimeError("failed probe")
    with pytest.raises(RuntimeError,match="failed probe"):
        tune.isolated_optimizer_probe(arrays,fail,release)
    for a,b in zip(arrays,initial):
        np.testing.assert_array_equal(a,b)


def test_legacy_profile_and_ablation_do_not_override_user_settings(monkeypatch):
    pair=SimpleNamespace(device="NVIDIA GeForce RTX 4060",devices=None)
    profiles=dict((name,(options,submit)) for name,options,submit in tune.vulkan_audit_profiles(pair))
    legacy,submit=profiles["legacy-kernels"]
    assert legacy["PARANAM_VULKAN_WGRAD_SPLIT_C8"]=="0"
    assert legacy["PARANAM_VULKAN_WEIGHT_LAYOUT_C8"]=="1"
    assert legacy["PARANAM_VULKAN_GATHER_FUSED"]=="0" and submit=="sync"
    monkeypatch.setenv("PARANAM_VULKAN_WGRAD_SPLIT_C8","1")
    assert "legacy-kernels" not in [n for n,_,_ in tune.vulkan_audit_profiles(pair)]
    report=[{"width":"Full","config":{"split":False,"weight_layout":True,"dx_wg":64,"fused_ola":1}}]
    frozen=tune.report_profile(report,(3,8))
    assert "PARANAM_VULKAN_WGRAD_SPLIT_C8" not in frozen
    assert frozen["PARANAM_VULKAN_WEIGHT_LAYOUT_C8"]=="1"
    merged=tune.merge_profile(frozen,{"PARANAM_VULKAN_DX_WG":"128"})
    assert "PARANAM_VULKAN_DX_WG_C8" not in merged
    assert merged["PARANAM_VULKAN_DX_WG"]=="128"
