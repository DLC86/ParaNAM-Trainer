from paranam.vulkan_esr_policy import ESRPlacement


def test_slow_cpu_probes_gpu_and_returns_after_recovery():
    p = ESRPlacement()
    assert p.use_cpu(False) and p.use_cpu(True)
    assert p.observe_cpu(False, 2, 10) is None
    assert p.observe_cpu(False, 3, 10) == "GPU probe"
    assert not p.use_cpu(False) and p.use_cpu(True)
    for _ in range(5):
        assert not p.use_cpu(False)
        assert p.observe_gpu(False, .5) is None
    assert p.use_cpu(False)
    assert p.observe_cpu(False, .1, 10) == "CPU"
    assert p.use_cpu(False)


def test_gpu_probe_not_kept_if_slower_than_cpu_wait():
    p = ESRPlacement()
    assert p.observe_cpu(True, 12, 10) == "GPU probe"
    assert not p.use_cpu(True)
    assert p.observe_gpu(True, 15) == "CPU"
    for _ in range(5):
        assert p.use_cpu(True)
        assert p.observe_cpu(True, 12, 10) is None
    assert p.observe_cpu(True, 12, 10) == "GPU probe"


def test_cpu_wait_jitter_does_not_trigger_fallback():
    p = ESRPlacement()
    for _ in range(20):
        assert p.use_cpu(False)
        assert p.observe_cpu(False, .01, 1) is None
