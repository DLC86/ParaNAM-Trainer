"""Fixed upstream workload geometry and read-only benchmark publication."""
import os
import numpy as np
import pytest

from paranam import performance_benchmark as bench


def test_static_reference_geometry():
    work = bench.StaticWork(0)
    assert work.active_sides == (0,)
    assert bench.STATIC_EPOCHS == 100
    assert (work.frames, work.batch) == (8192, 16)
    x, y, _ = work.train[0]
    assert len(x) == 168 * 48000
    np.testing.assert_allclose(np.sqrt(np.mean(y*y, dtype=np.float64)), 10**(-18/20), rtol=1e-5)
    assert sum(map(len, work.batches)) == (len(x)-work.context)//8192
    assert sum(len(v[1]) for v in work.validation) == 9*48000-work.context
    assert work.waveform == "mse" and work.spectral == .0005
    assert not work.options["mrstft_spectral_convergence"]


def test_bolt_reference_geometry_and_deterministic_sampling():
    work = bench.BoltWork("hyper", (0, 1))
    assert len(work.train) == 4
    assert all(len(x) == len(y) == 30*48000 and len(p) == 3 for x, y, p in work.train)
    x, y, p = work.train[2]
    np.testing.assert_allclose(y, .5*np.tanh(5*x))
    np.testing.assert_allclose(p, [2/1.5-1, 0, 0])
    assert work.waveform == "dual_file_esr" and work.spectral == .0005
    assert work.options["hypernetwork_hidden_size"] == 16
    assert work.options["hypernetwork_rank"] == 4
    assert not work.options["condition_dilated_convolutions"]
    a, b = np.random.RandomState(1), np.random.RandomState(1)
    for n in range(10):
        first = work.batch_at(n, a)
        assert first == work.batch_at(n, b)
        assert len(first) == 16
        assert all(i == n % 4 and j % 8192 == 0 and j+8192+work.context <= len(x) for i, j in first)


def test_benchmark_does_not_publish_tuning_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(bench, "signature", lambda: {"test": 1})
    monkeypatch.setattr(bench, "query_bolt", lambda device: cpu_data() if device == "cpu" else bolt_data())
    for file in ("cpu.json", "vulkan.json"):
        (tmp_path / file).write_text("unchanged", encoding="utf-8")
    assert bench.run() == 0
    rows = bench.load_results()["results"]
    assert [(r["workload"], r["backend"], r["sides"], r["bits"]) for r in rows] == [
        ("hyper", "cpu", list(sides), 32) for sides in ((0,1), (1,), (0,))] + [
        ("hyper", "vulkan", list(sides), bits) for sides in ((0,1), (1,), (0,)) for bits in (32,16)]
    assert "Bolt" in bench.format_results(bench.load_results())
    assert "Full+Lite" in bench.format_results(bench.load_results())
    for file in ("cpu.json", "vulkan.json"):
        assert (tmp_path / file).read_text(encoding="utf-8") == "unchanged"


def test_bolt_median_five_rounds(monkeypatch):
    from types import SimpleNamespace
    from itertools import count
    tick = count()
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(tick)*.01)
    monkeypatch.setattr(bench.tuning, "warmup", lambda *a, **k: True)
    class Trial:
        is_gpu = False
        count = 0
        phase_timer = SimpleNamespace(totals={})
        model = SimpleNamespace(params=[np.array([1.])])
        def step(self):
            self.count += 1
        def sync(self):
            pass
        def drain(self):
            pass
    result = bench.bolt_measure(Trial(), .1)
    assert len(result["round_rates"]) == 5
    assert result["it_per_s"] == float(np.median(result["round_rates"]))
    assert result["warmup_stable"]


def test_native_host_hyper_keeps_capture_weights_and_matches_numpy():
    from paranam.fast_cpu_model import Conditioner, HyperBranch
    from paranam.gpugrad_model import NativeHostHyper, CpugradUnavailable, host_eigen_adam
    rng = np.random.default_rng(42)
    base = rng.normal(0, .1, 7).astype(np.float32)
    targets = [dict(mode="full", export_offset=0, numel=1),
               dict(mode="low_rank", export_offset=1, numel=6, out_features=2, rank=1, rest_features=3),
               ]
    # 1 + (2+3) outputs; use a six-output final layer for these two targets.
    shapes = [(4, 3), (4,), (6, 4), (6,)]
    state = rng.normal(0, .1, sum(int(np.prod(s)) for s in shapes)+6).astype(np.float32)
    branch = HyperBranch(base, Conditioner(state, shapes, .01), targets)
    try:
        native = NativeHostHyper(branch)
    except (CpugradUnavailable, RuntimeError, OSError):
        pytest.skip("native Eigen backend unavailable")
    try:
        controls = [rng.normal(size=3).astype(np.float32) for _ in range(2)]
        grad = rng.normal(size=7).astype(np.float32)
        first = native.forward(controls[0])
        expected = branch.forward(controls[0])
        np.testing.assert_allclose(first, expected, rtol=2e-5, atol=2e-6)
        for actual, ref in zip(native.backward(grad), branch.backward(grad)):
            np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-6)
        native.forward(controls[1])
        np.testing.assert_allclose(first, expected, rtol=2e-5, atol=2e-6)
        w = [np.array([.1, -.2], np.float32)]
        g = [np.array([.03, -.04], np.float32)]
        m = [(np.zeros_like(w[0]), np.zeros_like(w[0]))]
        before = w[0].copy()
        assert host_eigen_adam(w, g, m, 1, [.004], 4e-5, 1.)
        adjusted = g[0] + np.float32(4e-5)*before
        np.testing.assert_allclose(w[0], before-.004*adjusted/(np.abs(adjusted)+1e-8), atol=1e-7)
    finally:
        native.close()

@pytest.mark.parametrize("kind", ["hyper", "film"])
def test_model_groups_share_contiguous_parameter_storage(kind):
    from paranam.fast_cpu_training import Model
    work = bench.BoltWork(kind, (0, 1))
    model = Model(work.template)
    for group, block in zip(model.groups, model.group_storage):
        assert block.size == sum(p.size for p in group)
        offset = 0
        for p in group:
            assert np.shares_memory(p, block)
            assert p.ctypes.data == block.ctypes.data + offset
            offset += p.nbytes
        before = group[0].flat[0]
        block[0] = before + 1.
        assert group[0].flat[0] == block[0]
        block[0] = before


def test_bolt_round_prefers_native_sampler(monkeypatch):
    from types import SimpleNamespace
    from itertools import count
    tick = count()
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(tick)*.01)
    monkeypatch.setattr(bench.tuning, "warmup", lambda *a, **k: True)
    class Trial:
        is_gpu = False
        count = 8
        phase_timer = SimpleNamespace(totals={})
        model = SimpleNamespace(params=[np.array([1.])])
        calls = []
        def native_sampled_round(self, seconds):
            self.calls.append(seconds)
            self.count += 10
            return 10
        def step(self):
            raise AssertionError("Python iteration should not be used")
        def sync(self):
            pass
        def drain(self):
            pass
    trial = Trial()
    result = bench.bolt_measure(trial, .1)
    assert trial.calls == [.02]*5
    assert trial.count == 58
    assert len(result["round_rates"]) == 5

def test_native_schedule_preserves_order_and_fallbacks():
    from types import SimpleNamespace
    from paranam.gpugrad_model import NativeHostParametric
    batches = [[(0, 9), (0, 2)], [(0, 3), (1, 4)], [(2, 1), (2, 0)]]
    class Session:
        pair = SimpleNamespace(batch=2)
        eligible = {0, 2}
        can_step = NativeHostParametric.can_step
        prepare_schedule = NativeHostParametric.prepare_schedule
    schedule = Session().prepare_schedule(batches)
    assert schedule[0][0] == 0
    np.testing.assert_array_equal(schedule[0][1], [9, 2])
    assert schedule[1] is None
    assert schedule[2][0] == 2
    np.testing.assert_array_equal(schedule[2][1], [1, 0])


def bolt_data(half=True):
    return dict(gpus=["Test GPU"], type="discrete", driver="test-driver", vulkan="1.3",
                half_precision=half, uniform_weights=True, batch=16, window=8192,
                results=[dict(network=network, bits=bits, it_per_s=10., spread=.02)
                         for network in ("full+lite", "full", "lite")
                         for bits in ((32, 16) if half else (32,))])


def test_bolt_report_no_fp16_and_invalid_results():
    report = bench.bolt_report(bolt_data(False))
    assert len(report["results"]) == 3
    assert {row["bits"] for row in report["results"]} == {32}
    assert "test-driver" in bench.format_results(report)
    invalid = bolt_data()
    invalid["results"][0]["it_per_s"] = float("nan")
    with pytest.raises(ValueError, match="Unexpected Bolt"):
        bench.bolt_report(invalid)
    invalid = bolt_data()
    invalid["results"].pop()
    with pytest.raises(ValueError, match="incomplete benchmark"):
        bench.bolt_report(invalid)


def test_failed_bolt_benchmark_keeps_previous_report(tmp_path, monkeypatch):
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    path = bench.results_path()
    path.write_text('{"previous": true}', encoding="utf-8")
    monkeypatch.setattr(bench, "query_bolt", lambda device: {})
    with pytest.raises(ValueError, match="Unexpected Bolt"):
        bench.run()
    assert bench.load_results() == {"previous": True}


def cpu_data(speed=30.):
    return dict(device="cpu", cpu="Test CPU", threads=8, half_precision=False, batch=16, window=8192,
                results=[dict(network=network, bits=32, it_per_s=speed, spread=.02)
                         for network in ("full+lite", "full", "lite")])


def test_cpu_benchmark_json():
    report = bench.bolt_report(cpu_data())
    assert len(report["results"]) == 3
    assert {r["backend"] for r in report["results"]} == {"cpu"}
    assert "Test CPU" in bench.format_results(report)
    invalid = cpu_data()
    invalid["half_precision"] = True
    with pytest.raises(ValueError, match="Unexpected Bolt"):
        bench.bolt_report(invalid)


def test_auto_uses_only_matching_bolt_measurements(tmp_path, monkeypatch):
    from paranam import bolt_benchmark, fast_cpu_options
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.delenv("PARANAM_FORCE_CPU", raising=False)
    monkeypatch.delenv("PNAM_GPU", raising=False)
    monkeypatch.setattr(bench, "signature", lambda: {"test": 1})
    monkeypatch.setattr(bolt_benchmark, "signature", lambda: {"test": 1})
    monkeypatch.setattr(fast_cpu_options, "_automatic_gpu_name", lambda: "Bolt")
    monkeypatch.setattr(bench, "query_bolt", lambda device: cpu_data() if device == "cpu" else bolt_data())
    bench.run()
    prefs = dict(capture_type="parametric", batch_size=16,
                 advanced_training=dict(ny=8192, a2_flavor="packed", fast_cpu_vulkan_16bit=True))
    assert fast_cpu_options.resolve_automatic_device(prefs) == "cpu"
    for overrides in (dict(batch_size=8), dict(capture_type="static"), dict(advanced_training=dict(ny=4096)),
                      dict(advanced_training=dict(ny=8192, a2_activation="Fasttanh")),
                      dict(advanced_training=dict(ny=8192, fast_cpu_threads=4))):
        assert fast_cpu_options.resolve_automatic_device({**prefs, **overrides}) == "gpu"
    monkeypatch.setattr(bench, "query_bolt", lambda device: cpu_data(10.1) if device == "cpu" else bolt_data())
    bench.run()
    assert fast_cpu_options.resolve_automatic_device(prefs) == "gpu"  # noisy/tied results
    monkeypatch.setattr(bolt_benchmark, "signature", lambda: {"test": 2})
    assert fast_cpu_options.resolve_automatic_device(prefs) == "gpu"
    monkeypatch.setenv("PARANAM_FORCE_CPU", "1")
    assert fast_cpu_options.resolve_automatic_device(prefs) == "cpu"


def test_cpu_only_benchmark_on_no_graphics_card(tmp_path, monkeypatch):
    from paranam.bolt_training import NoGraphicsCard
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(bench, "signature", lambda: {"test": 1})
    def query(device):
        if device == "gpu":
            raise NoGraphicsCard("no card")
        return cpu_data()
    monkeypatch.setattr(bench, "query_bolt", query)
    bench.run()
    report = bench.load_results()
    assert report["gpu_unavailable"] and len(report["results"]) == 3
    assert "no usable graphics card" in bench.format_results(report)


@pytest.mark.skipif(not os.environ.get("PARANAM_TEST_BOLT_CHECK"), reason="requires actual bundled Bolt")
def test_real_bolt_cpu_benchmark(monkeypatch):
    monkeypatch.delenv("PARANAM_BOLT", raising=False)
    data = bench.query_bolt("cpu", seconds=1)
    report = bench.bolt_report(data)
    assert data["device"] == "cpu" and data["threads"] > 0
    assert len(report["results"]) == 3
    assert all(r["it_per_s"] > 0 and r["bits"] == 32 for r in report["results"])
