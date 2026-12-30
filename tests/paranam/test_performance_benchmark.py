"""Fixed upstream workload geometry and read-only benchmark publication."""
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
    from types import SimpleNamespace
    from paranam import fast_cpu_training
    monkeypatch.setenv("PARANAM_HARDWARE_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(fast_cpu_training, "cpugrad_cpu_selected", lambda: True)
    monkeypatch.setattr(bench.gpu, "device_name", lambda device=None: "Test GPU")
    monkeypatch.setattr(bench, "StaticWork", lambda side: SimpleNamespace(name="static", active_sides=(side,)))
    monkeypatch.setattr(bench, "BoltWork", lambda name, sides: SimpleNamespace(name=name, active_sides=sides))
    monkeypatch.setattr(bench, "measure", lambda w, b, d, h: dict(
        workload=w.name, sides=list(w.active_sides), backend=b, bits=16 if h else 32, it_per_s=10.))
    for file in ("cpu.json", "vulkan.json"):
        (tmp_path / file).write_text("unchanged", encoding="utf-8")
    assert bench.run() == 0
    rows = bench.load_results()["results"]
    assert [(r["workload"], r["backend"], r["sides"], r["bits"]) for r in rows] == [
        ("hyper", "vulkan", list(sides), bits) for sides in ((0,1), (1,), (0,)) for bits in (32,16)]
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


def test_native_storage_survives_all_numpy_views(monkeypatch):
    import ctypes
    import gc
    from types import SimpleNamespace
    from paranam import gpugrad_model as gm
    live = {}
    freed = []
    def allocate(n):
        buffer = (ctypes.c_float*n)()
        address = ctypes.addressof(buffer)
        live[address] = buffer
        return address
    def release(address):
        freed.append(address)
        live.pop(address)
    symbols = {"pnam_training_storage_create": allocate, "pnam_training_storage_destroy": release}
    monkeypatch.setattr(gm, "_library", lambda: SimpleNamespace(symbols=symbols, has=symbols.__contains__))
    array = gm.native_training_storage(12)
    view = array[3:7].reshape(2, 2)
    view[:] = 3.
    address = array.ctypes.data
    del array
    gc.collect()
    assert address in live and not freed
    np.testing.assert_array_equal(view, np.full((2, 2), 3., np.float32))
    del view
    gc.collect()
    assert freed == [address] and not live


def test_native_cpu_worker_pool_matches_independent_calls():
    from paranam import gpugrad_model as gm
    kernels = []
    native = None
    try:
        try:
            kernels = [gm.CpugradKernel(c, 128, 1.) for c in (3, 8)]
        except (RuntimeError, OSError):
            pytest.skip("native CPU graph unavailable")
        native = gm.NativeCpuPool.try_create(kernels, 2)
        if native is None:
            pytest.skip("native CPU dispatch ABI unavailable")
        rng = np.random.default_rng(128)
        weights = [rng.normal(0, .01, k.count).astype(np.float32) for k in kernels]
        inputs = [rng.normal(0, .1, k.frames+gm.RECEPTIVE_FIELD).astype(np.float32) for k in kernels]
        errors = [rng.normal(0, .01, k.frames).astype(np.float32) for k in kernels]
        expected = [k.forward(w, x) for k, w, x in zip(kernels, weights, inputs)]
        expected_grad = [k.backward(e) for k, e in zip(kernels, errors)]
        actual = native.run(kernels, inputs, weights)
        actual_grad = native.run(kernels, errors)
        for a, b in zip(actual + actual_grad, expected + expected_grad):
            np.testing.assert_array_equal(a, b)
    finally:
        if native is not None:
            native.close()
        for kernel in kernels:
            kernel.close()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
def test_training_batch_plan_preserves_exact_rng_and_legacy_mutation(legacy, drop_last):
    from paranam import gpugrad_model as gm
    native = gm.NativeTrainingDriver()
    reference = gm.NativeTrainingDriver()
    reference.lib = None
    original = [[(i,j*128) for j in range(n)] for i,n in enumerate([0,1,7,16,19,4])]
    a, b = [list(c) for c in original], [list(c) for c in original]
    r1, r2 = np.random.default_rng(42), np.random.default_rng(42)
    for _ in range(3):
        expected = reference.plan(a, r1, 4, drop_last, not legacy)
        actual = native.plan(b, r2, 4, drop_last, not legacy)
        assert actual == expected
        assert a == b
        assert r1.bit_generator.state == r2.bit_generator.state


def test_training_driver_epoch_interrupt_and_dynamic_limit():
    from paranam import gpugrad_model as gm
    driver = gm.NativeTrainingDriver()
    seen = []
    limit = [5]
    def run(epoch):
        seen.append(epoch)
        if epoch == 2:
            limit[0] = 4
        return True
    assert driver.epochs(1, lambda current: current < limit[0], run)
    assert seen == [1,2,3]
    assert not driver.epochs(0, lambda current: True, lambda current: False)
    def invalid(_):
        raise ValueError("original application error")
    with pytest.raises(ValueError, match="original application error"):
        driver.epochs(0, lambda current: True, invalid)


def test_native_training_dispatcher_does_not_skip_fallback_or_ignore_pause():
    from paranam import gpugrad_model as gm
    driver = gm.NativeTrainingDriver()
    seen, polled = [], []
    def fallback(i):
        seen.append(i)
        return i % 2
    assert driver.batches(7, 4, 1, lambda i: polled.append(i) or True, fallback,
                          lambda *args: pytest.fail("unexpected native GPU block"))
    assert seen == list(range(7))
    assert polled[0] == 0
    assert not driver.batches(7, 4, 1, lambda _: False,
                              lambda _: pytest.fail("batch after pause"), lambda *args: None)
    with pytest.raises(ValueError, match="original batch error"):
        def invalid(_):
            raise ValueError("original batch error")
        driver.batches(1, 4, 1, lambda _: True, invalid, lambda *args: None)


def test_native_cpu_mse_and_waveform_mrstft_match_reference():
    from paranam import gpugrad_model as gm
    from paranam.fast_cpu_loss import waveform_gradient, waveform_coefficients, spectral_gradient
    native = gm.NativeCpuPool.try_create_for_cpu(2)
    if native is None:
        pytest.skip("native CPU MSE pool unavailable")
    kernels, states = [], []
    rng = np.random.default_rng(321)
    frames = 2048
    try:
        kernels = [gm.CpugradKernel(c, frames, 1.) for c in (3,8)]
        weights = [rng.normal(0,.01,k.count).astype(np.float32) for k in kernels]
        samples = [rng.normal(0,.1,frames+gm.RECEPTIVE_FIELD).astype(np.float32) for k in kernels]
        target = rng.normal(0,.1,(2,frames)).astype(np.float32)
        mse = native.mse([3,8], [1.,1.], weights, samples, target, "LeakyReLU", .7)
        for actual, kernel, w, x, y in zip(mse,kernels,weights,samples,target):
            np.testing.assert_allclose(actual,kernel.mse(w,x,y,.7),rtol=1e-5,atol=1e-7)
        pred = rng.normal(0,.1,target.shape).astype(np.float32)
        settings = {"waveform_loss":"dual_file_esr", "dual_pre_emphasis":.85}
        energies = (.02,.04)
        coeff = waveform_coefficients(target,settings,energies,False,.8)
        coeff[:,3] = .0005
        coeff[:,6] = .5
        if not native.lib.has("pnam_cpu_pool_loss"):
            pytest.skip("native CPU loss unavailable")
        states = [gm.CpugradSpectralState(frames,library=native.lib) for _ in range(2)]
        for convergence in (False,True):
            expected = (waveform_gradient(pred,target,settings,energies,False,.8) +
                        .0005*spectral_gradient(pred,target,native=states,spectral_convergence=convergence))*.5
            actual = native.loss(pred,target,coeff,states,convergence)
            np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=2e-7)
    finally:
        native.close()
        for state in states:
            state.close()
        for kernel in kernels:
            kernel.close()


@pytest.mark.parametrize("kind", ["Adam", "AdamW"])
@pytest.mark.parametrize("clip", [None,.03,1000.])
def test_grouped_native_adam_matches_reference(kind, clip):
    from paranam import gpugrad_model as gm
    from paranam.fast_cpu_training import optimize
    rng = np.random.default_rng(108)
    params = [rng.normal(0,.1,n).astype(np.float32) for n in (33,79)]
    actual = [p.copy() for p in params]
    gradients = [rng.normal(0,.03,p.shape).astype(np.float32) for p in params]
    expected_state = [(np.zeros_like(p),np.zeros_like(p)) for p in params]
    actual_state = [(np.zeros_like(p),np.zeros_like(p)) for p in actual]
    rates = [.001,.0003]
    for step in (1,2,3):
        optimize(params,gradients,expected_state,step,rates,{"class":kind,"weight_decay":.005},clip)
        if not gm.grouped_host_adam(actual,gradients,actual_state,step,rates,.005,clip,kind=="AdamW",True):
            pytest.skip("native grouped Adam unavailable")
    for p,q in zip(params,actual):
        np.testing.assert_allclose(p,q,rtol=1e-6,atol=1e-7)
    for (m,v),(em,ev) in zip(actual_state,expected_state):
        np.testing.assert_allclose(m,em,rtol=1e-6,atol=1e-8)
        np.testing.assert_allclose(v,ev,rtol=1e-6,atol=1e-9)


@pytest.mark.parametrize("workload", ["hyper","film"])
def test_native_host_conditioners_match_numpy(workload):
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.hardware_optimization import relative_error
    source = ParametricProbe(workload,8)
    expected = source.model
    actual = ParametricProbe(workload,8).model
    for target, param in zip(actual.params,expected.params):
        target[:] = param
    if not (actual.enable_host_film() if workload=="film" else actual.enable_host_hyper()):
        pytest.skip("native host conditioner unavailable")
    rng = np.random.default_rng(13)
    ref = expected.forward(source.controls)
    got = actual.forward(source.controls)
    for a,b in zip(got,ref):
        assert relative_error(a,b) < 1e-4
    acoustic = [rng.normal(0,.01,w.shape).astype(np.float32) for w in ref]
    for a,b in zip(actual.backward(acoustic),expected.backward(acoustic)):
        assert relative_error(a,b) < 1e-3


@pytest.mark.parametrize("workload",["static","hyper","film"])
def test_full_native_cpu_step_matches_host(workload):
    from concurrent.futures import ThreadPoolExecutor
    from paranam import gpugrad_model as gm, packed_tuning as tuning
    from paranam.cpugrad_tuning import ParametricProbe
    from paranam.fast_cpu_training import Model, Audio, parametric_gradients, optimize
    from paranam.hardware_optimization import relative_error
    if workload=="static":
        _,options=tuning.defaults("static")
        template=tuning.template("static",options)
        reference,actual=Model(template),Model(template,native_storage=True)
        controls=np.empty(0,np.float32)
    else:
        source=ParametricProbe(workload,8)
        reference,actual=source.model,ParametricProbe(workload,8).model
        controls=source.controls
    for target,param in zip(actual.params,reference.params):
        target[:]=param
    frames,batch=1153,2
    rng=np.random.default_rng(45)
    x=rng.normal(0,.1,reference.context+3*frames).astype(np.float32)
    y=rng.normal(0,.1,len(x)).astype(np.float32)
    train=[(x,y,controls)]
    settings={"waveform_loss":"mse" if workload=="static" else "dual_file_esr","dual_pre_emphasis":.85}
    energies=[None if workload=="static" else (.01,.02)]
    ref_state=[(np.zeros_like(p),np.zeros_like(p)) for p in reference.params]
    state=[(np.zeros_like(p),np.zeros_like(p)) for p in actual.params]
    ref_audio,actual_audio=Audio(reference,frames),Audio(actual,frames)
    ref_audio.deterministic=True
    actual_audio.mrstft_backend=ref_audio.mrstft_backend="native-audiofft"
    session=gm.NativeHostCpu.try_create(actual_audio,actual,state,train,settings,energies,[1.],[1.],
                                        1.,.0005,set(),batch,2,False,True)
    if session is None:
        pytest.skip("full native CPU training unavailable")
    try:
        windows=[(0,0),(0,frames)]
        samples=[x[pos:pos+frames+reference.context] for _,pos in windows]
        targets=np.stack([y[pos+reference.context:pos+reference.context+frames] for _,pos in windows])
        rates=[r for group in reference.groups for r in [.001]+[.0003]*(len(group)-1)]
        with ThreadPoolExecutor(2) as pool:
            w=reference.forward(controls)
            acoustic=parametric_gradients(pool,ref_audio,w,samples,targets,settings,energies[0],
                                           False,1.,.0005,1.)
            optimize(reference.params,reference.backward(acoustic),ref_state,1,rates,
                     {"class":"AdamW","weight_decay":.0001},1.)
        driver=gm.NativeTrainingDriver(session.lib)
        done=[]
        assert driver.batches(1,batch,1,lambda _:True,lambda _:pytest.fail("unexpected CPU fallback"),
                lambda d,c,s,t: done.append((d,c,s)),native=session,schedule=session.prepare_schedule([windows]),
                rates=[[.001,.0003]],decay=.0001,clip=1.,adamw=True)
        assert done==[(1,1,0)]
        for a,b in zip(actual.params,reference.params):
            assert relative_error(a,b)<.003
        for (m,v),(em,ev) in zip(state,ref_state):
            np.testing.assert_allclose(m,em,rtol=.02,atol=2e-6)
            np.testing.assert_allclose(v,ev,rtol=.04,atol=1e-8)
    finally:
        session.close()
