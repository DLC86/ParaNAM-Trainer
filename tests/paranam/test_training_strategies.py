from collections import Counter
import unittest

import numpy as np

from paranam.training_strategies import mix_batches, schedule_factor, step_schedule_factor, WeightAverage, DEFAULTS, combination_count, validate_strategies


class TrainingStrategyTests(unittest.TestCase):
    def test_defaults_are_neutral(self):
        validate_strategies(DEFAULTS)
        self.assertEqual(combination_count(DEFAULTS, 16), 1)
        self.assertEqual(DEFAULTS["learning_rate_scheduler"], "exponential")
        self.assertEqual(DEFAULTS["weight_averaging"], "off")
        self.assertFalse(DEFAULTS["adaptive_gradient_clipping"])
        batches = [[(0,0),(0,1)]]
        self.assertIs(mix_batches(batches, combination_count(DEFAULTS,2), 2),batches)

    def test_mix_preserves_windows_and_steps(self):
        for batch in (3, 8, 16):
            batches = [[(i, j*batch+k) for k in range(batch)]
                       for i in range(9) for j in range(3)]
            batches.append([(1, 9999)])
            for combinations in (1, 2, min(batch, 4), batch):
                mixed = mix_batches(batches, combinations, batch)
                self.assertEqual(len(mixed), len(batches))
                self.assertEqual(Counter(w for b in mixed for w in b),
                                 Counter(w for b in batches for w in b))
                self.assertEqual([len(b) for b in mixed], [len(b) for b in batches])
                self.assertTrue(all(len({i for i, _ in b}) <= combinations for b in mixed))
                if combinations > 1:
                    self.assertGreater(len({i for i, _ in mixed[0]}), 1)
            self.assertIs(mix_batches(batches, 1, batch), batches)

    def test_mix_shuffles_and_isolates_mute(self):
        batches = [[(i,j*8+k) for k in range(8)] for i in range(9) for j in range(12)]
        mixed = mix_batches(batches, 4, 8, np.random.default_rng(42), {8})
        self.assertEqual(mixed, mix_batches(batches, 4, 8, np.random.default_rng(42), {8}))
        self.assertEqual(Counter(w for b in mixed for w in b), Counter(w for b in batches for w in b))
        self.assertTrue(all({i for i,_ in b} == {8} or all(i != 8 for i,_ in b) for b in mixed))
        self.assertNotEqual(mixed, mix_batches(batches, 4, 8, np.random.default_rng(43), {8}))

    def test_step_schedule_endpoints(self):
        for kind in ("adaptive_exponential", "cosine"):
            for total in (2, 20, 1000):
                self.assertAlmostEqual(step_schedule_factor(kind,.02,total-1,total,3),.02)
                self.assertEqual(step_schedule_factor(kind,.02,0,total,0),1.)
            self.assertLess(step_schedule_factor(kind,.02,0,1000,3),1.)
            self.assertEqual(step_schedule_factor(kind,.02,29,1000,3),1.)

    def test_scheduler_endpoints(self):
        for kind in ("adaptive_exponential", "cosine"):
            self.assertEqual(schedule_factor(kind, .02, 0), 1.)
            self.assertAlmostEqual(schedule_factor(kind, .02, 1), .02)
            self.assertAlmostEqual(schedule_factor(kind, .02, 2), .02)
            self.assertGreater(schedule_factor(kind, .02, .25),
                               schedule_factor(kind, .02, .75))
        self.assertEqual(schedule_factor("constant", .02, 1), 1.)

    def test_weight_averaging_resume(self):
        for mode, expected in (("ema", 1.29), ("swa", 2.5), ("off", None)):
            avg = WeightAverage(mode, 3)
            for epoch in (1, 2):
                avg.update(epoch, [np.array([epoch], np.float32)])
            restored = WeightAverage(mode, 3)
            restored.restore(avg.state(), [np.zeros(1, np.float32)], 2)
            restored.update(3, [np.array([3], np.float32)])
            if expected is None:
                self.assertFalse(restored.weights)
            else:
                self.assertAlmostEqual(float(restored.weights[0][0]), expected, places=6)

    def test_native_mixed_adam_accumulates_before_update(self):
        from paranam import gpugrad_model as gm
        if not gm.cpu_available():
            self.skipTest("native CPU unavailable")
        lib = gm._library(gm.cpu_library_path())
        if not lib.has("pnam_host_mixed_step"):
            self.skipTest("mixed native ABI unavailable")
        f = lib.symbols
        rng = np.random.default_rng(42)
        frames, batch = 32, 3
        initial = [rng.normal(0, .01, n).astype(np.float32) for n in (1870, 12145)]
        inputs = [rng.normal(0, .1, gm.RECEPTIVE_FIELD + batch*frames).astype(np.float32)
                  for _ in range(2)]
        targets = [rng.normal(0, .1, batch*frames).astype(np.float32) for _ in range(2)]
        coefficients = np.array([2./(batch*frames), 0, 0, 0, 0, 0, 1, 0], np.float32)

        def run(captures, positions, mixed, policy=False, whole=False):
            params = [x.copy() for x in initial]
            moments = [np.zeros_like(x) for x in params]
            variances = [np.zeros_like(x) for x in params]
            h = f["pnam_host_cpu_create"](frames, batch, 1, np.array([3,8], np.int32),
                np.array([.01,.01], np.float32), 0, 0, None, None, None,
                0, 0, -300., 0, 1, 0, 1, 0)
            self.assertTrue(h)
            try:
                for i, (w,m,v) in enumerate(zip(params,moments,variances)):
                    ptr = lambda a: np.array([a.ctypes.data], np.uintp)
                    lib.check(f["pnam_host_cpu_bind"](h,i,ptr(w),ptr(m),ptr(v),
                        np.array([w.size], np.uintp),1,w.ctypes.data),"bind")
                lib.check(f["pnam_host_training_options"](None,h,0,0,0,1,0,0),"options")
                for i, (x,y) in enumerate(zip(inputs,targets)):
                    lib.check(f["pnam_host_cpu_capture"](h,i,x,y,2*frames,
                        np.empty(0,np.float32),0,coefficients),"capture")
                shadow = [x.copy() for x in params]
                counter = np.zeros(1, np.uintp)
                typical = np.zeros(2,np.float64)
                seen = np.zeros(2,np.uintp)
                if policy:
                    lib.check(f["pnam_host_training_policy"](None,h,
                        np.asarray([w.ctypes.data for w in params],np.uintp),
                        np.asarray([w.ctypes.data for w in shadow],np.uintp),
                        np.asarray([w.size for w in params],np.uintp),np.asarray([0,1],np.uintp),
                        2,100,counter.ctypes.data,typical.ctypes.data,seen.ctypes.data),"policy")
                if whole:
                    lib.check(f["pnam_host_mixed_levels"](None,h,np.ones(2,np.float32),2),"mixed levels")
                pos = np.asarray(positions,np.uint32)
                if mixed:
                    rc = f["pnam_host_mixed_step"](None,h,np.asarray(captures,np.uintp),pos,
                        len(pos),1,.001,.001,0.,0.,0,0)
                else:
                    rc = f["pnam_host_cpu_step"](h,captures[0],pos,len(pos),1,.001,.001,0.,0.,0,0)
                lib.check(rc,"step")
                if policy:
                    self.assertEqual(counter[0],1)
                    self.assertEqual(seen[0],1)
                    self.assertEqual(seen[1],0)
                    np.testing.assert_allclose(shadow[0],initial[0]+(9./11.)*(params[0]-initial[0]),atol=1e-8)
                    np.testing.assert_array_equal(shadow[1],initial[1])
                return moments[0], variances[0]
            finally:
                f["pnam_host_cpu_destroy"](h)
        a,_ = run([0,0],[0,frames],False)
        b,_ = run([1],[0],False)
        actual,variance = run([0,0,1],[0,frames,0],True)
        policy_actual,_ = run([0,0,1],[0,frames,0],True,True)
        np.testing.assert_allclose(policy_actual,actual,rtol=2e-5,atol=1e-10)
        # Legacy callers may still set mixedLevels. It must not silently
        # switch to a different spectral objective or per-window graph.
        legacy_levels,_ = run([0,0,1],[0,frames,0],True,True,True)
        np.testing.assert_array_equal(legacy_levels,policy_actual)
        expected = (2*a+b)/3
        self.assertGreater(float(np.linalg.norm(expected)),0.)
        np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=1e-10)
        np.testing.assert_allclose(variance,.1*expected**2,rtol=3e-5,atol=1e-15)


def test_nonfinite_metrics_reject_epoch_before_checkpoint():
    from paranam.fast_cpu_training import require_finite_epoch_metrics
    import pytest
    require_finite_epoch_metrics({"validation": [.01, .02]})
    for invalid in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(RuntimeError, match="last completed checkpoint"):
            require_finite_epoch_metrics({"validation": [.01, .02],
                                          "train_evaluation": [.01, invalid]})
