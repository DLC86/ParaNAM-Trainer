"""Job-scoped numerical and timing guard for native training choices.
No calibration is persisted between training executions or checkpoints.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import copy
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from statistics import median

import numpy as np

SCHEMA = 2
_job_cache = None
_warmed = set()
_warm_pending = False
_scope_token = None

def enabled():
    return os.environ.get("PARANAM_NATIVE_AUTOTUNE", "1") != "0"

@lru_cache(maxsize=32)
def _digest(path, size, mtime):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return ""

def binary_identity(path):
    try:
        p = Path(path)
        st = p.stat()
        return _digest(str(p.resolve()), st.st_size, st.st_mtime_ns)
    except (OSError, TypeError):
        return ""

@lru_cache(maxsize=1)
def hardware_identity():
    cpu = platform.processor()
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = "|".join(sorted(set(x for x in lines if x.startswith(("model name", "flags", "Features", "CPU part", "CPU implementer")))))
    except OSError:
        pass
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count()
    return [platform.system(), platform.release(), platform.machine(), cpu, affinity, np.__version__]

def _key(kind, key):
    return json.dumps([SCHEMA, kind, hardware_identity(), key], sort_keys=True, default=str)


def scope_token():
    return _scope_token

def cached(kind, key, allowed):
    if _job_cache is None or os.environ.get("PARANAM_AUTOTUNE_CACHE")=="0":
        return None
    value = _job_cache.get(_key(kind,key))
    return value if value in allowed else None


def remember(kind, key, value):
    if _job_cache is not None and os.environ.get("PARANAM_AUTOTUNE_CACHE")!="0":
        _job_cache[_key(kind,key)] = value

def equivalent(a, b, tolerance=2e-4):
    if isinstance(a, (tuple,list)):
        return isinstance(b,(tuple,list)) and len(a)==len(b) and all(equivalent(x,y,tolerance) for x,y in zip(a,b))
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    return (a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.linalg.norm(a-b)<=tolerance*max(np.linalg.norm(b),1e-12))

def measure(call, repeats=7):
    global _warm_pending
    # Keep setup outside the measurement and ramp clocks with real work.
    start = time.perf_counter()
    result = call()
    call()
    if _warm_pending:
        _warm_pending = False
        while time.perf_counter()-start < 2.:
            call()
    for _ in range(2):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            times.append(time.perf_counter()-start)
        if min(times)>0 and max(times)<=1.20*min(times):
            return result, median(times)
    return result, float("nan")


def compare(trial, reference_choice, candidate, reference, tolerance, margin):
    """ABBA: two blocks per alternative; both must confirm the gain.
    Retry noisy blocks once, never accept a numerically invalid candidate.
    """
    for _ in range(2):
        times = []
        for choice in (reference_choice,candidate,candidate,reference_choice):
            try:
                output,elapsed=trial(choice)
                if not equivalent(output,reference,tolerance):
                    return False,False,{},"numerical mismatch"
                times.append(elapsed)
            except (RuntimeError,MemoryError,OSError,ValueError):
                return False,False,{},"unavailable"
        a,b,c,d=times
        if all(np.isfinite(t) and t>0 for t in times) and max(a,d)<=1.1*min(a,d) and max(b,c)<=1.1*min(b,c):
            return b<a*(1-margin) and c<d*(1-margin),True,{reference_choice:(a+d)/2,candidate:(b+c)/2},"stable"
    return False,False,{},"unstable"


def choose(kind, key, baseline, candidates, trial, *, tolerance=2e-4, margin=.01,
           cache=True, requested=False):
    """Numerically guarded, order-balanced calibration with confirmation."""
    global _warm_pending
    if not enabled() and not requested:
        return baseline, {}
    allowed = [baseline,*candidates]
    hit = cached(kind,key,allowed) if cache else None
    if hit is not None:
        print(f"Autotune {kind}: current job cache hit {hit}",flush=True)
        return hit, {}
    group="vulkan" if kind.startswith(("vulkan","resident","vram")) else "cpu"
    _warm_pending=group not in _warmed
    try:
        reference,initial=trial(baseline)
        reference=copy.deepcopy(reference)
    finally:
        _warm_pending=False
    _warmed.add(group)
    if not equivalent(reference,reference,tolerance):
        raise RuntimeError("invalid calibration reference")
    winner=baseline
    times={baseline:initial} if np.isfinite(initial) and initial>0 else {}
    stable=True
    for candidate in candidates:
        if candidate==winner: continue
        faster,valid,elapsed,reason=compare(trial,winner,candidate,reference,tolerance,margin)
        times.update(elapsed)
        print(f"Autotune {kind}: {winner} vs {candidate}: {elapsed or reason}",flush=True)
        stable &= valid or reason in ("numerical mismatch","unavailable")
        if faster: winner=candidate
    if winner!=baseline:
        faster,valid,elapsed,reason=compare(trial,baseline,winner,reference,tolerance,margin)
        times.update(elapsed)
        print(f"Autotune {kind} confirmation: {elapsed or reason}",flush=True)
        stable &= valid
        if not faster: winner=baseline
    if cache and stable:
        remember(kind,key,winner)
    return winner,times


@contextmanager
def native_cache_scope():
    """A fresh cache for one worker invocation; even resume recalibrates.
    Native entries are temporary and removed on normal exit (including pause).
    A killed worker's temporary folder is never looked up by another job.
    """
    global _job_cache,_warmed,_scope_token
    name="PARANAM_VULKAN_TUNE_CACHE_DIR"
    previous=os.environ.get(name)
    previous_cache,previous_warmed,previous_token=_job_cache,_warmed,_scope_token
    _scope_token=object()
    _job_cache={}
    _warmed=set()
    try:
        try:
            directory=tempfile.TemporaryDirectory(prefix="paranam-job-autotune-")
        except OSError:
            directory=None
        if directory is not None and os.environ.get("PARANAM_AUTOTUNE_CACHE")!="0":
            os.environ[name]=directory.name
        else:
            os.environ.pop(name,None)
        try:
            yield
        finally:
            if directory is not None:
                try: directory.cleanup()
                except OSError: pass
    finally:
        _job_cache,_warmed,_scope_token=previous_cache,previous_warmed,previous_token
        if previous is None:
            os.environ.pop(name,None)
        else:
            os.environ[name]=previous


class ThroughputWatch:
    """Use steady epoch rates, not cumulative rates or validation time.
    Recheck once after warm-up, then only for sustained >=8% drift, with a
    20-epoch cooldown. Rechecks are outside the optimizer's update sequence.
    """
    def __init__(self):
        self.rates=[]
        self.reference=None
        self.last=0

    def observe(self, rate, *, periodic=False):
        if rate is None or not np.isfinite(rate) or rate<=0:
            return False
        self.rates.append(rate)
        n=len(self.rates)
        if n<5 or (self.last and n-self.last<20):
            return False
        recent=median(self.rates[-3:])
        if periodic or self.reference is None or all(t>self.reference*1.08 for t in self.rates[-3:]) or all(t<self.reference*.92 for t in self.rates[-3:]):
            self.reference=recent
            self.last=n
            return True
        return False


class MixedReuseBudget:
    """One reusable mixed arena per worker/model, never one per shuffled shape."""
    def __init__(self):
        self.seen = {}
        self.claimed = None
        self.observed = 0
        self.claim_frequency = 0.

    def claim(self, key, saved_windows, batch):
        self.observed += 1
        if self.claimed is not None or saved_windows < max(2, batch//4):
            return False
        # A rare shape cannot amortize engine construction. Bound bookkeeping.
        if key not in self.seen and len(self.seen) >= 64:
            return False
        self.seen[key] = self.seen.get(key, 0) + 1
        if self.seen[key] < 3:
            return False
        self.claimed = key
        self.claim_frequency = self.seen[key]/max(1,self.observed)
        self.seen.clear()
        return True


@contextmanager
def vulkan_probe_scope():
    """A full-step probe owns the timing; do not recursively tune its engines."""
    keys = ("PARANAM_VULKAN_AUTOTUNE", "PARANAM_VULKAN_HEURISTIC")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ[keys[0]] = "0"
        os.environ[keys[1]] = "1"
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def vulkan_audit_profiles(pair, residual=False):
    """Bounded real-workload alternatives, including the pre-extended kernel path.
    Never change precision, loss, user overrides or deterministic policy here.
    """
    prefix = "PARANAM_VULKAN_"
    # The old 148 it/s RTX 4060 configuration: the previous serial reduction,
    # separate gather, full forward barriers, fixed backward workgroups.
    legacy = dict(WGRAD_ADAPTIVE=0, WGRAD_S=16, FORWARD_WG=64, DX_WG=64,
                  DPRE_WG=64, WGRAD_TREE=0, WGRAD_TAP_GROUP=1,
                  WGRAD_TILE_ROWS=4, SCOPED_FORWARD=0, COOP_DIRECT=0,
                  COOP_DX_CACHE=0, GATHER_FUSED=0, LAZY_TIMING=0,
                  WEIGHT_VEC4=0, HIERARCHICAL_REDUCE=0,
                  MRSTFT_WG=256, MRSTFT_WG_2048=256, MRSTFT_WG_512=256,
                  OLA_WG=256, FUSED_OLA=1, TARGET_INDEX=0)
    if "RTX 40" in pair.device:
        legacy.update(WGRAD_SPLIT_C8=0, WGRAD_TILE_C8=0, WEIGHT_LAYOUT_C8=1,
                      WGRAD_SHARED_C8=1)
    profiles = [
        ("legacy-kernels", legacy, "sync"),
        ("full-barriers", dict(DEFER_WGRAD=0, SCOPED_FORWARD=0), None),
        ("scoped-barriers", dict(DEFER_WGRAD=1, SCOPED_FORWARD=1), None),
        ("split-backward", dict(WGRAD_SPLIT_C8=1), None),
        ("fused-gather", dict(GATHER_FUSED=1, LAZY_TIMING=1), "async"),
        ("separate-ola", dict(FUSED_OLA=0), None),
        ("fused-ola", dict(FUSED_OLA=1), None),
    ]
    if residual:
        profiles.extend([
            ("content-cache", dict(TARGET_INDEX=0, MRSTFT_THREADS=1), None),
            ("resident-cache", dict(TARGET_INDEX=1, MRSTFT_THREADS=4), None),
            ("compact-cache", dict(MRSTFT_CACHE_MB=32, MRSTFT_HOST_CACHE_MB=128), None),
            ("default-cache", dict(MRSTFT_CACHE_MB=256, MRSTFT_HOST_CACHE_MB=512), None),
        ])
    if pair.devices:
        profiles.append(("legacy-multi-gpu-partials", dict(COMPACT_PARTIALS=0), None))
    # Do not silently override an explicit diagnostic setting, including a
    # per-width override of a global switch.
    for name, options, submit in profiles:
        if any(os.environ.get(prefix+k) is not None or any(
                os.environ.get(prefix+k+"_C"+str(c)) is not None for c in (3,8,16))
                or (k.endswith(("_C3","_C8","_C16")) and os.environ.get(prefix+k.rsplit("_C",1)[0]) is not None)
                for k in options):
            continue
        yield name, {prefix+k:str(v) for k,v in options.items()}, submit


@contextmanager
def vulkan_profile_scope(overrides):
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        with vulkan_probe_scope():
            yield
    finally:
        for key,value in previous.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value


def isolated_optimizer_probe(arrays, run, release, gradient=None):
    """Return post-update state while restoring the exact host checkpoint.
    The input device must have been flushed before entry. No pending Adam
    update or probe result is left live, including on an exception.
    """
    saved = [a.copy() for a in arrays]
    try:
        run()
        release()
        state = [a.copy() for a in arrays]
        if gradient is not None:
            state.extend(gradient())
        return state
    finally:
        try:
            release()
        finally:
            for a,b in zip(arrays,saved):
                a[...] = b

def report_profile(report, channels):
    """Freeze reported native knobs so a timed ablation changes only its
    intended configuration. Heterogeneous replicas are not forced to share
    a setting that differed between them.
    """
    prefix="PARANAM_VULKAN_"
    width_keys={"split":"WGRAD_SPLIT","tiled":"WGRAD_TILE","head_samples":"WGRAD_S",
                "adaptive_chunks":"WGRAD_ADAPTIVE","weight_layout":"WEIGHT_LAYOUT",
                "wgrad_shared":"WGRAD_SHARED","forward_wg":"FORWARD_WG",
                "weight_vec4":"WEIGHT_VEC4","hierarchical_reduce":"HIERARCHICAL_REDUCE",
                "dx_wg":"DX_WG","dpre_wg":"DPRE_WG","wgrad_tree":"WGRAD_TREE",
                "tile_rows":"WGRAD_TILE_ROWS","tap_group":"WGRAD_TAP_GROUP",
                "scoped_forward":"SCOPED_FORWARD","coop_direct":"COOP_DIRECT",
                "coop_dx_cache":"COOP_DX_CACHE"}
    global_keys={"defer_wgrad":"DEFER_WGRAD","fused_gather":"GATHER_FUSED","lazy_timing":"LAZY_TIMING",
                 "target_index":"TARGET_INDEX","mrstft_wg":"MRSTFT_WG",
                 "mrstft_wg_2048":"MRSTFT_WG_2048","mrstft_wg_512":"MRSTFT_WG_512",
                 "ola_wg":"OLA_WG","fused_ola":"FUSED_OLA","compact_partials":"COMPACT_PARTIALS"}
    configs={}
    for row in report:
        c=channels[1 if row["width"]=="Full" else 0]
        if row.get("config"):
            configs.setdefault(c,[]).append(row["config"])
    result={}
    def add(key,field,rows):
        values={r.get(field) for r in rows}
        if len(values)==1 and None not in values:
            v=values.pop()
            if isinstance(v,(bool,int)) and v>=0 and not (field=="tile_rows" and v==0):
                if os.environ.get(prefix+key) is None and not (key.endswith(("_C3","_C8","_C16")) and
                        os.environ.get(prefix+key.rsplit("_C",1)[0]) is not None):
                    result[prefix+key]=str(int(v))
    for c,rows in configs.items():
        for field,key in width_keys.items():
            add(key+"_C"+str(c),field,rows)
    rows=[r for group in configs.values() for r in group]
    for field,key in global_keys.items():
        add(key,field,rows)
    return result


def merge_profile(base, overrides):
    """Global overrides supersede frozen width-specific selections."""
    result=dict(base)
    for k in overrides:
        for c in (3,8,16):
            result.pop(k+"_C"+str(c),None)
    result.update(overrides)
    return result
