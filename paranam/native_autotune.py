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


def choose(kind, key, baseline, candidates, trial, *, tolerance=2e-4, margin=.05, cache=True):
    """Numerically guarded, order-balanced calibration with confirmation."""
    global _warm_pending
    if not enabled():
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

    def claim(self, key, saved_windows, batch):
        if self.claimed is not None or saved_windows < max(2, batch//4):
            return False
        # A rare shape cannot amortize engine construction. Bound bookkeeping.
        if key not in self.seen and len(self.seen) >= 64:
            return False
        self.seen[key] = self.seen.get(key, 0) + 1
        if self.seen[key] < 3:
            return False
        self.claimed = key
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
