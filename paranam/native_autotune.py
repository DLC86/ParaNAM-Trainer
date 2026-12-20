"""Small persistent cache and numerical/timing guard for native training choices.

No model state is cached. Keys include the implementation, hardware and
operation shape. Unavailable/unwritable caches simply trigger calibration.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from statistics import median

import numpy as np

SCHEMA = 1

def enabled():
    return os.environ.get("PARANAM_NATIVE_AUTOTUNE", "1") != "0"

def cache_dir():
    override = os.environ.get("PARANAM_AUTOTUNE_CACHE")
    if override == "0":
        return None
    if override:
        return Path(override)
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ParaNAM Trainer" / "autotune"
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Caches" / "ParaNAM Trainer" / "autotune"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "paranam-trainer" / "autotune"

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

def _path(kind, key):
    directory = cache_dir()
    if directory is None:
        return None
    payload = json.dumps([SCHEMA, kind, hardware_identity(), key], sort_keys=True, default=str)
    return directory / (kind + "-" + hashlib.sha256(payload.encode()).hexdigest() + ".json")

def cached(kind, key, allowed):
    try:
        path = _path(kind, key)
        if path is not None:
            value = json.loads(path.read_text(encoding="utf-8"))["choice"]
            if value in allowed:
                return value
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None

def remember(kind, key, value):
    path = _path(kind, key)
    if path is None:
        return
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump({"choice": value}, f)
        os.replace(temp, path)
    except OSError:
        pass
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

def equivalent(a, b, tolerance=2e-4):
    if isinstance(a, (tuple,list)):
        return isinstance(b,(tuple,list)) and len(a)==len(b) and all(equivalent(x,y,tolerance) for x,y in zip(a,b))
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    return (a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.linalg.norm(a-b)<=tolerance*max(np.linalg.norm(b),1e-12))

def measure(call, repeats=3):
    result = call()  # untimed warmup
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter()-start)
    return result, median(times)

def choose(kind, key, baseline, candidates, trial, *, tolerance=2e-4, margin=.05, cache=True):
    """Trial returns (numerical output, elapsed seconds); baseline must be valid.
    Use a fresh reference on a cache miss. Cache only admissible choices.
    """
    allowed = [baseline,*candidates]
    hit = cached(kind,key,allowed) if cache else None
    if hit is not None:
        return hit, {}
    reference,best = trial(baseline)
    if not equivalent(reference,reference,tolerance) or not np.isfinite(best) or best<=0:
        raise RuntimeError("invalid calibration reference")
    times = {baseline:best}
    winner = baseline
    for candidate in candidates:
        try:
            result,elapsed = trial(candidate)
            if equivalent(result,reference,tolerance) and np.isfinite(elapsed) and elapsed>0:
                times[candidate]=elapsed
                if elapsed<best*(1-margin):
                    winner,best=candidate,elapsed
        except (RuntimeError,MemoryError,OSError,ValueError):
            continue
    if cache:
        remember(kind,key,winner)
    return winner,times

@contextmanager
def native_cache_scope():
    name="PARANAM_VULKAN_TUNE_CACHE_DIR"
    previous=os.environ.get(name)
    if previous is None and enabled():
        try:
            directory=cache_dir()
            if directory is not None:
                directory.mkdir(parents=True,exist_ok=True)
                os.environ[name]=str(directory)
        except OSError:
            pass
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name,None)
        else:
            os.environ[name]=previous
