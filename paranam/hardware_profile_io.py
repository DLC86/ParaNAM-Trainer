"""Portable JSON backup of one hardware profile, including native choices.

Only typed choices are reconstructed, never arbitrary cache paths or environment
variables. The native loader still matches exact device/driver/geometry keys.
"""
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

from . import hardware_optimization as opt
from . import hardware_profile_editor as editor

FORMAT = "paranam.hardware-profile"
VERSION = 1
MAX_BYTES = 8 * 1024 * 1024


def _write(path, data):
    path = Path(path)
    fd, name = tempfile.mkstemp(suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2, allow_nan=False)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def export_profile(backend, path):
    if backend not in ("cpu", "vulkan"):
        raise ValueError("Invalid hardware backend")
    profile = opt.load(backend)
    if not profile:
        raise ValueError("No compatible configuration to export")
    native = [{"kind": r["kind"], "key": r["key"], "values": r["values"]}
              for r in editor.records(backend, profile)] if backend == "vulkan" and profile.get("engine") != "cpugrad" else []
    if backend == "vulkan" and not native and profile.get("engine") != "cpugrad":
        raise ValueError("No native Vulkan choices found; run the benchmark again")
    data = {k: v for k, v in profile.items() if k != "generation"}
    _write(path, dict(format=FORMAT, version=VERSION, backend=backend,
                      profile=data, native=native))


def _reject_constant(_):
    raise ValueError("Non-finite number in hardware profile")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in hardware profile")
        result[key] = value
    return result


def _validate_rows(backend, rows):
    if not isinstance(rows, list) or not rows or len(rows) > 1024:
        raise ValueError("Invalid hardware benchmark cases")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid hardware benchmark case")
        if any(type(row.get(k)) is not int or not 1 <= row[k] <= 2**24
               for k in ("frames", "batch")):
            raise ValueError("Invalid batch or frame count")
        c = row.get("channels")
        if "cpu_step_ms" in row:
            workload = row.get("workload", "static")
            if not isinstance(workload, str) or workload not in opt.CPUGRAD_WORKLOAD_LABELS:
                raise ValueError("Invalid cpugrad workload")
            if row.get("cpu_isa", "baseline") not in ("baseline", "avx512", "sve", "sve2"):
                raise ValueError("Invalid cpugrad CPU instruction set")
            choices = row.get("step_options", {})
            if not isinstance(choices, dict) or any(type(v) is not bool for v in choices.values()):
                raise ValueError("Invalid cpugrad benchmark choices")
            if row.get("packed") is True:
                cpu_options = row.get("cpu_options", {})
                if (not isinstance(cpu_options, dict) or set(cpu_options) - {"reuse", "prefetch"}
                        or any(type(v) is not bool for v in cpu_options.values())):
                    raise ValueError("Invalid packed CPU options")
                isas = row.get("cpu_isas", [])
                if not isinstance(isas, list) or any(v not in ("baseline","avx512","sve","sve2") for v in isas):
                    raise ValueError("Invalid packed CPU instruction sets")
                if backend == "vulkan" and "host_threads" in row and (
                        type(row["host_threads"]) is not int or not 1 <= row["host_threads"] <= min(32,row["batch"])):
                    raise ValueError("Invalid GPU host worker count")
            if type(c) is not int or c not in (3,8) or type(row.get("threads")) is not int or not 1 <= row["threads"] <= min(32,row["batch"]):
                raise ValueError("Invalid cpugrad CPU configuration")
            if backend=="vulkan" and (type(row.get("half")) is not bool
                    or row.get("gpu_status") not in ("measured","unavailable","numerical_mismatch","reference")
                    or type(row.get("uniform")) is not bool
                    or row.get("max_sums") not in (0,32,64,128)):
                raise ValueError("Invalid cpugrad GPU configuration")
            continue
        if backend == "cpu":
            if not isinstance(c, list) or not c or any(type(n) is not int or n not in (3, 8, 16) for n in c):
                raise ValueError("Invalid CPU channels")
            if (type(row.get("workers")) is not int or not 1 <= row["workers"] <= min(32, row["batch"])
                    or row.get("fft") not in ("native-audiofft", "native-pffft", "numpy")
                    or row.get("isa") not in (None, "baseline", "avx512", "sve", "sve2")):
                raise ValueError("Invalid CPU optimization choice")
        elif type(c) is not int or c not in (3, 8, 16):
            raise ValueError("Invalid Vulkan channels")
        for field in ("seconds", "worker_seconds", "fft_seconds"):
            if field not in row:
                continue
            times = row[field]
            if not isinstance(times, dict) or any(
                    value is not None and (type(value) not in (int, float)
                    or not math.isfinite(value) or value < 0) for value in times.values()):
                raise ValueError("Invalid benchmark timings")
            if field == "worker_seconds" and any(not k.isdecimal() for k in times):
                raise ValueError("Invalid worker timing key")
        if backend == "vulkan" and not isinstance(row.get("winner"), str):
            raise ValueError("Invalid Vulkan benchmark winner")
        if backend == "cpu" and "default_workers" in row and (
                type(row["default_workers"]) is not int or row["default_workers"] <= 0):
            raise ValueError("Invalid default worker count")


def _native_records(native):
    if not isinstance(native, list) or not native or len(native) > 16384:
        raise ValueError("Invalid Vulkan configuration records")
    records = {}
    for record in native:
        if not isinstance(record, dict):
            raise ValueError("Invalid Vulkan configuration record")
        kind, key, values = (record.get(k) for k in ("kind", "key", "values"))
        if not isinstance(kind, str) or kind not in editor.SCHEMAS:
            raise ValueError("Unknown Vulkan configuration schema")
        if (not isinstance(key, str) or not key or len(key) > 2048
                or key.count("|") < 2 or any(ord(c) < 32 or ord(c) == 127 for c in key)):
            raise ValueError("Invalid Vulkan device key")
        if not isinstance(values, list) or any(type(v) is not int for v in values):
            raise ValueError("Invalid Vulkan configuration values")
        if kind == "acoustic-v5":
            if len(values) != 16:
                raise ValueError("Invalid legacy acoustic configuration")
            kind, values = "acoustic-v6", values + [0, 0, 0]
        schema = editor.SCHEMAS[kind]
        if len(values) != len(schema) or any(v not in [p[0] for p in choices]
                for v, (_, choices) in zip(values, schema)):
            raise ValueError("Unsupported Vulkan configuration values")
        # Native exact-match and device/geometry guards remain authoritative.
        # Reject malformed geometry for editor fields that parse it.
        suffix = key.split("|")[-1].split(":")
        if kind in ("acoustic-v6", "arithmetic-v3"):
            expected = 15 if kind == "acoustic-v6" else 9
            if len(suffix) != expected:
                raise ValueError("Invalid Vulkan geometry")
            try:
                ints = list(map(int, suffix))
                c = ints[3 if kind == "acoustic-v6" else 2]
                if c not in (3, 8, 16):
                    raise ValueError
            except ValueError:
                raise ValueError("Invalid Vulkan geometry") from None
        name = editor._filename(kind, key)
        if name in records:
            raise ValueError("Duplicate Vulkan configuration record")
        quoted = '"' + key.replace("\\", "\\\\").replace('"', '\\"') + '"'
        records[name] = quoted + " " + " ".join(map(str, values))
    return records


def import_profile(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Hardware profile file is too large")
    data = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant,
                      object_pairs_hook=_object)
    if (not isinstance(data, dict) or data.get("format") != FORMAT
            or type(data.get("version")) is not int or data["version"] != VERSION):
        raise ValueError("Unsupported hardware profile format")
    backend, profile = data.get("backend"), data.get("profile")
    if backend not in ("cpu", "vulkan") or not isinstance(profile, dict):
        raise ValueError("Invalid hardware profile")
    current = opt.identity(backend)
    saved = profile.get("identity")
    if not isinstance(saved, list) or not saved or saved[0] != current[0]:
        raise ValueError("Incompatible hardware profile schema")
    if (backend == "cpu" or profile.get("engine")=="cpugrad") and not opt.compatible_identity(saved, current):
        raise ValueError("Fast CPU profile does not match this computer's CPU/OS/affinity")
    _validate_rows(backend, profile.get("results"))
    if "benchmark_results" in profile:
        _validate_rows(backend, profile["benchmark_results"])
    if "manual_choices" in profile and (not isinstance(profile["manual_choices"], list)
            or any(not isinstance(item, dict) or not isinstance(item.get("label"), str)
                   or not isinstance(item.get("values"), list)
                   for item in profile["manual_choices"])):
        raise ValueError("Invalid manual choice summary")
    native = _native_records(data.get("native")) if backend == "vulkan" and profile.get("engine")!="cpugrad" else {}
    if profile.get("engine")=="cpugrad" and data.get("native") != []:
        raise ValueError("Unexpected native records in cpugrad profile")
    if backend == "cpu" and data.get("native") != []:
        raise ValueError("Unexpected native records in CPU profile")
    # Keep the original hardware and measurements as provenance, but mark
    # externally sourced settings as unmeasured on this installation.
    result = {k: profile[k] for k in ("engine", "results", "benchmark_results", "completed",
                                     "manual_choices") if k in profile}
    result.update(identity=current, source_identity=profile.get("source_identity", saved),
                  generation=uuid.uuid4().hex, manual=True, imported=True)
    # Validate that all values can actually be serialized before publication.
    json.dumps(result, allow_nan=False)
    folder = opt.root() / result["generation"]
    try:
        if native or (backend=="vulkan" and profile.get("engine")=="cpugrad"):
            folder.mkdir(parents=True)
            for name, content in native.items():
                (folder / name).write_text(content, encoding="utf-8")
        opt.write_profile(backend, result)
    except Exception:
        if folder.is_dir():
            import shutil
            shutil.rmtree(folder)
        raise
    return backend
