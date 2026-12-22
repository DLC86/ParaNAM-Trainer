"""Offline capture QA. No audio, labels or capture status are rewritten."""
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import AudioDeviceError, CaptureCancelled, peak_to_dbfs
from ._asio_stream import check_timing, transfer
from ._capture_duplicates import check_return_duplicates
from .latency import PlayedPreamble, measure_delay
from .output_gain import is_volume_calibration_minimum, volume_control
from .planner import CAPTURES_RAW_DIRNAME, RAW_MANIFEST_FILENAME
from .project import QAModel
from .session import (CLIPPING_THRESHOLD, MAX_CAPTURE_DRIFT_SAMPLES,
    REPLICATE_ESR_THRESHOLD, CaptureAudit, alignment_lead, audit_problems,
    replicate_esr, _TIMING_MARGIN_WARNING)

_READ_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError, AssertionError, EOFError)


def _cancel(cancel):
    if cancel is not None and cancel():
        raise CaptureCancelled()


def _read(path, rate):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != rate or samples.shape[1] != 1 or not len(samples):
        raise ValueError(f"{Path(path).name}: expected nonempty mono audio at {rate} Hz")
    if not np.isfinite(samples).all():
        raise ValueError(f"{Path(path).name}: non-finite audio")
    return samples[:, 0]


def _raw_file(base, name, rate):
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("Missing or invalid raw WAV filename")
    return _read(base / name, rate)


def _signal_checks(dry, wet, rate, delay, cancel, *, duplicates=True):
    """Check exact copies and isolated zeros without inventing callback edges."""
    start = max(0, delay)
    stop = min(len(wet), len(dry) + delay)
    if stop <= start:
        return []
    x, y = dry[start-delay:stop-delay], wet[start:stop]
    notes = check_return_duplicates(x, y, rate, {}, cancel) if duplicates else []
    # This is only a warning: historical callbacks were not archived.
    changes = np.flatnonzero(np.diff((y == 0).astype(np.int8), prepend=0, append=0))
    for a, b in zip(changes[::2], changes[1::2]):
        _cancel(cancel)
        if b-a >= 64 and a >= 64 and b+64 <= len(y):
            if (np.max(np.abs(y[a-64:a])) >= 1e-4
                    and np.max(np.abs(y[b:b+64])) >= 1e-4
                    and np.max(np.abs(x[a:b])) >= 1e-4):
                notes.append(f"Possible unexpected digital silence near {(start+a)/rate:.3f} seconds.")
                break
    return notes


def _raw_pass(base, record, rate, cancel, silent=False):
    """Repeat the timing/return checks using immutable archived stimulus WAVs."""
    _cancel(cancel)
    main = _raw_file(base, record["raw"], rate)
    send = _raw_file(base, record.get("main_playback") or record["playback"], rate)
    n, count = int(record["preamble_samples"]), int(record["input_samples"])
    if len(main) != len(send) or n <= 0 or count <= 0 or n+count > len(send):
        raise ValueError("Invalid raw recording geometry")
    notes, limited = [], []
    amp = measure_delay(main, PlayedPreamble.from_playback(send, n, rate))
    loop = bool(record.get("raw_loopback"))
    if loop:
        wet = _raw_file(base, record["raw_loopback"], rate)
        dry = _raw_file(base, record["playback"], rate)
        if len(wet) != len(main) or len(dry) != len(main):
            raise ValueError("Raw loopback lengths differ")
        latency = measure_delay(wet, PlayedPreamble.from_playback(dry, n, rate))
        if np.max(np.abs(wet)) >= CLIPPING_THRESHOLD:
            notes.append("Clean loopback clipped.")
    else:
        wet, dry, latency = main, send, amp
        limited.append("no clean loopback; program sample continuity cannot be proven")
    end = None
    post = record.get("postamble_samples")
    if post and n+count+int(post) <= len(dry):
        offset = n+count
        end = measure_delay(wet[offset:], PlayedPreamble.from_playback(dry[offset:], int(post), rate))
    elif not silent:
        limited.append("ending timing marks not retained")
    if not silent or loop:
        if not latency.ok:
            notes.append("Startup timing impulses missing or disagree; recapture recommended.")
        if end is not None:
            if not end.ok:
                notes.append("Ending timing impulses missing or disagree; recapture recommended.")
            elif latency.ok and latency.peak_delay is not None and end.peak_delay is not None:
                drift = end.peak_delay-latency.peak_delay
                limit = min(1., max(MAX_CAPTURE_DRIFT_SAMPLES,
                    3*math.hypot(latency.peak_delay_error, end.peak_delay_error)))
                if abs(drift) >= limit-1e-9:
                    notes.append(f"Timing changed by {drift:+.3f} samples (limit {limit:.3f}); recapture recommended.")
    if np.max(np.abs(main)) >= CLIPPING_THRESHOLD:
        notes.append("Raw return clipped.")
    if loop and latency.ok and latency.peak_delay is not None:
        delay = int(round(latency.peak_delay))
        if delay < 0 or delay+n > len(wet):
            limited.append("loopback reference window unavailable")
        else:
            try:
                ref = transfer(dry[:n], wet[delay:delay+n], rate)
                measured = check_timing(dry, wet, rate, delay, ref,
                    require_measurable=False, cancel=cancel)
                if not measured:
                    limited.append("no reliable loopback program timing windows")
            except AudioDeviceError as exc:
                notes.append(str(exc).split("This capture was not saved.")[0].strip())
    if not silent:
        # Raw detector independently measures the startup offset. The generic
        # silence check aligns the dry signal to the measured amp-return peak.
        notes.extend(check_return_duplicates(send, main, rate, {}, cancel))
        # Do not run the expensive duplicate scan twice.
        notes.extend(_signal_checks(send, main, rate, int(amp.peak_delay or 0), cancel, duplicates=False))
    limited.append("live timestamp/overflow events and exact callback boundaries not retained")
    return notes, limited, latency, end, amp, loop


def recheck_all_captures(project, project_dir, progress=None, cancel=None):
    """Stage QA on a project snapshot; commit to memory only after completion."""
    root = Path(project_dir)
    rate = int(project.sample_rate or 48000)
    base = root / CAPTURES_RAW_DIRNAME
    records = {}
    try:
        manifest = json.loads((base / RAW_MANIFEST_FILENAME).read_text(encoding="utf-8-sig"))
        records = {r["y_path"]: r for r in manifest["captures"]}
    except _READ_ERRORS:
        pass
    entries = [e for e in project.entries if e.status == "captured" and not e.synthetic_mute]
    synthetic = sum(e.status == "captured" and e.synthetic_mute for e in project.entries)
    staged, audits = [], []
    last_path, last_dry = None, None
    for index, entry in enumerate(entries):
        _cancel(cancel)
        if progress is not None:
            progress(index/max(1, len(entries)))
        qa = entry.qa.model_copy(deep=True) if entry.qa else QAModel()
        qa.recheck_messages, qa.recheck_unavailable = [], []
        notes, limited = qa.recheck_messages, qa.recheck_unavailable
        silent = entry.split == "gain" and entry.user_metadata.get("output_gain", {}).get("silent_minimum")
        qa.replicate_esr = None
        qa.messages = [m for m in qa.messages if not m.startswith(
            ("Replicate ESR ", "Clipping: peak ", "Capture is near-silent "))]
        x = y = None
        try:
            y = _read(root / entry.y_path, rate)
            peak = float(np.max(np.abs(y)))
            qa.peak, qa.clipping = peak_to_dbfs(peak), peak >= CLIPPING_THRESHOLD
            if qa.clipping:
                notes.append(f"Clipping: peak {qa.peak:.1f} dBFS. Recapture recommended.")
            if peak < 1e-4 and not silent and not is_volume_calibration_minimum(project, entry):
                notes.append(f"Capture is near-silent (peak {qa.peak:.1f} dBFS).")
        except _READ_ERRORS as exc:
            qa.peak = qa.clipping = None
            notes.append(f"Saved return cannot be checked: {exc}")
        try:
            path = project.input_for_entry(entry)
            if path != last_path:
                last_dry = _read(root / path, rate)
                last_path = path
            x = last_dry
            if y is not None and x.shape != y.shape:
                notes.append(f"Dry/return sample counts differ ({len(x)} / {len(y)}).")
                x = None
        except _READ_ERRORS as exc:
            limited.append(f"dry input unavailable: {exc}")
        record = None if entry.validation_from_tail else records.get(entry.y_path)
        if record:
            passes = record.get("passes") or [record]
            if entry.capture_passes and len(passes) != entry.capture_passes:
                limited.append("not all original raw passes are available")
            for number, take in enumerate(passes, 1):
                prefix = f"Pass {number}: " if len(passes) > 1 else ""
                try:
                    findings, unavailable, latency, end, amp, loop = _raw_pass(
                        base, take, rate, cancel, silent)
                    notes.extend(prefix + s for s in findings)
                    limited.extend(prefix + s for s in unavailable)
                    if number == 1 and not silent:
                        qa.impulse_detected = latency.detected
                        qa.peak_delay = latency.peak_delay
                        qa.blip_delays = list(latency.blip_delays)
                        qa.loopback_delay = latency.delay if loop else None
                        qa.amp_return_delay = amp.delay
                        qa.end_timing_detected = end.ok if end else None
                        qa.end_delay = end.peak_delay if end and end.ok else None
                        qa.clock_drift_samples = (end.peak_delay-latency.peak_delay
                            if end and end.ok and latency.ok and end.peak_delay is not None
                            and latency.peak_delay is not None else None)
                        if loop and latency.ok and entry.delay is not None:
                            shift = qa.subsample_shift or 0.
                            if latency.delay is not None and entry.delay-shift > latency.delay+1e-9:
                                notes.append(_TIMING_MARGIN_WARNING + "; recapture recommended.")
                            if latency.peak_delay is not None:
                                residual = entry.delay-shift-latency.peak_delay
                                audits.append(CaptureAudit(entry.y_path, residual=residual,
                                    offset=residual+alignment_lead(project)))
                except CaptureCancelled:
                    raise
                except _READ_ERRORS as exc:
                    limited.append(prefix + f"raw timing/integrity unavailable: {exc}")
        else:
            limited.append("raw recording unavailable; live timing checks cannot be repeated")
        if x is not None and y is not None and not silent:
            notes.extend(_signal_checks(x, y, rate,
                int(qa.imported_delay or 0) if entry.validation_from_tail else int(entry.delay or 0), cancel))
        # Always recompute the final WAV's Replicate ESR, including old entries
        # that have no QA or stored score. It is a metric, not a timing pass.
        if x is not None and y is not None and entry.split != "gain":
            delay = (qa.imported_delay or 0) if entry.validation_from_tail else entry.delay
            if delay is not None:
                qa.replicate_esr = replicate_esr(x, y, rate, delay)
            if qa.replicate_esr is not None and qa.replicate_esr > REPLICATE_ESR_THRESHOLD:
                notes.append(f"Replicate ESR {qa.replicate_esr:.8g} exceeds {REPLICATE_ESR_THRESHOLD:g}.")
        repeat_path = entry.user_metadata.get("output_gain", {}).get("repeat_y_path")
        if repeat_path:
            try:
                repeat = _read(root / repeat_path, rate)
                if y is not None and repeat.shape != y.shape:
                    notes.append("Repeated max-volume return has a different sample count.")
                if np.max(np.abs(repeat)) >= CLIPPING_THRESHOLD:
                    notes.append("Repeated max-volume return clipped.")
                    qa.clipping = True
            except _READ_ERRORS as exc:
                limited.append(f"max-volume repeat unavailable: {exc}")
        staged.append((entry, qa))
    _cancel(cancel)
    by_path = {e.y_path: qa for e, qa in staged}
    details = []
    for message in audit_problems(audits):
        matched = next((p for p in by_path if message.startswith(p+":")), None)
        if matched is None:
            details.append(message)
        else:
            by_path[matched].recheck_messages.append(message[len(matched)+2:])
    # Re-run the existing Linear Volume scalar-only screen without changing
    # the user's calibration decision, the curve, or the capture plan.
    from .volume_linearity import classify_volume_capture
    control = volume_control(project)
    if control:
        rows = [e for e in entries if e.split == "gain"
            and e.user_metadata.get("output_gain", {}).get("context") == "max"]
        ref = next((e for e in rows if e.params.get(control.name) == control.max), None)
        if ref:
            try:
                reference = _read(root / ref.y_path, rate)
                path = ref.user_metadata.get("output_gain", {}).get("repeat_y_path")
                repeat = _read(root / path, rate) if path else None
                for entry in rows:
                    _cancel(cancel)
                    if entry is ref or entry.user_metadata.get("output_gain", {}).get("silent_minimum"):
                        continue
                    qa = by_path[entry.y_path]
                    try:
                        result = classify_volume_capture(reference, _read(root / entry.y_path, rate),
                            rate, repeat_reference=repeat)
                        if result["status"] == "nonlinear":
                            qa.recheck_messages.append(f"Linear Volume null test: {result['residual_db']:.2f} dB residual (nonlinear).")
                        elif result["status"] == "inconclusive":
                            qa.recheck_unavailable.append("Linear Volume: "+result.get("reason", "inconclusive"))
                    except _READ_ERRORS as exc:
                        qa.recheck_unavailable.append(f"Linear Volume comparison unavailable: {exc}")
            except _READ_ERRORS as exc:
                for entry in rows:
                    by_path[entry.y_path].recheck_unavailable.append(f"Linear Volume reference unavailable: {exc}")
        elif rows:
            for entry in rows:
                by_path[entry.y_path].recheck_unavailable.append("Linear Volume maximum reference unavailable.")
    _cancel(cancel)
    warnings = limited_count = 0
    for entry, qa in staged:
        qa.recheck_messages = list(dict.fromkeys(qa.recheck_messages))
        qa.recheck_unavailable = list(dict.fromkeys(qa.recheck_unavailable))
        warnings += bool(qa.recheck_messages)
        limited_count += bool(qa.recheck_unavailable)
        if qa.recheck_messages or qa.recheck_unavailable:
            details.append(entry.y_path+": "+"; ".join(qa.recheck_messages+
                ["Unavailable: "+s for s in qa.recheck_unavailable]))
    for entry, qa in staged:
        entry.qa = qa
    if progress is not None:
        progress(1.)
    return dict(checked=len(staged), warnings=warnings, limited=limited_count,
                synthetic=synthetic, details=details)
