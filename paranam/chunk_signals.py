"""Shared dry signals: one fixed anchor and round-robin source slices."""

import hashlib
import io
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from nam.capture.project import atomic_write_json
from .signals import asset_path, install_signals

RATE = 48000
TIMING_SAMPLES = 10 * RATE
ESR_SAMPLES = 9 * RATE
ESR_GUARD_SAMPLES = 2 * RATE // 5
PADDED_CHUNK_VERSION = 6


STOCK_INPUTS = {
    "standard": ("input_standard.wav", {}),
    "tts": ("input_tts_v11.wav", {"include_tts": True}),
    "trunc": ("input_trunc.wav", {"include_trunc": True}),
    "faverooo": ("input_faverooo.wav", {"include_faverooo": True}),
}


def chunks_enabled(preferences):
    return preferences.get("capture_type", "parametric") == "parametric" and (
        preferences.get("signal_strategy") == "chunks"
        or preferences.get("input_mode") == "chunks"
    )


def source_for_chunks(directory, preferences):
    root = Path(directory)
    mode = preferences.get("input_mode", "custom")
    if mode in ("custom", "chunks"):
        source = preferences.get("custom_input")
        if not source or not (root / source).is_file():
            raise ValueError("Choose a custom training WAV for Anchor + chunks")
        return source
    if mode not in STOCK_INPUTS:
        raise ValueError("Unknown training input")
    override = preferences.get("chunk_source_overrides", {}).get(mode)
    if override and (root / override).is_file():
        return override
    if mode == "faverooo":
        legacy = preferences.get("faverooo_input")
        if legacy and (root / legacy).is_file():
            return legacy
    source, options = STOCK_INPUTS[mode]
    if not (root / source).is_file():
        install_signals(root, **options)
    return source


@lru_cache(maxsize=32)
def _source_digest(path, size, mtime_ns, ctime_ns):
    # File metadata is only an in-process cache key, never the signal identity.
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_config(signature):
    stock = signature["source_mode"] in STOCK_INPUTS
    anchor_start = TIMING_SAMPLES if stock else 0
    config = dict(strategy_version=signature["strategy_version"],
                  source=signature["custom_input"],
                  source_start=signature["source_start"], source_stop=signature["source_stop"],
                  chunk_samples=signature["chunk_samples"],
                  anchor_samples=signature["source_start"] - anchor_start, sample_rate=RATE)
    if "custom_input_stat" in signature:
        # Keep the original directory name of a migrated plan.
        config["source_stat"] = signature["custom_input_stat"]
    else:
        config["source_sha256"] = signature["source_sha256"]
    return config


def _manifest_path(root, signature):
    digest = hashlib.sha256(json.dumps(_manifest_config(signature), sort_keys=True).encode()).hexdigest()[:20]
    return root / "signals" / ("chunks-" + digest) / "manifest.json"


def _legacy_audio_matches(root, applied):
    """Prove copied legacy dry signals still match the source, without rewriting them."""
    try:
        manifest = json.loads(_manifest_path(root, applied).read_text(encoding="utf-8"))
        checked = 0
        for chunk in manifest["chunks"]:
            path = root / chunk["input_path"]
            if not path.is_file():
                continue
            expected = _chunk_audio(root, manifest, chunk)
            # Compare exactly in the PCM24 domain used when creating the dry files.
            with io.BytesIO() as buffer:
                sf.write(buffer, expected, RATE, format="WAV", subtype="PCM_24")
                buffer.seek(0)
                quantized, _ = sf.read(buffer, dtype="int32")
            actual, rate = sf.read(path, dtype="int32")
            if rate != RATE or not np.array_equal(actual, quantized):
                return False
            checked += 1
        return checked > 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return False


def input_signature(directory, preferences, *, version=None):
    root = Path(directory)
    source, start, stop = source_region(root, preferences)
    stat = (root / source).stat()
    digest = _source_digest(str(root / source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    signature = dict(strategy_version=PADDED_CHUNK_VERSION, custom_input=source,
                     source_mode=preferences.get("input_mode", "custom"),
                     source_start=start, source_stop=stop,
                     chunk_samples=chunk_frames(preferences, stop - start),
                     source_sha256=digest)
    if version is not None:
        return {**signature, "strategy_version": version}
    applied = preferences.get("chunk_applied_settings") or {}
    if applied.get("strategy_version") in (4, 5, PADDED_CHUNK_VERSION):
        candidate = {**signature, "strategy_version": applied["strategy_version"]}
        if "custom_input_stat" in applied:
            candidate["custom_input_stat"] = applied["custom_input_stat"]
        if applied == candidate:
            return applied
        if "source_sha256" not in applied and "custom_input_stat" in applied:
            old_candidate = {k: v for k, v in candidate.items() if k != "source_sha256"}
            if applied == old_candidate and (
                applied["custom_input_stat"] == [stat.st_size, stat.st_mtime_ns]
                or _legacy_audio_matches(root, applied)
            ):
                # Keep the old chunk paths/version, but verify by content from now on.
                preferences["chunk_applied_settings"] = candidate
                return candidate
    return signature


def _info(path):
    info = sf.info(path)
    if info.channels != 1 or info.samplerate != RATE:
        raise ValueError("Anchor and chunk inputs must be mono WAV files at 48 kHz")
    return info


def _samples(path, start, stop):
    audio, _ = sf.read(path, start=start, stop=stop, dtype="float64")
    if not np.isfinite(audio).all() or np.max(np.abs(audio), initial=0) > 1:
        raise ValueError("Anchor and chunk inputs must contain finite, unclipped audio")
    return audio


def _training_region(directory, preferences):
    source = source_for_chunks(directory, preferences)
    frames = _info(Path(directory) / source).frames
    if preferences.get("input_mode") in STOCK_INPUTS:
        start, stop = TIMING_SAMPLES, frames - ESR_SAMPLES
    else:
        start, stop = 0, frames
    if stop - start < 2 * RATE:
        raise ValueError("Anchor + chunks requires at least two seconds of training audio")
    return source, start, stop


def anchor_duration_limit(directory, preferences):
    """Leave at least one second of training audio for the rotating chunk."""
    _, start, stop = _training_region(directory, preferences)
    return (stop - start - RATE) / RATE


def source_region(directory, preferences):
    source, anchor_start, stop = _training_region(directory, preferences)
    seconds = preferences.get("anchor_seconds", 10.0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 1:
        raise ValueError("Fixed anchor duration must be at least one second")
    anchor_samples = min(round(seconds * RATE), stop - anchor_start - RATE)
    return source, anchor_start + anchor_samples, stop


def duration_limit(directory, preferences):
    _, start, stop = source_region(directory, preferences)
    return (stop - start) / RATE


def chunk_frames(preferences, limit):
    seconds = preferences.get("chunk_seconds", 10.0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 1:
        raise ValueError("Chunk duration must be at least one second")
    return min(round(seconds * RATE), limit)


def chunk_plan(directory, preferences):
    root = Path(directory)
    signature = input_signature(root, preferences)
    source = signature["custom_input"]
    source_start, source_stop = signature["source_start"], signature["source_stop"]
    stock = preferences.get("input_mode") in STOCK_INPUTS
    anchor_start = TIMING_SAMPLES if stock else 0
    anchor_frames = source_start - anchor_start
    remaining_frames = source_stop - source_start
    frames = signature["chunk_samples"]
    version = signature["strategy_version"]
    config = _manifest_config(signature)
    manifest_path = _manifest_path(root, signature)
    folder = manifest_path.parent.relative_to(root)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        count = (remaining_frames + frames - 1) // frames
        # Equal-length slices, with their starts distributed uniformly between
        # the first and last possible start. Any necessary overlap is spread
        # across the entire source, not concentrated at the end.
        starts = [source_start] if count == 1 else [
            source_start + i * (remaining_frames - frames) // (count - 1)
            for i in range(count)
        ]
        manifest = dict(version=version, **config, stock_input=stock,
                        lead_samples=TIMING_SAMPLES, tail_samples=ESR_SAMPLES,
                        esr_guard_samples=ESR_GUARD_SAMPLES if version == PADDED_CHUNK_VERSION else 0,
                        anchor_start=anchor_start, chunks=[
                            dict(start=start, stop=start + frames,
                                 input_path=(folder / f"chunk-{index:05d}.wav").as_posix())
                            for index, start in enumerate(starts)
                        ])
        atomic_write_json(manifest_path, manifest)
    return manifest


def _chunk_audio(root, manifest, chunk):
    anchor_path = root / manifest["source"]
    anchor_start = manifest["anchor_start"]
    if manifest["stock_input"]:
        lead = _samples(anchor_path, 0, manifest["lead_samples"])
        tail_start = manifest["source_stop"]
        tail = _samples(anchor_path, tail_start, tail_start + ESR_SAMPLES)
    else:
        # Custom files need the normal timing pre-roll and fixed held-out
        # ESR reference, independent of the user-selected anchor length.
        with sf.SoundFile(asset_path("standard.wav")) as standard:
            lead = standard.read(TIMING_SAMPLES, dtype="float64")
            standard.seek(len(standard) - ESR_SAMPLES)
            tail = standard.read(ESR_SAMPLES, dtype="float64")
    return np.concatenate((
        lead,
        _samples(anchor_path, anchor_start, anchor_start + manifest["anchor_samples"]),
        _samples(root / manifest["source"], chunk["start"], chunk["stop"]),
        np.zeros(manifest.get("esr_guard_samples", 0), dtype="float64"),
        tail,
    ))


def ensure_chunk(directory, preferences, manifest, index):
    root = Path(directory)
    chunk = manifest["chunks"][index % len(manifest["chunks"]) ]
    path = root / chunk["input_path"]
    if not path.is_file():
        audio = _chunk_audio(root, manifest, chunk)
        temporary = path.with_suffix(".pending.wav")
        try:
            sf.write(temporary, audio, RATE, subtype="PCM_24")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return chunk["input_path"]


def _spread_indices(count, total):
    """Select evenly spaced indices, including both ends when possible."""
    if count <= 0:
        return []
    if count == 1:
        return [(total - 1) // 2]
    return [i * (total - 1) // (count - 1) for i in range(count)]


def _balanced_indices(group_count, chunk_count):
    cycles, extra = divmod(group_count, chunk_count)
    return list(range(chunk_count)) * cycles + _spread_indices(extra, chunk_count)


def assign_chunks(project, directory, preferences, existing=None):
    if project.capture_type != "parametric" or not chunks_enabled(preferences):
        return
    root = Path(directory)
    manifest = chunk_plan(root, preferences)
    chunks = manifest["chunks"]
    # All channels recorded in the same physical take must use the same dry
    # signal, regardless of the virtual input-selector value.
    mapped = {c.name for c in project.control_specs() if getattr(c, "input_channels", None)}
    def key_for(entry):
        return (entry.capture_id, tuple(sorted((k, v) for k, v in entry.params.items() if k not in mapped)))
    groups = {}
    for entry in project.entries:
        if entry.split == "train" and not entry.user_metadata.get("drift_reference"):
            groups.setdefault(key_for(entry), []).append(entry)

    prior = {}
    if existing is not None and preferences.get("chunk_applied_settings") == input_signature(root, preferences):
        for entry in existing.entries:
            if (entry.split == "train" and not entry.user_metadata.get("drift_reference")
                    and entry.input_path and (root / entry.input_path).is_file()
                    and entry.status == "captured" and not entry.synthetic_mute
                    and existing.classification_for_entry(entry) is None):
                prior[key_for(entry)] = entry

    # Count physical non-classified takes, not channels, muted/avoided rows or
    # the repeated tube-drift reference. Keep recorded dry associations intact
    # and fill remaining slots to make the distribution as even as possible.
    active = [key for key, rows in groups.items()
              if any(project.classification_for_entry(row) is None for row in rows)]
    desired = _balanced_indices(len(active), len(chunks))
    quotas = [desired.count(i) for i in range(len(chunks))]
    usage = [0] * len(chunks)
    assigned = {}
    path_index = {chunk["input_path"]: i for i, chunk in enumerate(chunks)}
    for key in active:
        old = prior.get(key)
        if old is None:
            continue
        index = path_index.get(old.input_path)
        if index is None:
            metadata = old.user_metadata.get("input_chunk") or {}
            index = next((i for i, chunk in enumerate(chunks)
                          if chunk["start"] == metadata.get("start_sample")
                          and chunk["stop"] == metadata.get("stop_sample")), None)
        if index is not None:
            assigned[key] = (index, old.input_path)
            usage[index] += 1

    # Follow the round-robin sequence, skipping quotas already filled by
    # retained recordings. A changed plan can have unavoidable imbalances
    # because captured recordings must never be reassigned to another input.
    remaining = list(desired)
    for index, count in enumerate(usage):
        for _ in range(min(count, quotas[index])):
            remaining.remove(index)
    for key in active:
        if key in assigned:
            continue
        index = remaining.pop(0) if remaining else min(
            range(len(chunks)), key=lambda i: (usage[i], i))
        assigned[key] = (index, ensure_chunk(root, preferences, manifest, index))
        usage[index] += 1
    for key, rows in groups.items():
        if key not in assigned:
            # Classified entries still need a valid dry WAV if re-recorded or
            # used as a synthetic mute. They do not consume a physical quota.
            index = min(range(len(chunks)), key=lambda i: (usage[i], i))
            assigned[key] = (index, ensure_chunk(root, preferences, manifest, index))
        index, path = assigned[key]
        chunk = chunks[index]
        for entry in rows:
            entry.input_path = path
            entry.user_metadata["input_chunk"] = {
                "index": index,
                "count": len(chunks),
                "start_sample": chunk["start"],
                "stop_sample": chunk["stop"],
                "anchor_start_sample": manifest["anchor_start"],
                "anchor_stop_sample": manifest["anchor_start"] + manifest["anchor_samples"],
                "sample_rate": RATE,
            }
            if manifest.get("esr_guard_samples"):
                entry.user_metadata["input_chunk"]["esr_guard_samples"] = manifest["esr_guard_samples"]

