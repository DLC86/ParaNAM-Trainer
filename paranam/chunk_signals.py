"""Shared dry signals: one fixed anchor and round-robin source slices."""

import hashlib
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


def input_signature(directory, preferences, *, version=None):
    root = Path(directory)
    source, start, stop = source_region(root, preferences)
    stat = (root / source).stat()
    signature = dict(strategy_version=PADDED_CHUNK_VERSION, custom_input=source,
                     source_mode=preferences.get("input_mode", "custom"),
                     source_start=start, source_stop=stop,
                     chunk_samples=chunk_frames(preferences, stop - start),
                     custom_input_stat=[stat.st_size, stat.st_mtime_ns])
    if version is not None:
        return {**signature, "strategy_version": version}
    legacy_version = 5 if preferences.get("input_mode") in STOCK_INPUTS else 4
    legacy = {**signature, "strategy_version": legacy_version}
    # Keep an applied plan's original dry files until its settings change.
    return legacy if preferences.get("chunk_applied_settings") == legacy else signature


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
    config = dict(strategy_version=version, source=source,
                  source_stat=signature["custom_input_stat"],
                  source_start=source_start, source_stop=source_stop,
                  chunk_samples=frames, anchor_samples=anchor_frames, sample_rate=RATE)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path("signals") / ("chunks-" + digest)
    manifest_path = root / folder / "manifest.json"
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


def ensure_chunk(directory, preferences, manifest, index):
    root = Path(directory)
    chunk = manifest["chunks"][index % len(manifest["chunks"]) ]
    path = root / chunk["input_path"]
    if not path.is_file():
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
        audio = np.concatenate((
            lead,
            _samples(anchor_path, anchor_start, anchor_start + manifest["anchor_samples"]),
            _samples(root / manifest["source"], chunk["start"], chunk["stop"]),
            np.zeros(manifest.get("esr_guard_samples", 0), dtype="float64"),
            tail,
        ))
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

