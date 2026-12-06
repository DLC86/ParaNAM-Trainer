"""Shared dry signals: one fixed anchor and round-robin source slices."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from nam.capture.project import atomic_write_json
from .signals import asset_path

RATE = 48000


def input_signature(directory, preferences):
    root = Path(directory)
    result = {key: preferences.get(key, default) for key, default in (
        ("custom_input", ""), ("chunk_anchor", ""), ("chunk_seconds", 10.0), ("anchor_seconds", 10.0))}
    for key in ("custom_input", "chunk_anchor"):
        if result[key]:
            path = root / result[key]
            if not path.is_file():
                raise ValueError("Choose existing custom and anchor WAV files")
            stat = path.stat()
            result[key + "_stat"] = [stat.st_size, stat.st_mtime_ns]
    return result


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


def chunk_plan(directory, preferences):
    root = Path(directory)
    source = preferences.get("custom_input")
    if not source or not (root / source).is_file():
        raise ValueError("Choose a custom training WAV for Anchor + chunks")
    seconds = preferences.get("chunk_seconds", 10.0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 1 <= seconds <= 600:
        raise ValueError("Chunk length must be between 1 and 600 seconds")
    frames = round(seconds * RATE)
    info = _info(root / source)
    if info.frames < frames:
        raise ValueError("The custom training WAV must be at least one full chunk long")
    anchor = preferences.get("chunk_anchor") or None
    anchor_seconds = preferences.get("anchor_seconds", 10.0)
    if isinstance(anchor_seconds, bool) or not isinstance(anchor_seconds, (int, float)) or not math.isfinite(anchor_seconds) or not 10 <= anchor_seconds <= 600:
        raise ValueError("Anchor length must be between 10 and 600 seconds")
    anchor_frames = round(anchor_seconds * RATE)
    anchor_path = root / anchor if anchor else asset_path("standard.wav")
    anchor_start = 0 if anchor else 10 * RATE
    if _info(anchor_path).frames < anchor_start + anchor_frames:
        raise ValueError("The anchor WAV is shorter than the requested anchor length")
    # Source imports use immutable unique names. Stat signatures also invalidate
    # generated signals if a user edits an imported file outside the application.
    def signature(path):
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns]
    config = dict(source=source, source_stat=signature(root / source),
                  anchor=anchor, anchor_stat=signature(anchor_path),
                  chunk_samples=frames, anchor_samples=anchor_frames, sample_rate=RATE)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path("signals") / ("chunks-" + digest)
    manifest_path = root / folder / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        starts = list(range(0, info.frames, frames))
        # A partial final chunk reuses the last full chunk, sample exactly.
        starts = list(dict.fromkeys(min(start, info.frames - frames) for start in starts))
        manifest = dict(version=1, **config, lead_samples=10 * RATE, tail_samples=9 * RATE,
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
        anchor = preferences.get("chunk_anchor")
        anchor_path = root / anchor if anchor else asset_path("standard.wav")
        anchor_start = manifest["anchor_start"]
        with sf.SoundFile(asset_path("standard.wav")) as standard:
            lead = standard.read(10 * RATE, dtype="float64")
            standard.seek(len(standard) - 9 * RATE)
            tail = standard.read(9 * RATE, dtype="float64")
        audio = np.concatenate((
            lead,
            _samples(anchor_path, anchor_start, anchor_start + manifest["anchor_samples"]),
            _samples(root / manifest["source"], chunk["start"], chunk["stop"]),
            tail,
        ))
        temporary = path.with_suffix(".pending.wav")
        try:
            sf.write(temporary, audio, RATE, subtype="PCM_24")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return chunk["input_path"]


def assign_chunks(project, directory, preferences, existing=None):
    if preferences.get("input_mode") != "chunks":
        return
    manifest = chunk_plan(directory, preferences)
    # Simultaneous input routes share one physical playback at each setting.
    mapped = {c.name for c in project.control_specs() if getattr(c, "input_channels", None)}
    groups = {}
    def key_for(entry):
        return (entry.capture_id, tuple(sorted((k, v) for k, v in entry.params.items() if k not in mapped)))
    retained = {}
    if existing is not None and preferences.get("chunk_applied_settings") == input_signature(directory, preferences):
        retained = {key_for(e): e.input_path for e in existing.entries if e.split == "train" and e.input_path}
    for entry in project.entries:
        if entry.split != "train":
            continue
        key = key_for(entry)
        index = groups.setdefault(key, len(groups))
        entry.input_path = retained.get(key) or ensure_chunk(directory, preferences, manifest, index)
