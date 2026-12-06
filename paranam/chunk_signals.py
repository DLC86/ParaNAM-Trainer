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


def input_signature(directory, preferences):
    root = Path(directory)
    result = {key: preferences.get(key, default) for key, default in (
        ("custom_input", ""), ("chunk_anchor", ""), ("chunk_seconds", 10.0), ("anchor_seconds", 10.0))}
    result["custom_input"] = source_for_chunks(directory, preferences)
    mode = preferences.get("input_mode", "custom")
    if mode not in ("custom", "chunks"):
        result["source_mode"] = mode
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
    source = source_for_chunks(root, preferences)
    seconds = preferences.get("chunk_seconds", 10.0)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 1 <= seconds <= 600:
        raise ValueError("Chunk length must be between 1 and 600 seconds")
    frames = round(seconds * RATE)
    info = _info(root / source)
    # The bundled inputs include the fixed 10 s lead and 9 s evaluation tail.
    # Preserve the existing raw-custom chunk behavior for older projects.
    stock = preferences.get("input_mode") in STOCK_INPUTS
    source_start = 10 * RATE if stock else 0
    source_stop = info.frames - (9 * RATE if stock else 0)
    if source_stop <= source_start:
        raise ValueError("The selected training WAV has no training region")
    frames = min(frames, source_stop - source_start)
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
    if stock:
        config.update(source_start=source_start, source_stop=source_stop)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path("signals") / ("chunks-" + digest)
    manifest_path = root / folder / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        starts = list(range(source_start, source_stop, frames))
        # A partial final chunk reuses the last full chunk, sample exactly.
        starts = list(dict.fromkeys(min(start, source_stop - frames) for start in starts))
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
    if project.capture_type != "parametric" or not chunks_enabled(preferences):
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
