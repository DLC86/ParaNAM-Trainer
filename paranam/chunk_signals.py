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
    source, start, stop = source_region(root, preferences)
    stat = (root / source).stat()
    return dict(strategy_version=2, custom_input=source,
                source_mode=preferences.get("input_mode", "custom"),
                source_start=start, source_stop=stop,
                chunk_samples=chunk_frames(preferences, stop - start),
                custom_input_stat=[stat.st_size, stat.st_mtime_ns])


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


def source_region(directory, preferences):
    root = Path(directory)
    source = source_for_chunks(root, preferences)
    info = _info(root / source)
    # Stock inputs already contain the held-out initial/final references.
    # Custom chunk sources are raw WAVs, without those generated references.
    stock = preferences.get("input_mode") in STOCK_INPUTS
    start = 10 * RATE if stock else 0
    stop = info.frames - (9 * RATE if stock else 0)
    if stop <= start:
        raise ValueError("The selected training WAV has no training region")
    return source, start, stop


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
    source, source_start, source_stop = source_region(root, preferences)
    anchor_frames = source_stop - source_start
    frames = chunk_frames(preferences, anchor_frames)
    stat = (root / source).stat()
    config = dict(strategy_version=2, source=source,
                  source_stat=[stat.st_size, stat.st_mtime_ns],
                  source_start=source_start, source_stop=source_stop,
                  chunk_samples=frames, anchor_samples=anchor_frames, sample_rate=RATE)
    anchor_start = source_start
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path("signals") / ("chunks-" + digest)
    manifest_path = root / folder / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        starts = list(range(source_start, source_stop, frames))
        # A partial final chunk reuses the last full chunk, sample exactly.
        starts = list(dict.fromkeys(min(start, source_stop - frames) for start in starts))
        manifest = dict(version=2, **config, lead_samples=10 * RATE, tail_samples=9 * RATE,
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
