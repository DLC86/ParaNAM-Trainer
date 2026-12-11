"""Find exactly repeated PCM fragments after a duplex recording."""

import numpy as np

from .audio import AudioDeviceError, CaptureCancelled
from .latency import BlipPreamble


_WINDOW = 64
_MIN_REJECT_MATCHES = 4


def _return_delay(playback, recorded, rate):
    """Estimate the dry/return offset from the isolated startup timing impulses."""
    delays = []
    search = rate // 2
    if search < _WINDOW:
        return 0
    for marker in BlipPreamble(rate).blip_locations:
        if marker + search > len(playback) or marker < search // 2:
            return 0
        if not playback[marker] or np.count_nonzero(
            playback[marker - search // 2:marker + search // 2]
        ) != 1:
            return 0
        response = np.abs(recorded[marker:marker + search])
        peak = int(np.argmax(response))
        if response[peak] < 1e-4:
            return 0
        delays.append(peak)
    return min(delays) if max(delays) - min(delays) <= 2 else 0


def _matching_windows(samples, stride, cancel):
    # Fingerprint sparse taps across each window, then confirm candidates
    # sample for sample. Sort bounded pieces with a half-second lookahead.
    for offset in range(0, len(samples) - _WINDOW + 1, stride):
        if cancel is not None and cancel():
            raise CaptureCancelled()
        piece = np.ascontiguousarray(
            samples[offset:offset + 2 * stride + _WINDOW - 1], dtype=np.float32
        ).view(np.uint32)
        size = len(piece) - _WINDOW + 1
        keys = np.zeros(size, dtype=np.uint64)
        for tap in (0, 7, 17, 31, 53, 63):
            keys *= np.uint64(0x9e3779b1)
            keys += piece[tap:tap + size]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.arange(0, min(stride, size), _WINDOW)
        lows = np.searchsorted(sorted_keys, keys[starts], side="left")
        highs = np.searchsorted(sorted_keys, keys[starts], side="right")
        for first, lo, hi in zip(starts, lows, highs):
            if not 1 < hi - lo <= 32:
                continue
            start = offset + int(first)
            window = samples[start:start + _WINDOW]
            if np.ptp(window) < 1e-4 or np.unique(window).size < _WINDOW // 2:
                continue
            for other in order[lo:hi]:
                lag = int(other) - int(first)
                if _WINDOW <= lag <= stride and np.array_equal(
                    window, samples[start + lag:start + lag + _WINDOW]
                ):
                    yield start, lag


def _run_edges(samples, start, lag, limit):
    left = max(0, start - limit)
    right = min(len(samples) - lag, start + _WINDOW + limit)
    before = np.flatnonzero(samples[left:start] != samples[left + lag:start + lag])
    after = np.flatnonzero(
        samples[start + _WINDOW:right] != samples[start + lag + _WINDOW:right + lag]
    )
    run_start = left + int(before[-1]) + 1 if before.size else left
    run_end = start + _WINDOW + int(after[0]) if after.size else right
    return run_start, run_end


def check_return_duplicates(playback, recorded, rate, callback_sizes, cancel):
    """Warn about exact copies and reject recurring copies tied to callback edges."""
    samples = np.asarray(recorded)
    if samples.ndim == 1:
        samples = samples[:, None]
    warnings = []
    block_ends = {start + count: count for start, count in callback_sizes.items()}
    limit = min(8192, max(callback_sizes.values(), default=_WINDOW))
    for channel, ret in enumerate(samples.T, 1):
        delay = _return_delay(playback, ret, rate)
        scanned_until = {}
        signatures = {}
        first_warning = None
        for start, lag in _matching_windows(ret, max(_WINDOW, rate // 2), cancel):
            if start < scanned_until.get(lag, 0) or start < delay:
                continue
            end = start + _WINDOW
            dry = playback[start - delay:end - delay]
            later_dry = playback[start + lag - delay:end + lag - delay]
            if (
                max(np.max(np.abs(dry)), np.max(np.abs(later_dry))) < 1e-4
                or np.array_equal(dry, later_dry)
            ):
                continue
            left, right = _run_edges(ret, start, lag, limit)
            scanned_until[lag] = right
            if first_warning is None:
                first_warning = (start, lag)

            # A normal echo can have the same lag many times. Require copies
            # with recurring geometry on two actual callback edges as well.
            period = callback_sizes.get(left)
            width = right - left
            destination = right + lag
            if (
                period is None or block_ends.get(destination) != period
                or width > period or width > lag
                or np.max(np.abs(dry)) < 1e-4 or np.max(np.abs(later_dry)) < 1e-4
            ):
                continue
            signature = (lag, width, period, left % period)
            matches = signatures.setdefault(signature, {})
            if matches and left < next(reversed(matches.values())) + period:
                continue
            matches.setdefault(ret[left:left + _WINDOW].tobytes(), left)
            if len(matches) == _MIN_REJECT_MATCHES:
                first = next(iter(matches.values()))
                raise AudioDeviceError(
                    f"Recurring duplicated samples near {first / rate:.3f} seconds "
                    f"(Return {channel}, {width}-sample fragments repeated after {lag} samples "
                    f"on {period}-sample callback boundaries). Capture rejected."
                )
        if first_warning is not None:
            start, lag = first_warning
            warnings.append(
                f"Possible duplicated samples near {start / rate:.3f} seconds "
                f"(Return {channel}, {lag} samples apart). Check the recording for glitches "
                "or intentional echoes."
            )
    return warnings
