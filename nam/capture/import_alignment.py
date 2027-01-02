"""Conservative integer alignment of offline dry/return WAV pairs.

Prefer isolated NAM timing impulses; otherwise require independent broadband
windows to agree. No resampling, gain adjustment or synthesized edge samples.
"""
import numpy as np


def detect_import_delay(dry, wet, rate):
    """Return (signed samples, method), or None when timing is ambiguous.

    Search at most 0.2 s in either direction. A positive offset means the
    return arrives later than the input (the dataset's delay convention).
    """
    from scipy.signal import correlate

    x, y = np.asarray(dry), np.asarray(wet)
    if x.ndim != 1 or y.shape != x.shape or rate <= 0 or len(x) < rate * 2:
        return None
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    margin = rate // 5
    # NAM v3 and other isolated two-blip inputs. Inspect the dry signal,
    # never assume that audio at these times is actually a timing marker.
    for first in (10.5, 0.5):
        markers = [round((first + i) * rate) for i in (0, 1)]
        if markers[-1] + margin >= len(x) or markers[0] < margin:
            continue
        delays = []
        for pos in markers:
            region = x[pos-margin:pos+margin+1]
            amplitude = abs(float(x[pos]))
            if amplitude < .05 or np.count_nonzero(np.abs(region) > amplitude * .001) != 1:
                break
            response = np.abs(y[pos-margin:pos+margin+1])
            peak = int(np.argmax(response))
            level = float(response[peak])
            if peak in (0, 2*margin) or level < 1e-4 or level < 12 * np.median(response):
                break
            delays.append(peak - margin)
        if len(delays) == 2 and abs(delays[0] - delays[1]) <= 1:
            return min(delays), "timing impulses"

    # Use distinct program windows, excluding the timing section. Normalize
    # correlation by local energy to tolerate level changes and inversion;
    # reject periodic, silent or inconsistent windows rather than guessing.
    width = rate
    positions = np.linspace(margin, len(x)-width-margin, 11, dtype=int)
    offsets = []
    for pos in positions:
        a = x[pos:pos+width].astype(np.float64)
        a -= a.mean()
        energy = np.dot(a, a)
        if energy < width * 1e-7:
            continue
        b = y[pos-margin:pos+width+margin].astype(np.float64)
        dots = correlate(b, a, mode="valid", method="fft")
        sums = np.r_[0., np.cumsum(b)]
        squares = np.r_[0., np.cumsum(b*b)]
        norm = np.sqrt(np.maximum(energy * (squares[width:] - squares[:-width]
                       - (sums[width:] - sums[:-width])**2 / width), 1e-20))
        scores = np.abs(dots) / norm
        peak = int(np.argmax(scores))
        score = scores[peak]
        if peak in (0, 2*margin) or score < .65:
            continue
        scores[max(0, peak-8):peak+9] = 0
        if score < 1.15 * scores.max():
            continue
        offsets.append(peak-margin)
    if len(offsets) < 3 or max(offsets)-min(offsets) > 1:
        return None
    return int(round(float(np.median(offsets)))), "program correlation"
