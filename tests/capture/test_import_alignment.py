import numpy as np
import pytest

from nam.capture.import_alignment import detect_import_delay


def shifted(x, offset):
    y = np.zeros_like(x)
    if offset > 0:
        y[offset:] = x[:-offset]
    elif offset < 0:
        y[:offset] = x[-offset:]
    else:
        y[:] = x
    return y


@pytest.mark.parametrize("offset", [-123, 0, 529])
def test_nam_v3_blips(offset):
    rate = 48000
    x = np.zeros(rate * 14, dtype=np.float32)
    x[[int(10.5 * rate), int(11.5 * rate)]] = .8
    assert detect_import_delay(x, -.5 * shifted(x, offset), rate) == (offset, "timing impulses")


@pytest.mark.parametrize("offset", [-25, 0, 217])
def test_program_correlation(offset):
    rate = 8000
    x = np.random.default_rng(42).normal(0, .1, rate*8)
    y = np.tanh(3 * shifted(x, offset))
    assert detect_import_delay(x, y, rate) == (offset, "program correlation")


def test_ambiguous_audio_is_not_shifted():
    rate = 8000
    sine = np.sin(np.arange(rate*8) * 2*np.pi*400/rate)
    assert detect_import_delay(sine, shifted(sine, 25), rate) is None
    assert detect_import_delay(sine, np.zeros_like(sine), rate) is None
    rng = np.random.default_rng(5)
    x = rng.normal(0, .1, rate*8)
    y = shifted(x, 100)
    y[len(y)//2:] = shifted(x, 300)[len(y)//2:]
    assert detect_import_delay(x, y, rate) is None
