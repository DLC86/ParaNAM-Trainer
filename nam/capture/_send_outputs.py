"""Validate physical secondary sends before audio starts, including DAC headroom."""

import math

from .audio import AudioDeviceError


def maximum_output_level(sources):
    """Full-scale playback must fit after the largest physical Send boost."""
    return min(0.0, -max((source.get("level_offset_db", 0.0) for source in sources
                         if source.get("channel") is not None), default=0.0))


def send_output_gains(sources, *, main_channel, loopback_channel, maximum=None, peak=None):
    used = {main_channel, loopback_channel}
    result = []
    for source in sources or ():
        channel = source.get("channel")
        if channel is None:
            continue
        if (type(channel) is not int or channel < 1
                or maximum is not None and channel > maximum or channel in used):
            raise AudioDeviceError("Send outputs must use distinct available channels, separate from loopback.")
        offset = source.get("level_offset_db", 0.0)
        if not isinstance(offset, (float, int)) or not math.isfinite(offset) or abs(offset) > 400:
            raise AudioDeviceError("Invalid send calibration offset.")
        gain = 10 ** (offset / 20)
        if peak is not None and peak * gain > 1.0 + 1e-7:
            name = source.get("name", f"Send on output {channel}")
            raise AudioDeviceError(f"{name} calibration compensation would clip the output. Lower Output level by at least {20 * math.log10(peak * gain):.2f} dB.")
        used.add(channel)
        result.append((channel, gain))
    return tuple(result)
