"""Bolt's versioned module catalog and frozen, opt-in module settings."""
from __future__ import annotations

import math
import re
from copy import deepcopy


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_choices(choices):
    """Preserve values, never drop or repair unknown settings silently."""
    if not isinstance(choices, dict):
        raise ValueError("Bolt modules must be an object")
    for name, options in choices.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name) or not isinstance(options, dict):
            raise ValueError(f"Invalid Bolt module: {name}")
        for key, value in options.items():
            if not isinstance(key, str) or not _number(value):
                raise ValueError(f"Bolt module {name}.{key} must have a finite numeric value")
    return deepcopy(choices)


def parse_catalog(payload):
    """Read the exact B5 schema. Unknown future keys are fine; unknown versions are not."""
    if (not isinstance(payload, dict) or type(payload.get("version")) is not int
            or payload["version"] != 1 or not isinstance(payload.get("modules"), list)):
        raise ValueError("Unsupported Bolt module catalog")
    modules = {}
    for module in payload["modules"]:
        if not isinstance(module, dict):
            raise ValueError("Invalid Bolt module declaration")
        name = module.get("name")
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name) or name in modules
                or not isinstance(module.get("title"), str) or not isinstance(module.get("about"), str)
                or type(module.get("static")) is not bool or type(module.get("replaces_waveform")) is not bool
                or not isinstance(module.get("options"), list)):
            raise ValueError(f"Invalid Bolt module declaration: {name}")
        seen = set()
        for option in module["options"]:
            if not isinstance(option, dict):
                raise ValueError(f"Invalid option in Bolt module {name}")
            key = option.get("name")
            if (not isinstance(key, str) or not key or key in seen
                    or not all(_number(option.get(k)) for k in ("min", "max", "default"))
                    or not option["min"] <= option["default"] <= option["max"]
                    or not isinstance(option.get("unit"), str) or not isinstance(option.get("about"), str)):
                raise ValueError(f"Invalid Bolt module option: {name}.{key}")
            seen.add(key)
        modules[name] = deepcopy(module)
    return modules


def module_problem(choices, waveform):
    """A ParaNAM alias can overwrite an explicitly selected module in Bolt."""
    validate_choices(choices)
    if waveform == "dual_file_esr_level" and "rms_level" in choices:
        return ("RMS level is already included by Dual File-normalized ESR + RMS level (dB). "
                "Disable the explicit rms_level module or choose another waveform loss.")
    return None
