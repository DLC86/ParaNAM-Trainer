"""Filtering capture rows without changing the capture plan or row identities."""
import math


def matches_control(params, control, operator, value):
    if not control or not value.strip():
        return True
    if control not in params:
        return False
    actual = params[control]
    try:
        a, b = float(actual), float(value.replace(",", "."))
    except (ValueError, TypeError):
        return operator == "=" and str(actual).casefold() == value.strip().casefold()
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if operator == "<":
        return a < b
    if operator == ">":
        return a > b
    return math.isclose(a, b, rel_tol=5e-6, abs_tol=1e-8)
