"""Format one-line benchmark summaries.

Only Python's standard library is used so this module can run anywhere.
"""

from __future__ import annotations

import math



def _validate_label(name, value):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    if "\n" in text or "\r" in text:
        raise ValueError(f"{name} must be a single-line value")
    return text


def _validate_number(name, value, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if positive and number <= 0:
        raise ValueError(f"{name} must be greater than 0")
    if nonnegative and number < 0:
        raise ValueError(f"{name} must be at least 0")
    return number


def _format_number(value):
    """Format a float compactly without unnecessary trailing zeros."""
    return f"{value:.5g}"


def format_summary(
    commit,
    model,
    batch,
    old_ms,
    new_ms,
    peak_mib,
    accuracy=None,
):
    """Return a single compact benchmark summary line.

    accuracy must be the boolean result of the caller's checks, or None.
    """
    commit = _validate_label("commit", commit)
    model = _validate_label("model", model)

    if isinstance(batch, bool) or not isinstance(batch, int):
        raise ValueError("batch must be a positive integer")
    if batch <= 0:
        raise ValueError("batch must be a positive integer")

    old_ms = _validate_number("old_ms", old_ms, positive=True)
    new_ms = _validate_number("new_ms", new_ms, positive=True)
    peak_mib = _validate_number("peak_mib", peak_mib, positive=True)

    speedup = old_ms / new_ms

    if accuracy is not None and not isinstance(accuracy, bool):
        raise ValueError("accuracy must be bool or None")
    status = {None: "UNTESTED", True: "PASS", False: "FAIL"}[accuracy]

    return (
        f"commit={commit} model={model} batch={batch} "
        f"old={_format_number(old_ms)}ms new={_format_number(new_ms)}ms "
        f"speedup={speedup:.2f}x "
        f"peak={_format_number(peak_mib)}MiB "
        f"status={status}"
    )
