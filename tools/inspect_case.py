"""Check a visual against trusted local Python code. Only called by maintainers and tests."""

import contextlib
import io
import math


def _display(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_display(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return round(value, 4)
    if isinstance(value, (bool, int)):
        return int(value)
    if value is None:
        return None
    raise TypeError(f"Unexpected visual value {value!r}")


def measure(snippet, expression):
    """Evaluate an inspection expression after the same snippet shown to readers."""
    scope = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(snippet, "<example>", "exec"), scope)
        value = eval(compile(expression, "<inspection>", "eval"), scope)
    return _display(value)
