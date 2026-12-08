"""Control-sequence comparison helpers for direct, replayed and dora executions."""

from __future__ import annotations

from typing import Any

_TICK_FIELDS = (
    "type",
    "episode_id",
    "tick",
    "time_ns",
    "decision_ns",
    "events",
    "weights",
    "raw_inputs",
    "samples",
    "targets",
    "hands",
    "control_fault",
    "backend_lifecycle_state",
)


def control_sequence(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project records to the causally significant control sequence.

    Host wall-clock timestamps, transport provenance and host send intervals are
    intentionally excluded. Input values, retargeted samples, fusion decisions,
    command accounting, lifecycle transitions and measured body states remain.
    """
    return [
        {key: record.get(key) for key in _TICK_FIELDS}
        for record in records
        if record.get("type") == "tick"
    ]


def _same_value(expected: Any, actual: Any, *, atol: float = 1e-12) -> bool:
    """Compare JSON-like control values with a tolerance for transport float roundoff."""
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(expected, int | float) or not isinstance(actual, int | float):
            return False
        import math

        return math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=atol)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(
            _same_value(expected[key], actual[key], atol=atol) for key in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _same_value(left, right, atol=atol)
            for left, right in zip(expected, actual, strict=True)
        )
    return expected == actual


def first_control_difference(
    expected: list[dict[str, Any]], actual: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Describe the first control-sequence difference for tests and evidence."""
    left = control_sequence(expected)
    right = control_sequence(actual)
    if len(left) != len(right):
        return {"kind": "length", "expected": len(left), "actual": len(right)}
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        if _same_value(a, b):
            continue
        fields = [key for key in a if not _same_value(a.get(key), b.get(key))]
        return {"kind": "field", "index": index, "fields": fields}
    return None
