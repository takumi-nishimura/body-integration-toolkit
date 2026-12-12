"""Versioned message helpers for the standard replaceable dora dataflow."""

from __future__ import annotations

from typing import Any

WORKFLOW_SCHEMA_VERSION = 1


class WorkflowMessageError(ValueError):
    """A workflow envelope is malformed, duplicated or foreign to this run."""


class WorkflowShutdown(RuntimeError):
    """The dora dataflow stopped before the requested correlation completed."""


def same_scalar(actual: object, expected: object) -> bool:
    """Compare wire scalars without Python's bool/int/float coercion."""
    return type(actual) is type(expected) and actual == expected


def require_envelope(
    payload: dict[str, Any], message_type: str, dataflow_id: str
) -> dict[str, Any]:
    """Validate the common workflow envelope without interpreting its payload."""
    if not same_scalar(payload.get("schema_version"), WORKFLOW_SCHEMA_VERSION):
        raise WorkflowMessageError(
            f"unsupported schema in {message_type}: {payload.get('schema_version')!r}"
        )
    if payload.get("message_type") != message_type:
        raise WorkflowMessageError(
            f"expected {message_type}, received {payload.get('message_type')!r}"
        )
    if payload.get("dataflow_id") != dataflow_id:
        raise WorkflowMessageError(f"foreign dataflow in {message_type}")
    return payload


def tick_key(payload: dict[str, Any]) -> tuple[str, int]:
    """Return the episode/tick correlation used across the workflow."""
    episode = payload.get("episode_id")
    tick = payload.get("tick")
    if not isinstance(episode, str) or not episode or type(tick) is not int or tick < 0:
        raise WorkflowMessageError(
            "a workflow tick needs an episode and nonnegative tick"
        )
    return episode, tick


def require_control_sequence(payload: dict[str, Any]) -> int:
    value = payload.get("control_sequence")
    if type(value) is not int or value < 0:
        raise WorkflowMessageError(
            "a workflow message needs a nonnegative control_sequence"
        )
    return value
