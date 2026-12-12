"""Dora-independent correlation decisions for the replaceable fusion boundary."""

from __future__ import annotations

from typing import Any

from ..workflow.backend_client import RemoteBackendError
from ..workflow.body_server import BODY_REQUEST_MESSAGE, BODY_RESULT_MESSAGE
from ..workflow.messages import (
    WORKFLOW_SCHEMA_VERSION,
    ControlIdentity,
    require_control_sequence,
    require_envelope,
    same_scalar,
)


class FusionCorrelation:
    """Track the trial correlation attached to in-flight fusion operations."""

    def __init__(self, *, dataflow_id: str) -> None:
        self.dataflow_id = dataflow_id
        self._current: dict[str, Any] = {}

    @property
    def control_sequence(self) -> int | None:
        return self._current.get("control_sequence")

    def begin(self, aligned: dict[str, Any], frame: dict[str, Any]) -> ControlIdentity:
        """Build receipt and body correlation from one validated aligned frame."""
        control: ControlIdentity = {
            "control_sequence": require_control_sequence(aligned),
            "control_kind": frame["type"],
            "episode_id": frame.get("episode_id", ""),
        }
        if "tick" in frame:
            control["tick"] = frame["tick"]
        correlation = {
            "control_sequence": control["control_sequence"],
            "episode_id": control["episode_id"],
        }
        if "tick" in control:
            correlation["tick"] = control["tick"]
        self._current = correlation
        return control

    def end(self) -> None:
        """Clear correlation after its control receipt has been emitted."""
        self._current = {}

    def body_request(self, fields: dict[str, Any]) -> dict[str, Any]:
        """Complete one client RPC with the fusion wire envelope and correlation."""
        envelope = {
            "message_type": BODY_REQUEST_MESSAGE,
            "schema_version": WORKFLOW_SCHEMA_VERSION,
            "dataflow_id": self.dataflow_id,
            "producer": "controller",
            **self._current,
        }
        for key, value in envelope.items():
            if key in fields and not same_scalar(fields[key], value):
                raise RemoteBackendError(
                    "transport",
                    f"body request {key} conflict: {fields[key]!r} != {value!r}",
                )
        return {**fields, **envelope}


def require_body_result_envelope(
    response: dict[str, Any], dataflow_id: str
) -> dict[str, Any]:
    """Validate the wire envelope and producer of one correlated body result."""
    require_envelope(response, BODY_RESULT_MESSAGE, dataflow_id)
    if response.get("producer") != "backend":
        raise RemoteBackendError("transport", "body result producer mismatch")
    return response
