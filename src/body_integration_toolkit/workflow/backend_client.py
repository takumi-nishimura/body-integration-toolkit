"""Transport-independent client boundary for a body backend in another process."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from ..transport import is_field_dict
from ..contracts import (
    ArmCommandResult,
    BatchSendResult,
    BackendCapabilities,
    BodyState,
    Pose,
    SendResult,
)
from ..backends.batch import validated_arm_commands
from ..bodies.hand import HandCommand, HandSendResult, HandState


class RemoteBackendError(RuntimeError):
    """The remote backend rejected or failed an operation."""

    def __init__(self, remote_type: str, message: str):
        super().__init__(f"{remote_type}: {message}" if remote_type else message)
        self.remote_type = remote_type
        self.remote_message = message


def pose_from_record(value: dict[str, Any] | None) -> Pose | None:
    return None if value is None else Pose(**value)


def state_from_record(value: dict[str, Any]) -> BodyState:
    fields = dict(value)
    fields["pose"] = Pose(**fields["pose"])
    if fields.get("joint_positions") is not None:
        fields["joint_positions"] = tuple(fields["joint_positions"])
    return BodyState(**fields)


def send_result_from_record(value: dict[str, Any]) -> SendResult:
    fields = dict(value)
    fields["accepted_target"] = pose_from_record(fields.get("accepted_target"))
    fields["sent_values"] = tuple(fields.get("sent_values", ()))
    return SendResult(**fields)


def arm_command_result_from_record(value: dict[str, Any]) -> ArmCommandResult:
    fields = dict(value)
    send = fields.get("send_result")
    fields["send_result"] = None if send is None else send_result_from_record(send)
    return ArmCommandResult(**fields)


def batch_send_result_from_record(value: dict[str, Any]) -> BatchSendResult:
    fields = dict(value)
    fields["results"] = tuple(
        arm_command_result_from_record(result) for result in fields.get("results", [])
    )
    return BatchSendResult(**fields)


def hand_command_from_record(value: dict[str, Any]) -> HandCommand:
    fields = dict(value)
    fields["joint_names"] = tuple(fields.get("joint_names", ()))
    fields["values"] = tuple(fields.get("values", ()))
    return HandCommand(**fields)


def hand_state_from_record(value: dict[str, Any]) -> HandState:
    fields = dict(value)
    fields["driver_positions_rad"] = tuple(fields.get("driver_positions_rad", ()))
    return HandState(**fields)


def hand_send_result_from_record(value: dict[str, Any]) -> HandSendResult:
    fields = dict(value)
    accepted = fields.get("accepted_command")
    fields["accepted_command"] = (
        None if accepted is None else hand_command_from_record(accepted)
    )
    fields["sent_values"] = tuple(fields.get("sent_values", ()))
    fields["actuator_values"] = tuple(fields.get("actuator_values", ()))
    return HandSendResult(**fields)


def _transport_error(message: str) -> RemoteBackendError:
    return RemoteBackendError("transport", message)


def validate_body_response(
    request: dict[str, Any], response: dict[str, Any]
) -> dict[str, Any]:
    """Validate the correlation echoed by a body server before using a result.

    The request must be the exact payload submitted to the transport. Adapters that
    add envelope or trial-correlation fields therefore complete the request before
    sending it instead of validating a smaller client-side view. Extra public
    observability fields in the response are not part of the RPC match.
    """
    if not isinstance(response, dict):
        raise _transport_error("body response is not an object")
    operation = request.get("operation")
    if response.get("operation") != operation:
        raise _transport_error(
            f"body response operation mismatch: expected {operation!r}, "
            f"received {response.get('operation')!r}"
        )
    if "request_id" in request and response.get("request_id") != request["request_id"]:
        raise _transport_error(
            f"body response request_id mismatch: expected {request['request_id']!r}, "
            f"received {response.get('request_id')!r}"
        )
    for key in ("dataflow_id", "control_sequence", "episode_id", "tick"):
        if key in request and response.get(key) != request[key]:
            raise _transport_error(
                f"body response {key} mismatch: expected {request[key]!r}, "
                f"received {response.get(key)!r}"
            )
    if operation in {"send", "send_hand"} and response.get("target_id") != request.get(
        "target_id"
    ):
        raise _transport_error(
            f"body response target mismatch: expected {request.get('target_id')!r}, "
            f"received {response.get('target_id')!r}"
        )
    if operation == "send" and response.get("command_id") != request.get("command_id"):
        raise _transport_error(
            f"body response command mismatch: expected {request.get('command_id')!r}, "
            f"received {response.get('command_id')!r}"
        )
    if operation == "send_batch":
        expected = {
            command.get("target_id"): command.get("command_id")
            for command in request.get("commands", [])
        }
        if response.get("command_ids") != expected:
            raise _transport_error(
                "body response batch command mismatch: "
                f"expected {expected!r}, received {response.get('command_ids')!r}"
            )
    return response


def _error_fields(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _valid_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_capture_references(
    refs: object,
    *,
    episode_id: str,
    tick: int,
    time_ns: int,
    decision_ns: int,
    clock_id: str,
) -> dict[str, dict[str, Any]]:
    """Validate camera references returned by the correlated capture RPC."""
    if not isinstance(refs, dict):
        raise _transport_error("capture response camera_frames must be an object")
    validated: dict[str, dict[str, Any]] = {}
    for camera, value in refs.items():
        if not isinstance(camera, str) or not camera or not is_field_dict(value):
            raise _transport_error("capture response contains an invalid camera entry")
        ref = value
        capture_id = f"{episode_id}/{tick}"
        expectations = {
            "camera_id": camera,
            "capture_id": capture_id,
            "frame_id": f"{capture_id}/{camera}",
            "clock_id": clock_id,
            "source_time_ns": time_ns,
            "available_time_ns": decision_ns,
            "encoding": "rgb8",
        }
        for key, expected in expectations.items():
            if ref.get(key) != expected:
                raise _transport_error(
                    f"capture reference {key} mismatch for {camera}: "
                    f"expected {expected!r}, received {ref.get(key)!r}"
                )
        path = ref.get("path")
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or ".." in path.split("/")
        ):
            raise _transport_error(f"capture reference path is invalid for {camera}")
        if type(ref.get("width")) is not int or ref["width"] < 1:
            raise _transport_error(f"capture reference width is invalid for {camera}")
        if type(ref.get("height")) is not int or ref["height"] < 1:
            raise _transport_error(f"capture reference height is invalid for {camera}")
        if not _valid_digest(ref.get("rgb_sha256")):
            raise _transport_error(f"capture reference digest is invalid for {camera}")
        validated[camera] = ref
    return validated


def _identity_request(request: dict[str, Any]) -> dict[str, Any]:
    return request


class RemoteBodyBackend:
    """Implement the existing BodyBackend protocol through request/reply messages.

    The caller supplies an RPC function which sends one request payload and returns
    the matching decoded response payload. An optional request enricher completes
    the client-generated operation with transport envelope and correlation fields;
    the enriched object is both the payload passed to that RPC function and the
    correlation reference used to validate its response. This class deliberately
    keeps no second control implementation: ControlEpisode still performs
    supervision and fusion, while the remote process owns the real backend object.

    Every request receives a unique sequential request_id here. A missing, foreign
    or mismatched reply is a transport error; in particular a send result is never
    accepted unless target_id and command_id echo the submitted command exactly.
    """

    def __init__(
        self,
        rpc: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        request_enricher: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self._rpc = rpc
        self._request_enricher = (
            _identity_request if request_enricher is None else request_enricher
        )
        self._lifecycle_state = "DISCONNECTED"
        self._capabilities: BackendCapabilities | None = None
        self._description: dict[str, Any] = {}
        self._command_ids: dict[str, int] = {}
        self._hand_observation = True
        self._hand_control = True
        self._next_request_id = 0
        self._operations: list[dict[str, Any]] = []

    def __getattribute__(self, name: str):
        if name in {"observe_hands", "send_hand"}:
            description = object.__getattribute__(self, "_description")
            supported = (
                description.get("hand_observation", True)
                if name == "observe_hands"
                else description.get("hand_control", True)
            )
            if not supported:
                raise AttributeError(name)
        return object.__getattribute__(self, name)

    @property
    def lifecycle_state(self) -> str:
        return self._lifecycle_state

    def note_decision(self, target_id: str, decision) -> None:
        if decision.command_id is not None:
            self._command_ids[target_id] = decision.command_id

    def operation_report(self) -> list[dict[str, Any]]:
        """Return an ordered copy of the client-observed RPC acknowledgement log."""
        return copy.deepcopy(self._operations)

    def shutdown_evidence(self) -> dict[str, Any]:
        """Return compact lifecycle evidence needed before sealing a session."""
        lifecycle = {
            "connect",
            "prepare",
            "enable",
            "hold",
            "fault",
            "stop",
            "disconnect",
        }
        counts: dict[str, int] = {}
        for entry in self._operations:
            operation = entry["operation"]
            counts[operation] = counts.get(operation, 0) + 1
        return {
            "final_lifecycle_state": self.lifecycle_state,
            "operations": copy.deepcopy(
                [entry for entry in self._operations if entry["operation"] in lifecycle]
            ),
            "operation_counts": counts,
        }

    def _append_operation(self, entry: dict[str, Any]) -> None:
        self._operations.append(entry)

    def _call(self, operation: str, **fields) -> dict[str, Any]:
        self._next_request_id += 1
        request_id = self._next_request_id
        request = {"operation": operation, "request_id": request_id, **fields}
        entry: dict[str, Any] = {
            "operation": operation,
            "request_id": request_id,
            "acknowledged": False,
            "ok": False,
            "error": None,
            "lifecycle_state": None,
        }
        try:
            request = self._request_enricher(request)
            response = validate_body_response(request, self._rpc(request))
        except BaseException as exc:
            entry["error"] = _error_fields(exc)
            self._append_operation(entry)
            raise

        entry["acknowledged"] = True
        if state := response.get("lifecycle_state"):
            self._lifecycle_state = state
            entry["lifecycle_state"] = state
        if not response.get("ok", False):
            error = response.get("error") or {}
            entry["error"] = {
                "type": str(error.get("type", "remote_error")),
                "message": str(error.get("message", "")),
            }
            self._append_operation(entry)
            raise RemoteBackendError(
                error.get("type", "remote_error"), error.get("message", "")
            )
        entry["ok"] = True
        self._append_operation(entry)
        return response

    def describe(self) -> dict[str, Any]:
        response = self._call("describe")
        self._description = response.get("description") or {}
        capabilities = self._description.get("capabilities")
        if capabilities:
            self._capabilities = BackendCapabilities(
                tuple(capabilities["command_spaces"]),
                tuple(capabilities["state_quantities"]),
                capabilities["state_timing"],
                capabilities["stop_behavior"],
                capabilities["per_target_hold"],
                capabilities["recovery"],
            )
        return self._description

    def capabilities(self) -> BackendCapabilities:
        if self._capabilities is None:
            self.describe()
        assert self._capabilities is not None
        return self._capabilities

    def connect(self) -> None:
        self._call("connect")

    def prepare(self, target_ids=None) -> None:
        self._call(
            "prepare", target_ids=None if target_ids is None else list(target_ids)
        )

    def enable(self, target_ids=None) -> None:
        self._call(
            "enable", target_ids=None if target_ids is None else list(target_ids)
        )

    def hold(self, target_ids=None, *, reason: str) -> None:
        self._call(
            "hold",
            target_ids=None if target_ids is None else list(target_ids),
            reason=reason,
        )

    def stop(self) -> None:
        self._call("stop")

    def fault(self, reason: str) -> None:
        self._call("fault", reason=reason)

    def disconnect(self) -> None:
        self._call("disconnect")

    def observe(self) -> dict[str, BodyState]:
        response = self._call("observe")
        return {
            arm: state_from_record(state)
            for arm, state in (response.get("states") or {}).items()
        }

    def send(self, target_id: str, target: Pose) -> SendResult:
        command_id = self._command_ids.get(target_id)
        if type(command_id) is not int or command_id < 1:
            raise RemoteBackendError(
                "transport", f"missing command correlation for {target_id}"
            )
        response = self._call(
            "send",
            target_id=target_id,
            target=asdict(target),
            command_id=command_id,
        )
        return send_result_from_record(response["send_result"])

    def send_batch(self, commands) -> BatchSendResult:
        items = validated_arm_commands(commands)
        correlated = []
        for command in items:
            command_id = command.command_id
            if command_id is None:
                command_id = self._command_ids.get(command.target_id)
            if type(command_id) is not int or command_id < 1:
                raise RemoteBackendError(
                    "transport", f"missing command correlation for {command.target_id}"
                )
            if self._command_ids.get(command.target_id) != command_id:
                raise RemoteBackendError(
                    "transport", f"command correlation mismatch for {command.target_id}"
                )
            correlated.append(
                {
                    "target_id": command.target_id,
                    "target": asdict(command.target),
                    "command_id": command_id,
                }
            )
        response = self._call("send_batch", commands=correlated)
        return batch_send_result_from_record(response["batch_result"])

    def observe_hands(self) -> dict[str, HandState]:
        response = self._call("observe_hands")
        return {
            arm: hand_state_from_record(state)
            for arm, state in (response.get("hand_states") or {}).items()
        }

    def send_hand(self, target_id: str, command: HandCommand) -> HandSendResult:
        response = self._call(
            "send_hand",
            target_id=target_id,
            command=asdict(command),
        )
        return hand_send_result_from_record(response["hand_result"])

    def advance(self, dt_ns: int) -> None:
        self._call("advance", dt_ns=dt_ns)

    def capture(
        self,
        *,
        episode_id: str,
        tick: int,
        time_ns: int,
        decision_ns: int,
        clock_id: str,
    ) -> dict[str, Any]:
        response = self._call(
            "capture",
            episode_id=episode_id,
            tick=tick,
            time_ns=time_ns,
            decision_ns=decision_ns,
            clock_id=clock_id,
        )
        refs = validate_capture_references(
            response.get("camera_frames") or {},
            episode_id=episode_id,
            tick=tick,
            time_ns=time_ns,
            decision_ns=decision_ns,
            clock_id=clock_id,
        )
        return {**response, "camera_frames": refs}

    def close(self) -> None:
        attempted = any(
            entry["operation"] == "disconnect" for entry in self._operations
        )
        if not attempted and self._lifecycle_state != "DISCONNECTED":
            self.disconnect()
