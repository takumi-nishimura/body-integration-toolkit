"""Shared server-side adapter around one real BodyBackend instance."""

from __future__ import annotations

import copy
import json
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from math import isfinite
from numbers import Real
from typing import Any

import numpy as np

from ..bodies.hand import HandCommand
from ..capture import capture_head_views
from ..contracts import ArmCommand, BodyBackend, Pose
from ..transport import rgb_sha256
from .messages import WorkflowMessageError, tick_key

BODY_REQUEST_MESSAGE = "body_request"
BODY_RESULT_MESSAGE = "body_result"
BODY_STATE_MESSAGE = "body_state"
CAMERA_FRAME_MESSAGE = "camera_frame"
_TICK_OPERATIONS = frozenset({"send", "send_batch", "send_hand", "advance", "capture"})


def require_body_request_id(request: dict[str, Any]) -> None:
    request_id = request.get("request_id")
    if type(request_id) is not int or request_id < 1:
        raise WorkflowMessageError("body request_id must be a positive integer")


def _request_pose(value: Any) -> Pose:
    if not isinstance(value, dict):
        raise WorkflowMessageError("target must be a pose object")
    for name in ("position", "quaternion_xyzw"):
        components = value.get(name)
        if not isinstance(components, list | tuple) or any(
            isinstance(component, bool) or not isinstance(component, Real)
            for component in components
        ):
            raise WorkflowMessageError(f"target {name} must be a numeric array")
    # Pose checks length, finiteness and quaternion norm.
    return Pose(**value)


def _request_hand_command(command: Any) -> HandCommand:
    if not isinstance(command, dict):
        raise WorkflowMessageError("send_hand needs a command object")
    if set(command) != {"space", "joint_names", "values"}:
        raise WorkflowMessageError(
            "hand command requires space, joint_names and values"
        )

    space = command["space"]
    if not isinstance(space, str) or space not in (
        "opening_fraction",
        "joint_position_rad",
    ):
        raise WorkflowMessageError("unsupported hand command space")
    names = command["joint_names"]
    if not isinstance(names, list | tuple) or any(
        not isinstance(name, str) or not name.strip() for name in names
    ):
        raise WorkflowMessageError("hand command joint_names must be an array of names")
    values = command["values"]
    if not isinstance(values, list | tuple) or any(
        isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
        for value in values
    ):
        raise WorkflowMessageError(
            "hand command values must be an array of finite numbers"
        )

    if space == "opening_fraction":
        if names or len(values) != 1 or not 0 <= values[0] <= 1:
            raise WorkflowMessageError(
                "opening_fraction requires one fraction and no joint names"
            )
    elif not names or len(names) != len(values) or len(set(names)) != len(names):
        raise WorkflowMessageError(
            "joint_position_rad requires one value per distinct joint name"
        )
    return HandCommand(space, tuple(names), tuple(values))


@dataclass
class BodyExchange:
    response: dict[str, Any]
    states: dict[str, Any] | None = None
    hand_states: dict[str, Any] | None = None
    camera_images: dict[str, np.ndarray] = field(default_factory=dict)
    camera_refs: dict[str, dict] = field(default_factory=dict)


class WorkflowBodyServer:
    """Execute serialized operations on the existing backend implementation.

    Request IDs form one contiguous sequence for the single fusion caller. An exact
    replay within the cache returns the original exchange. Older request IDs and
    non-increasing logical operation IDs are rejected before execution. Logical
    progress is retained per episode, operation and target so cache eviction
    cannot authorize another physical command after a lost acknowledgement.
    A configured episode and target scope bounds the number of progress entries.
    """

    def __init__(
        self,
        body: BodyBackend,
        *,
        max_cached_results: int = 32,
        episode_ids: Iterable[str] | None = None,
        target_ids: Iterable[str] | None = None,
    ):
        if max_cached_results < 1:
            raise ValueError("The body RPC cache must hold at least one result")
        self.body = body
        self._max_cached_results = max_cached_results
        self._cache: dict[int, tuple[str, BodyExchange]] = {}
        self._cache_order: deque[int] = deque()
        self._highest_request_id = 0
        self._episode_ids = None if episode_ids is None else frozenset(episode_ids)
        self._target_ids = None if target_ids is None else frozenset(target_ids)
        self._logical_operations: dict[tuple[str, ...], int] = {}
        self._disconnect_attempted = False
        self._close_attempted = False

    @staticmethod
    def _fingerprint(request: dict[str, Any]) -> str:
        return json.dumps(request, sort_keys=True, separators=(",", ":"))

    def _base_response(self, request: dict[str, Any]) -> dict[str, Any]:
        response: dict[str, Any] = {
            "operation": request.get("operation"),
            "ok": False,
            "error": None,
            "lifecycle_state": self.body.lifecycle_state,
        }
        for key in (
            "request_id",
            "target_id",
            "command_id",
            "dataflow_id",
            "control_sequence",
            "episode_id",
            "tick",
        ):
            if key in request:
                response[key] = request[key]
        if request.get("operation") == "send_batch":
            commands = request.get("commands")
            response["command_ids"] = {}
            if isinstance(commands, list | tuple):
                response["command_ids"] = {
                    command["target_id"]: command.get("command_id")
                    for command in commands
                    if isinstance(command, dict)
                    and isinstance(command.get("target_id"), str)
                }
        return response

    @staticmethod
    def _error_exchange(
        request: dict[str, Any], response: dict[str, Any], message: str
    ) -> BodyExchange:
        response["error"] = {"type": "WorkflowMessageError", "message": message}
        return BodyExchange(response)

    def _validate_request(
        self, request: dict[str, Any], *, require_tick_correlation: bool
    ) -> None:
        operation = request.get("operation")
        if not isinstance(operation, str) or not operation:
            raise WorkflowMessageError("body request needs a nonempty operation")
        if require_tick_correlation and operation in _TICK_OPERATIONS:
            tick_key(request)
        if "control_sequence" in request and (
            type(request["control_sequence"]) is not int
            or request["control_sequence"] < 0
        ):
            raise WorkflowMessageError("body control_sequence must be nonnegative")
        if "tick" in request and (
            type(request["tick"]) is not int or request["tick"] < 0
        ):
            raise WorkflowMessageError("body tick must be nonnegative")
        if "episode_id" in request and not isinstance(request["episode_id"], str):
            raise WorkflowMessageError("body episode_id must be a string")
        if operation in {"send", "send_hand"} and (
            not isinstance(request.get("target_id"), str) or not request["target_id"]
        ):
            raise WorkflowMessageError(f"{operation} needs a nonempty target_id")
        if operation == "send" and (
            type(request.get("command_id")) is not int or request["command_id"] < 1
        ):
            raise WorkflowMessageError("send needs a positive command_id")
        if operation in {"send", "send_hand"}:
            self._validate_target(request["target_id"])
        if operation == "send_batch":
            commands = request.get("commands")
            if not isinstance(commands, list | tuple) or not commands:
                raise WorkflowMessageError("send_batch needs a nonempty commands list")
            target_ids = []
            for command in commands:
                if not isinstance(command, dict):
                    raise WorkflowMessageError("send_batch commands must be objects")
                target_id = command.get("target_id")
                if not isinstance(target_id, str) or not target_id:
                    raise WorkflowMessageError("send_batch command needs a target_id")
                self._validate_target(target_id)
                if (
                    type(command.get("command_id")) is not int
                    or command["command_id"] < 1
                ):
                    raise WorkflowMessageError(
                        "send_batch command needs a positive command_id"
                    )
                target_ids.append(target_id)
            if len(set(target_ids)) != len(target_ids):
                raise WorkflowMessageError("send_batch cannot repeat a target_id")
        if (
            operation in _TICK_OPERATIONS
            and self._episode_ids is not None
            and request.get("episode_id") not in self._episode_ids
        ):
            raise WorkflowMessageError(
                "body request refers to an unconfigured episode_id"
            )

    def _validate_target(self, target_id: str) -> None:
        if self._target_ids is not None and target_id not in self._target_ids:
            raise WorkflowMessageError(f"unknown body target_id {target_id!r}")

    def _operation_arguments(self, request: dict[str, Any]) -> tuple[Any, ...]:
        operation = request["operation"]
        if operation == "send":
            return request["target_id"], _request_pose(request.get("target"))
        if operation == "send_batch":
            return (
                tuple(
                    ArmCommand(
                        command["target_id"],
                        _request_pose(command.get("target")),
                        command["command_id"],
                    )
                    for command in request["commands"]
                ),
            )
        if operation == "send_hand":
            hand_command = _request_hand_command(request.get("command"))
            sender = getattr(self.body, "send_hand", None)
            if not callable(sender):
                raise WorkflowMessageError("backend does not expose send_hand")
            return sender, request["target_id"], hand_command
        if operation == "advance":
            dt_ns = request.get("dt_ns")
            if type(dt_ns) is not int or dt_ns < 0:
                raise WorkflowMessageError("advance needs nonnegative integer dt_ns")
            return (dt_ns,)
        if operation == "capture":
            episode, tick = tick_key(request)
            frame = {}
            for field in ("time_ns", "decision_ns"):
                value = request.get(field)
                if type(value) is not int:
                    raise WorkflowMessageError(f"capture needs integer {field}")
                frame[field] = value
            clock_id = request.get("clock_id")
            if not isinstance(clock_id, str) or not clock_id:
                raise WorkflowMessageError("capture needs a nonempty clock_id")
            return episode, tick, frame, clock_id
        return ()

    def _semantic_progress(self, request: dict[str, Any]) -> dict[tuple[str, ...], int]:
        operation = request["operation"]
        if operation in {"stop", "disconnect"}:
            return {("lifecycle", operation): 0}
        episode = request.get("episode_id")
        tick = request.get("tick")
        if not isinstance(episode, str) or type(tick) is not int:
            return {}
        if operation == "send":
            return {("send", episode, request["target_id"]): request["command_id"]}
        if operation == "send_batch":
            return {
                ("send", episode, command["target_id"]): command["command_id"]
                for command in request["commands"]
            }
        if operation == "send_hand":
            return {("send_hand", episode, request["target_id"]): tick}
        if operation in {"advance", "capture"}:
            return {(operation, episode): tick}
        return {}

    def _duplicate_or_error(self, request: dict[str, Any]) -> BodyExchange | None:
        request_id = request.get("request_id")
        if request_id is None:
            return None
        fingerprint = self._fingerprint(request)
        cached = self._cache.get(request_id)
        if cached is not None:
            cached_fingerprint, exchange = cached
            if cached_fingerprint == fingerprint:
                return copy.deepcopy(exchange)
            response = self._base_response(request)
            return self._error_exchange(
                request,
                response,
                f"body request_id {request_id} was reused for a different operation",
            )
        if request_id <= self._highest_request_id:
            response = self._base_response(request)
            return self._error_exchange(
                request,
                response,
                f"stale duplicate body request_id {request_id}; cached result is unavailable",
            )
        if request_id != self._highest_request_id + 1:
            response = self._base_response(request)
            return self._error_exchange(
                request,
                response,
                f"body request gap: expected {self._highest_request_id + 1}, received {request_id}",
            )
        return None

    def _cache_exchange(self, request: dict[str, Any], exchange: BodyExchange) -> None:
        request_id = request.get("request_id")
        if request_id is None:
            return
        self._highest_request_id = max(self._highest_request_id, request_id)
        if request_id in self._cache:
            return
        self._cache[request_id] = (self._fingerprint(request), copy.deepcopy(exchange))
        self._cache_order.append(request_id)
        while len(self._cache_order) > self._max_cached_results:
            expired = self._cache_order.popleft()
            self._cache.pop(expired, None)

    def _execute(
        self, request: dict[str, Any], arguments: tuple[Any, ...]
    ) -> BodyExchange:
        operation = request.get("operation")
        response = self._base_response(request)
        states = None
        hand_states = None
        images: dict[str, np.ndarray] = {}
        refs: dict[str, dict] = {}
        try:
            if operation == "describe":
                response["description"] = self.describe()
            elif operation == "connect":
                self.body.connect()
            elif operation == "prepare":
                self.body.prepare(request.get("target_ids"))
            elif operation == "enable":
                self.body.enable(request.get("target_ids"))
            elif operation == "hold":
                self.body.hold(request.get("target_ids"), reason=request["reason"])
            elif operation == "stop":
                self.body.stop()
            elif operation == "fault":
                self.body.fault(request["reason"])
            elif operation == "disconnect":
                self._disconnect_attempted = True
                self.body.disconnect()
            elif operation == "observe":
                states = {
                    arm: asdict(state) for arm, state in self.body.observe().items()
                }
                response["states"] = states
            elif operation == "send":
                result = self.body.send(*arguments)
                send_result = asdict(result)
                if not send_result["evidence"]:
                    del send_result["evidence"]
                response["send_result"] = send_result
            elif operation == "send_batch":
                batch_result = asdict(self.body.send_batch(*arguments))
                if batch_result["preflight_failure"] is None:
                    del batch_result["preflight_failure"]
                response["batch_result"] = batch_result
            elif operation == "observe_hands":
                observer = getattr(self.body, "observe_hands", None)
                if not callable(observer):
                    raise AttributeError("backend does not expose observe_hands")
                hand_states = {arm: asdict(state) for arm, state in observer().items()}
                response["hand_states"] = hand_states
            elif operation == "send_hand":
                sender, target_id, command = arguments
                result = sender(target_id, command)
                response["hand_result"] = asdict(result)
            elif operation == "advance":
                self.body.advance(*arguments)
            elif operation == "capture":
                episode, tick, frame, clock_id = arguments
                images, refs = capture_head_views(
                    self.body,
                    episode_id=episode,
                    tick=tick,
                    frame=frame,
                    clock_id=clock_id,
                )
                refs = {
                    camera: {
                        **ref,
                        "width": int(images[camera].shape[1]),
                        "height": int(images[camera].shape[0]),
                        "rgb_sha256": rgb_sha256(images[camera]),
                    }
                    for camera, ref in refs.items()
                }
                response["camera_frames"] = refs
            else:
                raise ValueError(f"Unsupported body operation {operation!r}")
            response["ok"] = True
        except Exception as exc:  # noqa: BLE001 - transport must report backend failure.
            response["error"] = {
                "type": type(exc).__name__,
                "message": "\n".join((str(exc), *getattr(exc, "__notes__", ()))),
            }
        response["lifecycle_state"] = self.body.lifecycle_state
        return BodyExchange(response, states, hand_states, images, refs)

    def handle(
        self, request: dict[str, Any], *, require_tick_correlation: bool = False
    ) -> BodyExchange:
        """Execute one request. Local callers may omit wire IDs and correlation."""
        if request.get("request_id") is not None:
            try:
                require_body_request_id(request)
            except WorkflowMessageError as exc:
                return self._error_exchange(
                    request, self._base_response(request), str(exc)
                )
        duplicate = self._duplicate_or_error(request)
        if duplicate is not None:
            return duplicate

        try:
            self._validate_request(
                request, require_tick_correlation=require_tick_correlation
            )
            arguments = self._operation_arguments(request)
        except (TypeError, ValueError, OverflowError) as exc:
            exchange = self._error_exchange(
                request, self._base_response(request), str(exc)
            )
            self._cache_exchange(request, exchange)
            return exchange

        progress = self._semantic_progress(request)
        duplicate_operation = any(
            value <= self._logical_operations.get(key, -1)
            for key, value in progress.items()
        )
        if require_tick_correlation and request["operation"] in _TICK_OPERATIONS:
            tick_scope = ("tick", request["episode_id"])
            tick = request["tick"]
            # Distinct operations can share one tick.
            if tick < self._logical_operations.get(tick_scope, -1):
                duplicate_operation = True
            progress[tick_scope] = tick
        if duplicate_operation:
            exchange = self._error_exchange(
                request,
                self._base_response(request),
                "duplicate logical body operation "
                f"{request['operation']!r}; tick or operation ID has already progressed",
            )
            self._cache_exchange(request, exchange)
            return exchange
        # Reserve every command in the batch before executing any of them, including
        # when an SDK exception may leave an operation's physical outcome unknown.
        self._logical_operations.update(progress)

        exchange = self._execute(request, arguments)
        self._cache_exchange(request, exchange)
        return exchange

    def close(self) -> None:
        """Close local resources without repeating a logical disconnect RPC."""
        if (
            self._close_attempted
            or self._disconnect_attempted
            or self.body.lifecycle_state == "DISCONNECTED"
        ):
            return
        self._close_attempted = True
        self.body.close()

    def describe(self) -> dict[str, Any]:
        calibration = getattr(self.body, "head_camera_calibration", None)
        return {
            "capabilities": asdict(self.body.capabilities()),
            "hand_observation": callable(getattr(self.body, "observe_hands", None)),
            "hand_control": callable(getattr(self.body, "send_hand", None)),
            "camera_calibration": calibration() if callable(calibration) else {},
        }
