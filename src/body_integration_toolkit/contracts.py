"""Shared contracts. Positions are metres and rotations are xyzw in a right-handed frame."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from math import hypot, isfinite
from operator import index
from typing import Any, ClassVar, Protocol


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        p, q = self.position, self.quaternion_xyzw
        if len(p) != 3 or len(q) != 4 or not all(isfinite(x) for x in (*p, *q)):
            raise ValueError(
                "A pose needs three finite coordinates and a finite xyzw quaternion"
            )
        norm = hypot(*q)
        if norm < 1e-12 or not isfinite(norm):
            raise ValueError("Invalid quaternion norm")
        object.__setattr__(self, "position", tuple(float(x) for x in p))
        object.__setattr__(self, "quaternion_xyzw", tuple(x / norm for x in q))


@dataclass(frozen=True)
class Arm:
    """A validated arm instance with its base mount resolved in the torso frame."""

    id: str
    mount: Pose
    initial_joints: tuple[float, ...]
    gripper: str | None = None


@dataclass(frozen=True)
class CameraMount:
    """A camera-carrying component held at configured fixed joint positions."""

    id: str
    model_ref: str
    mount: Pose
    initial_joints: tuple[float, ...]


@dataclass(frozen=True)
class BodyState:
    """Measured state with the clock evidence needed for causal control decisions.

    Times are nanoseconds on clock_id. All three timing fields may be None for an
    asynchronous backend that cannot establish them; callers must not treat such a
    state as fresh at the current control tick. clock_epoch distinguishes reuse of
    one clock ID across restarts. origin is measured or simulated_measurement.
    """

    pose: Pose
    joint_positions: tuple[float, ...] = ()
    observed_time_ns: int | None = None
    available_time_ns: int | None = None
    clock_id: str | None = None
    clock_epoch: int | None = None
    validity: str = "valid"
    reason: str = ""
    origin: str = "measured"

    def __post_init__(self) -> None:
        for field in ("observed_time_ns", "available_time_ns", "clock_epoch"):
            value = getattr(self, field)
            if isinstance(value, bool):
                raise TypeError(f"{field} requires an integer clock value")
            if value is not None:
                object.__setattr__(self, field, index(value))
        if self.clock_id is not None and (
            not isinstance(self.clock_id, str) or not self.clock_id
        ):
            raise ValueError("A body-state clock ID must be nonempty")
        if not self.validity or not self.origin:
            raise ValueError("Body-state validity and origin must be nonempty")
        if (
            self.observed_time_ns is not None
            and self.available_time_ns is not None
            and self.available_time_ns < self.observed_time_ns
        ):
            raise ValueError("A body state cannot become available before observation")


@dataclass(frozen=True)
class SendResult:
    """Local API acknowledgement, command space and values sent to the backend.

    ``evidence`` carries JSON-serializable backend-specific decision evidence, such
    as collision contacts or feedback freshness. It is empty for backends and
    outcomes that have no additional evidence to report.
    """

    accepted_target: Pose | None
    command_space: str
    sent_values: tuple[float, ...]
    reason: str = ""
    evidence: dict[str, Any] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class ArmCommand:
    """One correlated Cartesian arm command inside an atomic dispatch batch."""

    target_id: str
    target: Pose
    command_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError("An arm command needs a nonempty target ID")
        if not isinstance(self.target, Pose):
            raise TypeError("An arm command target must be a Pose")
        if self.command_id is not None:
            if isinstance(self.command_id, bool) or not isinstance(
                self.command_id, int
            ):
                raise TypeError("An arm command ID must be an integer")
            if self.command_id < 1:
                raise ValueError("An arm command ID must be positive")


@dataclass(frozen=True)
class ArmCommandResult:
    """Truthful per-arm outcome from one dispatch batch.

    ``attempted`` means the backend reached that target's device/write path. A
    pre-write guard rejection and a command skipped after an earlier uncertain
    write both have ``attempted=False``.
    """

    target_id: str
    command_id: int | None
    outcome: str
    reason: str = ""
    send_result: SendResult | None = None
    exception: Mapping[str, str | int | None] | None = None
    attempted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError("An arm command result needs a nonempty target ID")
        if self.command_id is not None and (
            isinstance(self.command_id, bool)
            or not isinstance(self.command_id, int)
            or self.command_id < 1
        ):
            raise ValueError("An arm command result ID must be a positive integer")
        if self.outcome not in {"accepted", "rejected", "unknown", "not_sent"}:
            raise ValueError(f"Unsupported arm command outcome: {self.outcome}")
        if self.send_result is not None and not isinstance(
            self.send_result, SendResult
        ):
            raise TypeError("send_result must be a SendResult")
        accepted = (
            self.send_result is not None
            and self.send_result.accepted_target is not None
        )
        if self.outcome == "accepted" and (not self.attempted or not accepted):
            raise ValueError(
                "An accepted arm command requires an attempted accepted send"
            )
        if self.outcome != "accepted" and accepted:
            raise ValueError(
                "A non-accepted arm command cannot carry an accepted target"
            )
        if self.outcome == "not_sent" and self.attempted:
            raise ValueError("A not-sent arm command cannot have attempted a write")
        if self.exception is not None and (
            not isinstance(self.exception, dict)
            or not all(
                isinstance(self.exception.get(key), str) for key in ("type", "message")
            )
        ):
            raise ValueError("An arm command exception needs string type and message")


@dataclass(frozen=True)
class BatchSendResult:
    """Complete dispatch receipts with separate preflight and stop failures.

    A caller must consume the receipts before propagating a recorded interrupt.
    """

    results: tuple[ArmCommandResult, ...]
    write_authorized: bool
    reason: str = ""
    evidence: dict[str, Any] = dataclass_field(default_factory=dict)
    stop_failure: dict[str, str | int | None] | None = None
    preflight_failure: dict[str, str | int | None] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "results", tuple(self.results))
        if not self.results:
            raise ValueError("A batch send result needs at least one target result")
        ids = [result.target_id for result in self.results]
        if len(set(ids)) != len(ids):
            raise ValueError("A batch send result cannot repeat a target ID")
        if not isinstance(self.write_authorized, bool):
            raise TypeError("write_authorized must be a boolean")
        object.__setattr__(self, "evidence", dict(self.evidence))

        for field_name in ("stop_failure", "preflight_failure"):
            failure = getattr(self, field_name)
            if failure is None:
                continue
            if not isinstance(failure, dict) or not all(
                isinstance(failure.get(key), str) for key in ("type", "message")
            ):
                raise ValueError(f"Batch {field_name} needs string type and message")
            object.__setattr__(self, field_name, dict(failure))
        if self.preflight_failure is not None and (
            self.write_authorized
            or any(result.outcome != "not_sent" for result in self.results)
        ):
            raise ValueError("A batch preflight failure requires unsent commands")

    def by_target(self) -> dict[str, ArmCommandResult]:
        return {result.target_id: result for result in self.results}


@dataclass(frozen=True)
class BackendCapabilities:
    """Backend-declared control and observation capabilities."""

    command_spaces: tuple[str, ...]
    state_quantities: tuple[str, ...]
    state_timing: str
    stop_behavior: str
    per_target_hold: bool
    recovery: str


class BackendLifecycle:
    """One-way backend lifecycle plus independently held control targets."""

    ACTIVE: ClassVar[set[str]] = {"READY", "ARMED", "RUNNING", "HOLD", "FAULT"}

    def __init__(self, target_ids: tuple[str, ...]):
        if (
            not target_ids
            or len(set(target_ids)) != len(target_ids)
            or not all(target_ids)
        ):
            raise ValueError("Expected distinct, nonempty backend target IDs")
        self.target_ids = target_ids
        self.state = "DISCONNECTED"
        self.target_holds: dict[str, str] = {}
        self.fault_reason = ""
        self._closed = False

    def _selected(
        self, target_ids: tuple[str, ...] | list[str] | None
    ) -> tuple[str, ...]:
        if target_ids is None:
            return self.target_ids
        selected = tuple(target_ids)
        if not selected or any(target not in self.target_ids for target in selected):
            raise ValueError("Unknown or empty backend target selection")
        return selected

    def connect(self) -> None:
        if self._closed:
            raise RuntimeError("A disconnected backend cannot be reopened")
        if self.state == "DISCONNECTED":
            self.state = "READY"

    def prepare(self, target_ids: tuple[str, ...] | list[str] | None = None) -> None:
        selected = self._selected(target_ids)
        if target_ids is not None:
            if self.state not in {"ARMED", "RUNNING", "HOLD"}:
                raise RuntimeError(f"Cannot re-prepare a target from {self.state}")
            for target in selected:
                self.target_holds.pop(target, None)
            return
        if self.state in {"READY", "HOLD", "FAULT"}:
            self.state = "ARMED"
            self.target_holds.clear()
            self.fault_reason = ""
        elif self.state not in {"ARMED", "RUNNING"}:
            raise RuntimeError(f"Cannot prepare a backend from {self.state}")

    def enable(self, target_ids: tuple[str, ...] | list[str] | None = None) -> None:
        selected = self._selected(target_ids)
        if target_ids is not None:
            if self.state != "RUNNING":
                raise RuntimeError(
                    f"Cannot enable a target while backend is {self.state}"
                )
            for target in selected:
                self.target_holds.pop(target, None)
            return
        if self.state in {"ARMED", "HOLD"}:
            self.state = "RUNNING"
        elif self.state != "RUNNING":
            raise RuntimeError(f"Cannot enable control from {self.state}")

    def hold(
        self, target_ids: tuple[str, ...] | list[str] | None = None, *, reason: str
    ) -> tuple[str, ...]:
        selected = self._selected(target_ids)
        if self.state not in {"ARMED", "RUNNING", "HOLD"}:
            raise RuntimeError(f"Cannot hold control from {self.state}")
        for target in selected:
            self.target_holds[target] = reason or "hold"
        if target_ids is None:
            self.state = "HOLD"
        return selected

    def stop(self) -> None:
        if self.state in self.ACTIVE:
            self.state = "STOPPED"
            self.target_holds.clear()

    def fault(self, reason: str) -> None:
        if self.state in {"READY", "ARMED", "RUNNING", "HOLD"}:
            self.state = "FAULT"
            self.fault_reason = reason

    def disconnect(self) -> None:
        self.state = "DISCONNECTED"
        self.target_holds.clear()
        self._closed = True


class BodyBackend(Protocol):
    @property
    def lifecycle_state(self) -> str: ...
    def capabilities(self) -> BackendCapabilities: ...
    def connect(self) -> None: ...
    def prepare(
        self, target_ids: tuple[str, ...] | list[str] | None = None
    ) -> None: ...
    def enable(self, target_ids: tuple[str, ...] | list[str] | None = None) -> None: ...
    def hold(
        self, target_ids: tuple[str, ...] | list[str] | None = None, *, reason: str
    ) -> None: ...
    def stop(self) -> None: ...
    def fault(self, reason: str) -> None: ...
    def disconnect(self) -> None: ...
    def observe(self) -> dict[str, BodyState]: ...
    def send(self, target_id: str, target: Pose) -> SendResult: ...
    def send_batch(self, commands: Iterable[ArmCommand]) -> BatchSendResult: ...
    def advance(self, dt_ns: int) -> None: ...
    def close(self) -> None: ...
