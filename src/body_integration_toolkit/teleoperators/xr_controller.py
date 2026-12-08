"""HMD controller teleoperator contract and pure snapshot conversion logic."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic_ns
from typing import Any, Protocol

from ..contracts import Pose
from ..sources.pose_envelope import (
    RECEIVE_CLOCK_ID,
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    SampleDecorator,
    TickContext,
    hand_target,
)
from .base import TeleopSample


class XrRuntimeUnavailable(RuntimeError):
    """No OpenXR/Unity runtime adapter is connected for controller input."""


@dataclass(frozen=True)
class XrControllerConfig:
    """Map left/right XR controllers onto one participant's controlled arms."""

    participant_id: str
    hand_to_arm: Mapping[str, str] = field(
        default_factory=lambda: {"left": "left_arm", "right": "right_arm"}
    )
    runtime_name: str = "openxr"

    def __post_init__(self) -> None:
        if not isinstance(self.participant_id, str) or not self.participant_id:
            raise ValueError("An XR controller needs a nonempty participant_id")
        if not self.hand_to_arm:
            raise ValueError("An XR controller needs at least one hand mapping")
        if unknown := set(self.hand_to_arm) - {"left", "right"}:
            raise ValueError(f"Unknown XR controller hands: {sorted(unknown)}")
        arms = tuple(self.hand_to_arm.values())
        if len(set(arms)) != len(arms) or not all(arms):
            raise ValueError("XR controller arm targets must be distinct and nonempty")
        if not isinstance(self.runtime_name, str) or not self.runtime_name:
            raise ValueError("runtime_name must be nonempty")


class XrRuntime(Protocol):
    """Minimal runtime adapter boundary; OpenXR itself is not a dependency here."""

    def connect(self) -> Any: ...

    def read(self) -> Mapping[str, Any] | None: ...

    def disconnect(self) -> Any: ...


def _pose(value: Any) -> Pose | None:
    if value is None:
        return None
    if isinstance(value, Pose):
        return value
    if isinstance(value, Mapping):
        return Pose(**dict(value))
    raise TypeError("XR controller poses must be Pose objects, mappings or None")


def _unit_interval(value: Any, name: str) -> float:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be finite within [0, 1]")
    return float(value)


def xr_snapshot_to_sample(
    config: XrControllerConfig,
    snapshot: Mapping[str, Any],
    *,
    available_time_ns: int,
) -> TeleopSample:
    """Convert one runtime-neutral XR controller snapshot without timing rewrites.

    ``receive_time_ns`` is the true arrival time of the controller state at this
    adapter. ``available_time_ns`` is stamped after conversion. Trigger and grip
    are analogue closing amounts; the larger amount determines the absolute hand
    opening command while the values themselves remain in the provenance.
    """
    source_epoch = snapshot.get("source_epoch")
    sequence = snapshot.get("sequence")
    receive_time = snapshot.get("receive_time_ns")
    if (
        type(source_epoch) is not int
        or source_epoch < 0
        or type(sequence) is not int
        or sequence < 0
        or type(receive_time) is not int
        or receive_time < 0
    ):
        raise ValueError("An XR snapshot needs valid epoch, sequence and receive time")
    if type(available_time_ns) is not int or available_time_ns < receive_time:
        raise ValueError("XR available_time_ns must not precede receive_time_ns")
    raw_hands = snapshot.get("hands")
    if not isinstance(raw_hands, Mapping):
        raise ValueError("An XR snapshot needs a hands mapping")

    poses: dict[str, Pose | None] = {}
    hands: dict[str, Mapping[str, Any]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for hand, arm in config.hand_to_arm.items():
        raw = raw_hands.get(hand)
        if raw is None:
            pose = None
            validity = "controller_missing"
            tracking_valid = False
            trigger = grip = 0.0
        elif not isinstance(raw, Mapping):
            raise TypeError(f"XR {hand} controller state must be a mapping")
        else:
            tracking_valid = raw.get("tracking_valid") is True
            pose = _pose(raw.get("pose")) if tracking_valid else None
            validity = (
                "valid" if tracking_valid and pose is not None else "tracking_lost"
            )
            trigger = _unit_interval(raw.get("trigger", 0.0), f"{hand}.trigger")
            grip = _unit_interval(raw.get("grip", 0.0), f"{hand}.grip")
        squeeze = max(trigger, grip)
        poses[arm] = pose
        hands[arm] = hand_target(
            1.0 - squeeze,
            "close" if squeeze > 0 else "open",
            trigger=trigger,
            grip=grip,
            source="xr_controller",
        )
        metadata[arm] = {
            "validity": validity,
            "reason": "" if validity == "valid" else validity,
            "hand": hand,
            "tracking_valid": tracking_valid,
            "trigger": trigger,
            "grip": grip,
        }

    return TeleopSample(
        poses=poses,
        source_epoch=source_epoch,
        sequence=sequence,
        source_time_ns=receive_time,
        available_time_ns=available_time_ns,
        input_adapter="xr_controller_teleoperator",
        input_origin={
            "kind": "xr_controller",
            "runtime": config.runtime_name,
            "hands": dict(config.hand_to_arm),
        },
        clock_id=RECEIVE_CLOCK_ID,
        hand_targets=hands,
        sample_metadata=metadata,
        input_metadata={
            "xr_controller": {
                "runtime": config.runtime_name,
                "receive_time_ns": receive_time,
                "hands": dict(config.hand_to_arm),
            }
        },
    )


class XrControllerTeleoperator:
    """Participant-side adapter for HMD controllers.

    The class is deliberately small: runtime-specific OpenXR or Unity code only
    has to supply the neutral snapshot documented by ``xr_snapshot_to_sample``.
    Omitting that runtime is a configuration error, not an implicit keyboard-like
    fallback.
    """

    def __init__(
        self,
        config: XrControllerConfig,
        *,
        runtime: XrRuntime | None = None,
        clock=monotonic_ns,
    ) -> None:
        self.config = config
        self.participant_id = config.participant_id
        self.arm_ids = tuple(config.hand_to_arm.values())
        self._runtime = runtime
        self._clock = clock
        self._connected = False

    def connect(self) -> None:
        if self._runtime is None:
            raise XrRuntimeUnavailable(
                "OpenXR controller runtime is not connected; inject an XrRuntime "
                "adapter or configure the shared XR runtime node"
            )
        self._runtime.connect()
        self._connected = True

    def disconnect(self) -> None:
        if self._runtime is not None:
            self._runtime.disconnect()
        self._connected = False

    def read(self, tick_context: TickContext) -> TeleopSample | None:
        del tick_context
        if self._runtime is None:
            raise XrRuntimeUnavailable(
                "OpenXR controller runtime is not connected; cannot read input"
            )
        snapshot = self._runtime.read()
        if snapshot is None:
            return None
        return xr_snapshot_to_sample(
            self.config, snapshot, available_time_ns=self._clock()
        )

    def send_feedback(
        self,
        body_state: Mapping[str, Any] | None = None,
        camera_frame: Mapping[str, Any] | None = None,
    ) -> None:
        feedback = getattr(self._runtime, "send_feedback", None)
        if callable(feedback):
            feedback(body_state=body_state, camera_frame=camera_frame)


def xr_controller_producer(
    teleoperator: XrControllerTeleoperator,
    *,
    dataflow_id: str,
    session_clock_id: str,
    sample_decorator: SampleDecorator | None = None,
) -> ParticipantPoseProducer:
    """Wire an XR controller teleoperator into the one-stage pose producer."""
    assembler = ParticipantPoseAssembler(
        teleoperator.participant_id,
        teleoperator.arm_ids,
        dataflow_id=dataflow_id,
        producer=f"teleop/xr_controller/{teleoperator.participant_id}",
        input_kind="teleoperator",
        session_clock_id=session_clock_id,
        sample_decorator=sample_decorator,
    )
    return ParticipantPoseProducer(assembler, teleoperator.read)
