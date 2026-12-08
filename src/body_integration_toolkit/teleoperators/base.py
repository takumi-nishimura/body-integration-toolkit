"""The human-operated input device contract for body integration experiments.

This extends LeRobot's ``Teleoperator`` idea (connect, read an action, send
feedback, disconnect) for shared-body research: a reading is a per-target pose
sample with explicit absence, receiver arrival time, epoch and sequence, and
feedback may include the observed body state or a camera frame because some
devices, such as a focus-bound keyboard window, must present in-process.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..contracts import Pose
from ..sources.pose_envelope import (
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    ParticipantSample,
    SampleDecorator,
    TickContext,
    build_participant_pose,
    hand_target,
)

__all__ = [
    "MocapTargetMapping",
    "TeleopSample",
    "Teleoperator",
    "TickContext",
    "build_participant_pose",
    "hand_target",
    "teleoperator_producer",
]


@dataclass(frozen=True)
class TeleopSample(ParticipantSample):
    """One teleoperator reading; a ``None`` pose marks an explicitly missing target.

    Times default to the receiver host's monotonic clock: ``source_time_ns`` is the
    true arrival of the device data on the single receiving PC and
    ``available_time_ns`` the instant it reached this node. Device acquisition
    times are provenance in ``input_metadata`` and never drive control.
    """


@runtime_checkable
class Teleoperator(Protocol):
    """A human-operated input device producing one participant's samples."""

    participant_id: str

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def read(self, tick_context: TickContext) -> TeleopSample | None:
        """Return the newest reading, or ``None`` when nothing has been observed."""
        ...

    def send_feedback(
        self,
        body_state: Mapping[str, Any] | None = None,
        camera_frame: Mapping[str, Any] | None = None,
    ) -> None: ...


_TARGET_KEYS = frozenset({"rigid_body", "rigid_body_id", "offset"})


@dataclass(frozen=True)
class MocapTargetMapping:
    """Which rigid body drives one target, with an optional body-frame offset.

    At least one of ``rigid_body`` (Motive asset name) and ``rigid_body_id``
    (streaming ID) is required. When both are given, the frame must contain a
    body that matches both, so a renamed or renumbered asset cannot silently
    drive the wrong arm. ``offset`` is expressed in the rigid body's frame, for
    example from the marker set origin to the wrist point being controlled.
    """

    arm_id: str
    rigid_body: str | None = None
    rigid_body_id: int | None = None
    offset: Pose | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.arm_id, str) or not self.arm_id:
            raise ValueError("A mocap target needs a nonempty arm_id")
        if self.rigid_body is None and self.rigid_body_id is None:
            raise ValueError(
                f"Mocap target {self.arm_id!r} needs rigid_body or rigid_body_id"
            )
        if self.rigid_body is not None and (
            not isinstance(self.rigid_body, str) or not self.rigid_body.strip()
        ):
            raise ValueError(f"Mocap target {self.arm_id!r} has an empty rigid_body")
        if self.rigid_body_id is not None and (
            type(self.rigid_body_id) is not int or self.rigid_body_id < 0
        ):
            raise ValueError(
                f"Mocap target {self.arm_id!r} needs a nonnegative integer rigid_body_id"
            )
        if self.offset is not None and not isinstance(self.offset, Pose):
            raise TypeError(f"Mocap target {self.arm_id!r} offset must be a Pose")

    @classmethod
    def from_mapping(cls, arm_id: str, spec: Mapping[str, Any]) -> MocapTargetMapping:
        """Parse one ``targets.<arm>`` entry of an experiment configuration."""
        if not isinstance(spec, Mapping):
            raise TypeError(f"Mocap target {arm_id!r} must be a mapping")
        if unknown := set(spec) - _TARGET_KEYS:
            raise ValueError(
                f"Unknown mocap target settings for {arm_id!r}: {sorted(unknown)}"
            )
        offset = spec.get("offset")
        if offset is not None:
            if not isinstance(offset, Mapping):
                raise TypeError(f"Mocap target {arm_id!r} offset must be a mapping")
            offset = Pose(**offset)
        return cls(
            arm_id,
            rigid_body=spec.get("rigid_body"),
            rigid_body_id=spec.get("rigid_body_id"),
            offset=offset,
        )


def teleoperator_producer(
    teleoperator: Teleoperator,
    arm_ids: tuple[str, ...] | list[str],
    *,
    dataflow_id: str,
    session_clock_id: str,
    producer: str | None = None,
    sample_decorator: SampleDecorator | None = None,
    on_episode_start: Any = None,
    on_control: Any = None,
) -> ParticipantPoseProducer:
    """Wire a teleoperator into the one-stage ``participant_pose`` producer."""
    participant = teleoperator.participant_id
    assembler = ParticipantPoseAssembler(
        participant,
        arm_ids,
        dataflow_id=dataflow_id,
        producer=producer or f"teleop/{participant}",
        input_kind="teleoperator",
        session_clock_id=session_clock_id,
        sample_decorator=sample_decorator,
    )
    return ParticipantPoseProducer(
        assembler,
        teleoperator.read,
        on_episode_start=on_episode_start,
        on_control=on_control,
    )
