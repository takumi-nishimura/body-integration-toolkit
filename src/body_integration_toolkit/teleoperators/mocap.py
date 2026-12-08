"""Participant-side extraction of arm targets from the shared mocap stream."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from time import monotonic_ns
from typing import Any

from ..contracts import Pose
from ..geometry import compose
from ..sources.mocap_stream import MocapFrame
from ..sources.pose_envelope import (
    RECEIVE_CLOCK_ID,
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    SampleDecorator,
    TickContext,
)
from .base import MocapTargetMapping, TeleopSample


@dataclass(frozen=True)
class MocapTeleoperatorConfig:
    """Experiment configuration for one participant's shared-stream extraction."""

    participant_id: str
    targets: Mapping[str, MocapTargetMapping]
    stream_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.participant_id, str) or not self.participant_id:
            raise ValueError("A mocap teleoperator needs a nonempty participant_id")
        if not self.targets:
            raise ValueError("A mocap teleoperator needs at least one target")
        for arm, target in self.targets.items():
            if not isinstance(target, MocapTargetMapping):
                raise TypeError(f"Mocap target {arm!r} is not a MocapTargetMapping")
            if target.arm_id != arm:
                raise ValueError(f"Mocap target {arm!r} is labelled {target.arm_id!r}")
        if self.stream_id is not None and (
            not isinstance(self.stream_id, str) or not self.stream_id
        ):
            raise ValueError("stream_id must be nonempty when given")

    @classmethod
    def from_mapping(
        cls, participant_id: str, spec: Mapping[str, Any]
    ) -> MocapTeleoperatorConfig:
        """Parse ``participants.<id>.teleoperator`` from an experiment configuration."""
        if not isinstance(spec, Mapping):
            raise TypeError("A mocap teleoperator configuration must be a mapping")
        allowed = {"type", "stream", "targets"}
        if unknown := set(spec) - allowed:
            raise ValueError(f"Unknown mocap teleoperator settings: {sorted(unknown)}")
        if spec.get("type", "mocap") != "mocap":
            raise ValueError(f"Teleoperator {participant_id!r} is not a mocap input")
        raw_targets = spec.get("targets")
        if not isinstance(raw_targets, Mapping) or not raw_targets:
            raise ValueError("A mocap teleoperator needs a nonempty targets mapping")
        targets = {
            arm: MocapTargetMapping.from_mapping(arm, raw)
            for arm, raw in raw_targets.items()
        }
        return cls(participant_id, targets, stream_id=spec.get("stream"))


def _target_evidence(target: MocapTargetMapping) -> dict[str, Any]:
    return {
        "rigid_body": target.rigid_body,
        "rigid_body_id": target.rigid_body_id,
        "offset": asdict(target.offset) if target.offset is not None else None,
    }


class MocapTeleoperator:
    """Extract one participant's configured rigid bodies from shared frames.

    The shared ``mocap_source`` stream owns reception. This teleoperator therefore
    never opens a second Motive connection. It copies the frame's receiver arrival
    time and epoch without modification; ``available_time_ns`` is stamped once when
    the frame becomes available to this participant-side adapter.
    """

    def __init__(
        self,
        participant_id: str,
        targets: Mapping[str, MocapTargetMapping | Mapping[str, Any]],
        *,
        stream_id: str | None = None,
        clock=monotonic_ns,
    ) -> None:
        coerced = {}
        for arm, target in targets.items():
            if isinstance(target, MocapTargetMapping):
                mapping = target
            elif isinstance(target, Mapping):
                mapping = MocapTargetMapping.from_mapping(arm, target)
            else:
                raise TypeError(f"Mocap target {arm!r} must be a target mapping")
            if mapping.arm_id != arm:
                raise ValueError(f"Mocap target {arm!r} is labelled {mapping.arm_id!r}")
            coerced[arm] = mapping
        self.config = MocapTeleoperatorConfig(
            participant_id, coerced, stream_id=stream_id
        )
        self.participant_id = participant_id
        self.arm_ids = tuple(coerced)
        self._clock = clock
        self._connected = False
        self._latest_frame: MocapFrame | None = None
        self._latest_sample: TeleopSample | None = None
        self._latest_available_time_ns: int | None = None
        self.last_feedback: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls, config: MocapTeleoperatorConfig, *, clock=monotonic_ns
    ) -> MocapTeleoperator:
        return cls(
            config.participant_id,
            config.targets,
            stream_id=config.stream_id,
            clock=clock,
        )

    @classmethod
    def from_mapping(
        cls, participant_id: str, spec: Mapping[str, Any], *, clock=monotonic_ns
    ) -> MocapTeleoperator:
        return cls.from_config(
            MocapTeleoperatorConfig.from_mapping(participant_id, spec), clock=clock
        )

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    @staticmethod
    def _locate(
        frame: MocapFrame, target: MocapTargetMapping
    ) -> tuple[Any | None, str]:
        by_id = (
            frame.by_id(target.rigid_body_id)
            if target.rigid_body_id is not None
            else None
        )
        by_name = (
            frame.by_name(target.rigid_body) if target.rigid_body is not None else None
        )
        if target.rigid_body is not None and target.rigid_body_id is not None:
            if by_id is None and by_name is None:
                return None, "rigid_body_missing"
            if by_id is None or by_name is None or by_id != by_name:
                return None, "target_selector_mismatch"
            return by_id, ""
        body = by_id if target.rigid_body_id is not None else by_name
        if body is None:
            return None, "rigid_body_missing"
        return body, ""

    def _newer(self, frame: MocapFrame) -> bool:
        latest = self._latest_frame
        if latest is None:
            return True
        if frame.source_epoch < latest.source_epoch:
            return False
        if frame.source_epoch == latest.source_epoch:
            return frame.sequence > latest.sequence
        return True

    def _sample(self, frame: MocapFrame, available_time_ns: int) -> TeleopSample:
        poses: dict[str, Pose | None] = {}
        metadata: dict[str, dict[str, Any]] = {}
        for arm, target in self.config.targets.items():
            body, missing_reason = self._locate(frame, target)
            pose = None
            validity = missing_reason or "valid"
            tracking_valid = False
            if body is not None and not missing_reason:
                tracking_valid = body.tracking_valid and body.pose is not None
                if tracking_valid:
                    assert body.pose is not None
                    pose = (
                        compose(body.pose, target.offset)
                        if target.offset is not None
                        else body.pose
                    )
                else:
                    validity = "tracking_lost"
            poses[arm] = pose
            metadata[arm] = {
                "validity": validity,
                "reason": "" if validity == "valid" else validity,
                "target": _target_evidence(target),
                "rigid_body": None if body is None else body.name,
                "rigid_body_id": None if body is None else body.rigid_body_id,
                "tracking_valid": tracking_valid,
                "motive_frame_number": frame.motive_frame_number,
            }
        return TeleopSample(
            poses=poses,
            source_epoch=frame.source_epoch,
            sequence=frame.sequence,
            source_time_ns=frame.receive_time_ns,
            available_time_ns=available_time_ns,
            input_adapter="mocap_teleoperator",
            input_origin={
                "kind": "shared_mocap_stream",
                "stream_id": frame.stream_id,
                "targets": {
                    arm: _target_evidence(target)
                    for arm, target in self.config.targets.items()
                },
            },
            clock_id=RECEIVE_CLOCK_ID,
            sample_metadata=metadata,
            input_metadata={
                "mocap_frame": {
                    "stream_id": frame.stream_id,
                    "source_epoch": frame.source_epoch,
                    "sequence": frame.sequence,
                    "motive_frame_number": frame.motive_frame_number,
                    "receive_time_ns": frame.receive_time_ns,
                    "receive_clock_id": frame.receive_clock_id,
                    "source_time_ns": frame.source_time_ns,
                    "source_clock_id": frame.source_clock_id,
                    "quality": dict(frame.quality),
                },
                "synchronization": {
                    "kind": "shared_motive_frame_number",
                    "motive_frame_number": frame.motive_frame_number,
                },
            },
        )

    def ingest_frame(
        self, frame: MocapFrame, *, available_time_ns: int | None = None
    ) -> bool:
        """Accept a newer shared frame; return whether it replaced the latest sample."""
        if not isinstance(frame, MocapFrame):
            raise TypeError("MocapTeleoperator.ingest_frame expects a MocapFrame")
        if (
            self.config.stream_id is not None
            and frame.stream_id != self.config.stream_id
        ):
            raise ValueError(
                f"Expected mocap stream {self.config.stream_id!r}, received {frame.stream_id!r}"
            )
        if not self._newer(frame):
            return False
        if available_time_ns is None:
            available_time_ns = self._clock()
        if type(available_time_ns) is not int or available_time_ns < 0:
            raise ValueError("available_time_ns must be a nonnegative integer")
        self._latest_frame = frame
        self._latest_available_time_ns = available_time_ns
        self._latest_sample = self._sample(frame, available_time_ns)
        return True

    def read(self, tick_context: TickContext) -> TeleopSample | None:
        """Return the newest extracted sample without changing its arrival evidence."""
        del tick_context
        return self._latest_sample

    def send_feedback(
        self,
        body_state: Mapping[str, Any] | None = None,
        camera_frame: Mapping[str, Any] | None = None,
    ) -> None:
        self.last_feedback = {"body_state": body_state, "camera_frame": camera_frame}


def mocap_teleoperator_producer(
    teleoperator: MocapTeleoperator,
    *,
    dataflow_id: str,
    session_clock_id: str,
    sample_decorator: SampleDecorator | None = None,
) -> ParticipantPoseProducer:
    """Wire one mocap teleoperator into the common one-stage producer."""
    assembler = ParticipantPoseAssembler(
        teleoperator.participant_id,
        teleoperator.arm_ids,
        dataflow_id=dataflow_id,
        producer=f"teleop/mocap/{teleoperator.participant_id}",
        input_kind="teleoperator",
        session_clock_id=session_clock_id,
        sample_decorator=sample_decorator,
    )
    return ParticipantPoseProducer(assembler, teleoperator.read)
