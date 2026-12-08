"""Participant-side autonomous policy contracts and pose conversion helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..contracts import Pose
from ..sources.pose_envelope import (
    RECEIVE_CLOCK_ID,
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    ParticipantSample,
    SampleDecorator,
    TickContext,
)


@dataclass(frozen=True)
class PolicyAction:
    """One participant action produced from an observation.

    ``source_time_ns`` is the observation time on ``clock_id`` (for this adapter
    family, the time the observation became available to the participant-side
    policy). ``available_time_ns`` is the completion time of the inference that
    produced this action. The two are separate even when a synchronous mock or
    a fast policy makes them numerically close. For an action chunk deferred to
    later ticks both times remain those of the original observation and
    inference; they are not re-stamped at the consuming tick.
    """

    poses: Mapping[str, Pose | None]
    source_epoch: int
    sequence: int
    source_time_ns: int
    available_time_ns: int
    input_adapter: str
    input_origin: Mapping[str, Any]
    clock_id: str = RECEIVE_CLOCK_ID
    hand_targets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    sample_metadata: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    input_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "source_epoch",
            "sequence",
            "source_time_ns",
            "available_time_ns",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.available_time_ns < self.source_time_ns:
            raise ValueError("Policy inference cannot complete before its observation")
        if not isinstance(self.input_adapter, str) or not self.input_adapter:
            raise ValueError("input_adapter must be nonempty")
        if not isinstance(self.clock_id, str) or not self.clock_id:
            raise ValueError("clock_id must be nonempty")
        if not isinstance(self.input_origin, Mapping):
            raise TypeError("input_origin must be a mapping")
        for arm, pose in self.poses.items():
            if pose is not None and not isinstance(pose, Pose):
                raise TypeError(f"Policy pose for {arm} must be a Pose or None")


@dataclass(frozen=True)
class PolicyActionChunk:
    """A fixed action chunk produced by one inference operation."""

    actions: tuple[Mapping[str, Pose | None], ...]
    source_time_ns: int
    available_time_ns: int
    source_epoch: int
    inference_sequence: int
    input_adapter: str
    input_origin: Mapping[str, Any]
    clock_id: str = RECEIVE_CLOCK_ID
    hand_actions: tuple[Mapping[str, Mapping[str, Any]], ...] = ()

    def __post_init__(self) -> None:
        if not self.actions:
            raise ValueError("A policy action chunk needs at least one action")
        if self.hand_actions and len(self.hand_actions) != len(self.actions):
            raise ValueError("hand_actions must match the action chunk length")
        for name in (
            "source_time_ns",
            "available_time_ns",
            "source_epoch",
            "inference_sequence",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.available_time_ns < self.source_time_ns:
            raise ValueError("A chunk cannot complete before its observation")

    def action_at(self, index: int, *, sequence: int) -> PolicyAction:
        """Project one deferred chunk element without re-stamping inference evidence."""
        if type(index) is not int or not 0 <= index < len(self.actions):
            raise ValueError("Action chunk index out of range")
        return PolicyAction(
            poses=self.actions[index],
            source_epoch=self.source_epoch,
            sequence=sequence,
            source_time_ns=self.source_time_ns,
            available_time_ns=self.available_time_ns,
            input_adapter=self.input_adapter,
            input_origin=self.input_origin,
            clock_id=self.clock_id,
            hand_targets=(self.hand_actions[index] if self.hand_actions else {}),
            input_metadata={
                "inference": {
                    "status": "chunked",
                    "inference_sequence": self.inference_sequence,
                    "chunk_index": index,
                    "chunk_length": len(self.actions),
                    "deferred": index > 0,
                }
            },
        )


@runtime_checkable
class ParticipantPolicy(Protocol):
    """An autonomous participant-side policy producing pose actions."""

    participant_id: str

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def observe(
        self,
        camera_frame: Mapping[str, Any] | None = None,
        body_state: Mapping[str, Any] | None = None,
    ) -> None: ...

    def predict(self, tick_context: TickContext) -> PolicyAction | None:
        """Return the newest completed action, or ``None`` while none is available."""
        ...


def policy_action_to_sample(action: PolicyAction) -> ParticipantSample:
    """Convert a policy action without changing observation or inference times."""
    metadata = dict(action.input_metadata)
    inference = metadata.get("inference")
    if inference is not None and not isinstance(inference, Mapping):
        raise TypeError("Policy input_metadata['inference'] must be a mapping")
    return ParticipantSample(
        poses=action.poses,
        source_epoch=action.source_epoch,
        sequence=action.sequence,
        source_time_ns=action.source_time_ns,
        available_time_ns=action.available_time_ns,
        input_adapter=action.input_adapter,
        input_origin=action.input_origin,
        clock_id=action.clock_id,
        hand_targets=action.hand_targets,
        sample_metadata=action.sample_metadata,
        input_metadata=metadata,
    )


def policy_producer(
    policy: ParticipantPolicy,
    arm_ids: tuple[str, ...] | list[str],
    *,
    dataflow_id: str,
    session_clock_id: str,
    producer: str | None = None,
    sample_decorator: SampleDecorator | None = None,
    on_episode_start: Callable[[], None] | None = None,
    on_control: Callable[[Mapping[str, Any]], None] | None = None,
) -> ParticipantPoseProducer:
    """Wire a participant policy into the common one-stage producer.

    ``None`` predictions are assembled as explicit ``no_input_observed`` absence.
    Completed actions pass through ``policy_action_to_sample`` by convention in
    the policy implementation, so asynchronous inference and deferred action
    chunks retain the original observation/inference times.
    """
    participant = policy.participant_id
    assembler = ParticipantPoseAssembler(
        participant,
        arm_ids,
        dataflow_id=dataflow_id,
        producer=producer or f"policy/{participant}",
        input_kind="policy",
        session_clock_id=session_clock_id,
        sample_decorator=sample_decorator,
    )

    def read(tick: TickContext) -> ParticipantSample | None:
        action = policy.predict(tick)
        return None if action is None else policy_action_to_sample(action)

    return ParticipantPoseProducer(
        assembler,
        read,
        on_episode_start=on_episode_start,
        on_control=on_control,
    )
