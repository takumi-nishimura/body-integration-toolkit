"""The common ``participant_pose`` contract shared by teleop, policy and source nodes.

Every participant-side producer, whether a human-operated teleoperator, an
autonomous policy or a non-interactive source, emits one envelope per
experiment-owned control tick. This module owns the envelope layout, the
participant-agnostic sample type and the single place where receiver host
times are mapped into the logical session clock, so the three producer
families cannot drift apart in how they report time, absence or provenance.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any

from ..contracts import Pose
from ..participants import ControlTickClockMapper
from ..workflow.messages import WORKFLOW_SCHEMA_VERSION, WorkflowMessageError

PARTICIPANT_POSE_MESSAGE = "participant_pose"
RECEIVE_CLOCK_ID = "local_monotonic_ns"
INPUT_KINDS = frozenset({"teleoperator", "policy", "source"})
HAND_OPENING_UNIT = "fraction_of_xarm_gripper_driver_travel"
HAND_OPENING_CONVENTION = "1_open_0_closed"
_HAND_INTENTS = frozenset({"open", "close", "hold"})
_SAMPLE_CORE_FIELDS = frozenset(
    {"operator_id", "source_epoch", "sequence", "session_time_ns", "available_time_ns"}
)

SampleDecorator = Callable[[str, dict[str, Any], int], dict[str, Any]]


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def hand_target(
    opening_fraction: float, intent: str = "hold", **provenance: Any
) -> dict[str, Any]:
    """Build one absolute hand opening command in the controller's gripper contract."""
    if (
        not isinstance(opening_fraction, int | float)
        or isinstance(opening_fraction, bool)
        or not isfinite(opening_fraction)
        or not 0 <= opening_fraction <= 1
    ):
        raise ValueError("opening_fraction must be finite within [0, 1]")
    if intent not in _HAND_INTENTS:
        raise ValueError(f"Unsupported hand intent {intent!r}")
    return {
        "opening_fraction": float(opening_fraction),
        "unit": HAND_OPENING_UNIT,
        "convention": HAND_OPENING_CONVENTION,
        "intent": intent,
        **provenance,
    }


def _check_hand_target(arm: str, value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Hand target for {arm} must be a mapping")
    payload = dict(value)
    opening = payload.get("opening_fraction")
    if not isinstance(opening, int | float) or isinstance(opening, bool):
        raise ValueError(f"Hand target for {arm} needs a numeric opening_fraction")
    hand_target(float(opening), payload.get("intent", "hold"))  # type: ignore[arg-type]
    if payload.get("unit", HAND_OPENING_UNIT) != HAND_OPENING_UNIT:
        raise ValueError(f"Unsupported hand opening unit for {arm}")
    if payload.get("convention", HAND_OPENING_CONVENTION) != HAND_OPENING_CONVENTION:
        raise ValueError(f"Unsupported hand opening convention for {arm}")
    return payload


@dataclass(frozen=True)
class TickContext:
    """One experiment-owned control tick as seen by a participant-side node.

    ``tick_host_ns`` is the receiver-host monotonic time at which the node observed
    the tick. It anchors the mapping from receiver arrival times into the logical
    session clock and is required only by producers that report host-clock times.
    """

    dataflow_id: str
    control_sequence: int
    episode_id: str
    tick: int
    time_ns: int
    decision_ns: int
    participants: tuple[str, ...]
    period_ns: int | None = None
    active_targets: tuple[str, ...] | None = None
    events: tuple[Mapping[str, Any], ...] = ()
    tick_host_ns: int | None = None

    @classmethod
    def from_control(
        cls, control: Mapping[str, Any], *, tick_host_ns: int | None = None
    ) -> TickContext:
        if control.get("control_kind") != "tick":
            raise WorkflowMessageError("a tick context needs a tick control message")
        try:
            active = control.get("active_targets")
            return cls(
                dataflow_id=_nonempty_str(control.get("dataflow_id"), "dataflow_id"),
                control_sequence=_nonnegative_int(
                    control.get("control_sequence"), "control_sequence"
                ),
                episode_id=_nonempty_str(control.get("episode_id"), "episode_id"),
                tick=_nonnegative_int(control.get("tick"), "tick"),
                time_ns=_nonnegative_int(control.get("time_ns"), "time_ns"),
                decision_ns=_nonnegative_int(control.get("decision_ns"), "decision_ns"),
                participants=tuple(control.get("participants", ())),
                period_ns=control.get("period_ns"),
                active_targets=tuple(active) if active is not None else None,
                events=tuple(control.get("events", ())),
                tick_host_ns=(
                    None
                    if tick_host_ns is None
                    else _nonnegative_int(tick_host_ns, "tick_host_ns")
                ),
            )
        except ValueError as exc:
            raise WorkflowMessageError(str(exc)) from exc

    def participant_events(self, participant_id: str) -> list[Mapping[str, Any]]:
        """Return experiment events addressed to one participant."""
        return [
            e
            for e in self.events
            if e.get("operator", e.get("participant")) == participant_id
        ]


@dataclass(frozen=True)
class ParticipantSample:
    """The newest canonical input of one participant, before envelope assembly.

    ``poses`` maps each target to a pose or ``None`` for an explicitly missing
    target, for example a lost rigid body or an observation that has not arrived.
    ``source_time_ns`` is the instant the represented information became known
    on ``clock_id``: the true receiver arrival for device input, or the arrival of
    the observation a policy inferred from. ``available_time_ns`` is the instant
    the sample itself became usable and is never earlier. Device acquisition
    times belong in ``input_metadata`` as provenance only.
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
    key_events: tuple[Mapping[str, Any], ...] = ()
    sample_metadata: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    input_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "source_epoch",
            "sequence",
            "source_time_ns",
            "available_time_ns",
        ):
            _nonnegative_int(getattr(self, name), name)
        if self.available_time_ns < self.source_time_ns:
            raise ValueError("available_time_ns must not precede source_time_ns")
        _nonempty_str(self.input_adapter, "input_adapter")
        _nonempty_str(self.clock_id, "clock_id")
        if not isinstance(self.input_origin, Mapping):
            raise TypeError("input_origin must be a mapping")
        for arm, pose in self.poses.items():
            if pose is not None and not isinstance(pose, Pose):
                raise TypeError(f"Pose for {arm} must be a Pose or None")
        for arm, target in self.hand_targets.items():
            if arm not in self.poses:
                raise ValueError(f"Hand target for unknown target {arm!r}")
            _check_hand_target(arm, target)
        for arm, metadata in self.sample_metadata.items():
            if arm not in self.poses:
                raise ValueError(f"Sample metadata for unknown target {arm!r}")
            if overlap := _SAMPLE_CORE_FIELDS & set(metadata):
                raise ValueError(
                    f"Sample metadata may not override canonical fields {sorted(overlap)}"
                )


def build_participant_pose(
    *,
    dataflow_id: str,
    producer: str,
    control_sequence: int,
    episode_id: str,
    tick: int,
    time_ns: int,
    decision_ns: int,
    participant_id: str,
    input_kind: str,
    input_adapter: str,
    input_origin: dict[str, Any],
    source_epoch: int | None,
    sequence: int | None,
    source_time_ns: int | None,
    source_clock_id: str,
    available_time_ns: int | None,
    available_clock_id: str,
    samples: dict[str, dict[str, Any]],
    key_events: list[dict[str, Any]],
    input_metadata: dict[str, Any] | None = None,
    bridge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one participant pose envelope without rewriting input evidence.

    The per-target sample records are authoritative. ``poses`` and
    ``hand_targets`` are derived views of those records, so missing poses stay
    missing and epoch, sequence, clock and origin values pass through unchanged.
    Sample records keep the alignment library's ``operator_id`` field name.
    """
    if input_kind not in INPUT_KINDS:
        raise ValueError(f"Unknown participant input kind {input_kind!r}")
    envelope = {
        "message_type": PARTICIPANT_POSE_MESSAGE,
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "dataflow_id": dataflow_id,
        "producer": producer,
        "control_sequence": control_sequence,
        "episode_id": episode_id,
        "tick": tick,
        "time_ns": time_ns,
        "decision_ns": decision_ns,
        "participant_id": participant_id,
        "input_kind": input_kind,
        "input_adapter": input_adapter,
        "input_origin": input_origin,
        "source_epoch": source_epoch,
        "sequence": sequence,
        "source_time_ns": source_time_ns,
        "source_clock_id": source_clock_id,
        "available_time_ns": available_time_ns,
        "available_clock_id": available_clock_id,
        "poses": {arm: sample["pose"] for arm, sample in samples.items()},
        "hand_targets": {
            arm: sample["gripper"]
            for arm, sample in samples.items()
            if sample.get("gripper") is not None
        },
        "samples": samples,
        "key_events": key_events,
    }
    if input_metadata is not None:
        envelope["input_metadata"] = input_metadata
    if bridge is not None:
        envelope["bridge"] = bridge
    return envelope


def validate_participant_pose(
    payload: Mapping[str, Any], dataflow_id: str
) -> Mapping[str, Any]:
    """Check the participant pose envelope and its derived views for consistency."""
    if payload.get("schema_version") != WORKFLOW_SCHEMA_VERSION:
        raise WorkflowMessageError("unsupported participant_pose schema")
    if payload.get("message_type") != PARTICIPANT_POSE_MESSAGE:
        raise WorkflowMessageError("expected a participant_pose message")
    if payload.get("dataflow_id") != dataflow_id:
        raise WorkflowMessageError("foreign dataflow in participant_pose")
    participant = payload.get("participant_id")
    if not isinstance(participant, str) or not participant:
        raise WorkflowMessageError("participant_pose needs a participant_id")
    if payload.get("input_kind") not in INPUT_KINDS:
        raise WorkflowMessageError("participant_pose needs a known input_kind")
    samples = payload.get("samples")
    poses = payload.get("poses")
    hands = payload.get("hand_targets")
    if not all(isinstance(value, dict) for value in (samples, poses, hands)):
        raise WorkflowMessageError("participant_pose needs samples, poses and hands")
    assert isinstance(samples, dict) and isinstance(poses, dict)
    assert isinstance(hands, dict)
    if set(samples) != set(poses):
        raise WorkflowMessageError("participant_pose poses and samples differ")
    for arm, sample in samples.items():
        if sample.get("operator_id") != participant:
            raise WorkflowMessageError("sample participant does not match envelope")
        if poses[arm] != sample.get("pose"):
            raise WorkflowMessageError(f"pose and sample payload differ for {arm}")
        if hands.get(arm) != sample.get("gripper"):
            raise WorkflowMessageError(f"hand target and sample differ for {arm}")
    return payload


class ExperimentSampleMetadata:
    """Attach experiment-declared frame and clock provenance to sample records.

    This is the same decoration the existing input producers apply through
    :func:`body_integration_toolkit.scenario.stream_sample_metadata`. The frame
    context is rebuilt at every episode boundary.
    """

    def __init__(self, ex: Any, participant_id: str) -> None:
        self.ex = ex
        self.participant_id = participant_id
        self.profile = ex.participant_profile(participant_id)
        self._context = ex.frame_context()

    def reset(self) -> None:
        self._context = self.ex.frame_context()

    def __call__(self, arm: str, record: dict[str, Any], time_ns: int) -> dict:
        from ..scenario import stream_sample_metadata

        return stream_sample_metadata(
            record,
            self.profile,
            self.participant_id,
            arm,
            self.ex,
            self._context,
            time_ns,
        )

    @classmethod
    def optional(cls, ex: Any, participant_id: str) -> ExperimentSampleMetadata | None:
        """Return the decorator when the experiment declares an input profile."""
        if participant_id not in ex.config["participants"]:
            return None
        return cls(ex, participant_id)


class ParticipantPoseAssembler:
    """Turn one participant's newest sample into the per-tick envelope.

    Samples on ``session_clock_id`` are used as-is. Samples on the receiver clock
    are mapped through the piecewise control-tick correspondence used by the
    existing participant input path, once per ``(epoch, sequence)``, so a held
    sample keeps its original arrival time on every later tick. When nothing has
    been observed yet, every target is reported missing at the envelope level
    with ``None`` epoch, sequence and times.
    """

    def __init__(
        self,
        participant_id: str,
        arm_ids: tuple[str, ...] | list[str],
        *,
        dataflow_id: str,
        producer: str,
        input_kind: str,
        session_clock_id: str,
        receive_clock_id: str = RECEIVE_CLOCK_ID,
        sample_decorator: SampleDecorator | None = None,
    ) -> None:
        self.participant_id = _nonempty_str(participant_id, "participant_id")
        self.arm_ids = tuple(arm_ids)
        if not self.arm_ids:
            raise ValueError("A participant pose needs at least one target")
        if input_kind not in INPUT_KINDS:
            raise ValueError(f"Unknown participant input kind {input_kind!r}")
        self.dataflow_id = _nonempty_str(dataflow_id, "dataflow_id")
        self.producer = _nonempty_str(producer, "producer")
        self.input_kind = input_kind
        self.session_clock_id = _nonempty_str(session_clock_id, "session_clock_id")
        self.receive_clock_id = _nonempty_str(receive_clock_id, "receive_clock_id")
        self._decorator = sample_decorator
        self._mapper = ControlTickClockMapper(receive_clock_id, session_clock_id)
        self._mapped: tuple[tuple[int, int], dict[str, Any]] | None = None

    def reset(self) -> None:
        """Start a new arrival-clock segment at an episode boundary."""
        self._mapper.reset()
        self._mapped = None
        reset = getattr(self._decorator, "reset", None)
        if callable(reset):
            reset()

    def _map_times(self, sample: ParticipantSample) -> dict[str, Any]:
        key = (sample.source_epoch, sample.sequence)
        if self._mapped is not None and self._mapped[0] == key:
            return self._mapped[1]
        if sample.clock_id == self.session_clock_id:
            timing: dict[str, Any] = {
                "session_time_ns": sample.source_time_ns,
                "available_time_ns": sample.available_time_ns,
                "receive": None,
            }
        elif sample.clock_id == self.receive_clock_id:
            source_time, evidence = self._mapper.map(sample.source_time_ns)
            available_time, available_evidence = self._mapper.map(
                sample.available_time_ns
            )
            receive: dict[str, Any] = {
                "available_clock_id": self.session_clock_id,
                "receive_time_ns": sample.source_time_ns,
                "receive_clock_id": self.receive_clock_id,
                "clock_mapping_ref": self._mapper.mapping_ref,
                "arrival_time_mapping": evidence,
            }
            timing = {
                "session_time_ns": source_time,
                "available_time_ns": max(source_time, available_time),
                "receive": receive,
            }
            if sample.available_time_ns != sample.source_time_ns:
                receive["available_host_ns"] = sample.available_time_ns
                receive["available_time_mapping"] = available_evidence
        else:
            raise ValueError(
                f"Sample clock {sample.clock_id!r} is neither the session clock "
                f"{self.session_clock_id!r} nor the receiver clock "
                f"{self.receive_clock_id!r}"
            )
        self._mapped = (key, timing)
        return timing

    def _record(
        self,
        arm: str,
        tick: TickContext,
        sample: ParticipantSample | None,
        timing: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if sample is None or timing is None:
            # Downstream alignment parses integer sample fields; mirror the existing
            # bridge placeholder and mark it so it cannot be read as an observation.
            record: dict[str, Any] = {
                "operator_id": self.participant_id,
                "source_epoch": 0,
                "sequence": 0,
                "session_time_ns": tick.time_ns,
                "available_time_ns": tick.time_ns,
                "pose": None,
                "validity": "no_input_observed",
            }
        else:
            pose = sample.poses.get(arm)
            record = dict(sample.sample_metadata.get(arm, {}))
            if arm not in sample.poses:
                record.setdefault("validity", "target_not_assigned")
            record.update(
                operator_id=self.participant_id,
                source_epoch=sample.source_epoch,
                sequence=sample.sequence,
                session_time_ns=timing["session_time_ns"],
                available_time_ns=timing["available_time_ns"],
            )
            if timing["receive"] is not None:
                record.update(
                    {
                        key: dict(value) if isinstance(value, dict) else value
                        for key, value in timing["receive"].items()
                    }
                )
            record["pose"] = asdict(pose) if pose is not None else None
            if arm in sample.hand_targets:
                record["gripper"] = dict(sample.hand_targets[arm])
        if self._decorator is not None:
            record = self._decorator(arm, record, tick.time_ns)
        return record

    def assemble(
        self, tick: TickContext, sample: ParticipantSample | None
    ) -> dict[str, Any]:
        if tick.dataflow_id != self.dataflow_id:
            raise WorkflowMessageError("foreign dataflow in participant tick")
        if tick.tick_host_ns is not None:
            self._mapper.observe_tick(tick.time_ns, tick.tick_host_ns)
        elif sample is not None and sample.clock_id != self.session_clock_id:
            raise ValueError("A receiver-clock sample needs the tick's host time")
        timing = self._map_times(sample) if sample is not None else None
        samples = {arm: self._record(arm, tick, sample, timing) for arm in self.arm_ids}
        metadata: dict[str, Any] = {
            "stream": f"participant_{self.input_kind}",
            "participant": self.participant_id,
            "observed": sample is not None,
        }
        if sample is not None and timing is not None:
            metadata.update(dict(sample.input_metadata))
            metadata.update(
                input_adapter=sample.input_adapter,
                input_origin=dict(sample.input_origin),
                source_epoch=sample.source_epoch,
                sequence=sample.sequence,
                session_time_ns=timing["session_time_ns"],
                available_time_ns=timing["available_time_ns"],
                available_clock_id=self.session_clock_id,
            )
            if timing["receive"] is not None:
                metadata.update(timing["receive"])
        return build_participant_pose(
            dataflow_id=self.dataflow_id,
            producer=self.producer,
            control_sequence=tick.control_sequence,
            episode_id=tick.episode_id,
            tick=tick.tick,
            time_ns=tick.time_ns,
            decision_ns=tick.decision_ns,
            participant_id=self.participant_id,
            input_kind=self.input_kind,
            input_adapter=(
                sample.input_adapter if sample is not None else "no_input_observed"
            ),
            input_origin=(
                dict(sample.input_origin)
                if sample is not None
                else {"kind": "no_input_observed"}
            ),
            source_epoch=sample.source_epoch if sample is not None else None,
            sequence=sample.sequence if sample is not None else None,
            source_time_ns=timing["session_time_ns"] if timing else None,
            source_clock_id=self.session_clock_id,
            available_time_ns=timing["available_time_ns"] if timing else None,
            available_clock_id=self.session_clock_id,
            samples=samples,
            key_events=[dict(e) for e in sample.key_events] if sample else [],
            input_metadata=metadata,
        )


class ParticipantPoseProducer:
    """Drive any participant-side reader from the experiment's trial control stream.

    ``read`` returns the newest sample for a tick, or ``None`` when nothing has
    been observed. ``on_control`` sees every control message first, which lets
    interactive teleoperators track trial state without a second node.
    """

    def __init__(
        self,
        assembler: ParticipantPoseAssembler,
        read: Callable[[TickContext], ParticipantSample | None],
        *,
        on_episode_start: Callable[[], None] | None = None,
        on_control: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.assembler = assembler
        self._read = read
        self._on_episode_start = on_episode_start
        self._on_control = on_control

    @property
    def participant_id(self) -> str:
        return self.assembler.participant_id

    def handle_control(
        self, control: Mapping[str, Any], *, tick_host_ns: int | None = None
    ) -> dict[str, Any] | None:
        if self._on_control is not None:
            self._on_control(control)
        kind = control.get("control_kind")
        if kind == "episode_start":
            self.assembler.reset()
            if self._on_episode_start is not None:
                self._on_episode_start()
            return None
        if kind != "tick" or self.participant_id not in control.get("participants", ()):
            return None
        tick = TickContext.from_control(control, tick_host_ns=tick_host_ns)
        return self.assembler.assemble(tick, self._read(tick))
