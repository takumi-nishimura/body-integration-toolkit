"""One-stage keyboard teleoperator with optional in-process visual feedback."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from time import monotonic_ns
from typing import Any

from ..contracts import Pose
from .terminal import ParticipantTerminalRuntime
from ..sources.pose_envelope import (
    RECEIVE_CLOCK_ID,
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    SampleDecorator,
    TickContext,
)
from ..workflow.trial import TRIAL_REQUEST_MESSAGE
from .base import TeleopSample

_CONTROL_KEYS = {"ENTER", "N", "ESCAPE", "CLOSE"}


def _pose(value: Any) -> Pose | None:
    if value is None:
        return None
    if isinstance(value, Pose):
        return value
    if isinstance(value, Mapping):
        return Pose(**dict(value))
    raise TypeError("participant_input poses must be Pose objects, mappings or None")


def _validate_script_events(events: tuple[Mapping[str, Any], ...], label: str) -> None:
    last = -1
    for event in events:
        at = event.get("at")
        key = event.get("key")
        pressed = event.get("pressed")
        if type(at) is not int or at < 0 or at < last:
            raise ValueError(f"{label} event ticks must be nonnegative and ordered")
        if not isinstance(key, str) or not key or type(pressed) is not bool:
            raise ValueError(f"{label} events need a key and boolean pressed state")
        last = at


def teleop_sample_from_participant_input(
    payload: Mapping[str, Any],
    *,
    available_time_ns: int | None = None,
    receive_host_ns: int | None = None,
) -> TeleopSample:
    """Convert one terminal packet into the direct one-stage teleoperator sample.

    This is the same boundary crossing the former two-stage bridge performed, but
    it happens inside the keyboard teleoperator. The packet's epoch, sequence,
    client arrival time, key events and input origin are preserved; no pose or
    timing value is rewritten.
    """
    if payload.get("message_type") != "participant_input":
        raise ValueError("expected a participant_input keyboard packet")
    participant = payload.get("participant")
    if not isinstance(participant, str) or not participant:
        raise ValueError("participant_input needs a nonempty participant")
    source_epoch = payload.get("source_epoch")
    sequence = payload.get("sequence")
    client_time = payload.get("client_time_ns")
    client_clock = payload.get("client_clock_id")
    if (
        type(source_epoch) is not int
        or source_epoch < 0
        or type(sequence) is not int
        or sequence < 0
        or type(client_time) is not int
        or client_time < 0
        or not isinstance(client_clock, str)
        or not client_clock
    ):
        raise ValueError(
            "participant_input needs valid epoch, sequence and client time"
        )
    if receive_host_ns is None:
        receive_host_ns = client_time
    if available_time_ns is None:
        available_time_ns = receive_host_ns
    if type(receive_host_ns) is not int or receive_host_ns < 0:
        raise ValueError("receive_host_ns must be a nonnegative integer")
    if type(available_time_ns) is not int or available_time_ns < receive_host_ns:
        raise ValueError("available_time_ns must not precede receive_host_ns")

    raw_samples = payload.get("samples")
    raw_poses = payload.get("poses")
    if not isinstance(raw_samples, Mapping) or not isinstance(raw_poses, Mapping):
        raise ValueError("participant_input needs samples and poses")
    poses: dict[str, Pose | None] = {}
    hand_targets: dict[str, Mapping[str, Any]] = {}
    sample_metadata: dict[str, dict[str, Any]] = {}
    for arm, raw_sample in raw_samples.items():
        if not isinstance(raw_sample, Mapping):
            raise ValueError("participant_input sample records must be mappings")
        if raw_sample.get("pose") != raw_poses.get(arm):
            raise ValueError("participant_input sample and pose payload differ")
        poses[arm] = _pose(raw_sample.get("pose"))
        if raw_sample.get("gripper") is not None:
            hand_targets[arm] = dict(raw_sample["gripper"])
        reserved = {
            "operator_id",
            "source_epoch",
            "sequence",
            "session_time_ns",
            "available_time_ns",
            "pose",
            "gripper",
        }
        sample_metadata[arm] = {
            key: value for key, value in raw_sample.items() if key not in reserved
        }

    events = []
    for raw in payload.get("key_events", []):
        if not isinstance(raw, Mapping):
            raise ValueError("participant_input key events must be mappings")
        event = dict(raw)
        event.update(
            source_epoch=source_epoch,
            input_sequence=sequence,
            client_clock_id=client_clock,
            receive_host_ns=receive_host_ns,
        )
        events.append(event)

    return TeleopSample(
        poses=poses,
        source_epoch=source_epoch,
        sequence=sequence,
        source_time_ns=receive_host_ns,
        available_time_ns=available_time_ns,
        input_adapter=payload.get("input_adapter", "participant_keyboard_terminal"),
        input_origin=payload.get("input_origin", {"kind": "unspecified"}),
        clock_id=RECEIVE_CLOCK_ID,
        hand_targets=hand_targets,
        key_events=tuple(events),
        sample_metadata=sample_metadata,
        input_metadata={
            "stream": "participant_input",
            "participant": participant,
            "client_time_ns": client_time,
            "client_clock_id": client_clock,
            "receive_host_ns": receive_host_ns,
            "period_ns": payload.get("period_ns"),
            "input_stalled": payload.get("input_stalled", False),
            "session_id": payload.get("session_id"),
        },
    )


class KeyboardTeleoperator:
    """Integrate keyboard input in the same process that presents feedback.

    OS window focus makes a separate input bridge unsafe: key events are owned by
    the focused window process. This teleoperator keeps that constraint while
    removing the second packet boundary. ``poll_input`` closes one device sample,
    and ``read`` returns the newest one for the experiment tick without changing
    its arrival time. In headless use no window is required.
    """

    def __init__(
        self,
        participant_id: str,
        arm_ids: tuple[str, ...] | list[str],
        *,
        dataflow_id: str,
        period_ns: int,
        linear_speed_m_s: float = 0.10,
        angular_speed_rad_s: float = 0.50,
        scripted_events: tuple[Mapping[str, Any], ...] = (),
        script_identity: Mapping[str, Any] | None = None,
        validation_events: tuple[Mapping[str, Any], ...] = (),
        grippers: tuple[str, ...] | list[str] = (),
        gripper_speed_fraction_s: float = 0.5,
        initial_opening_fractions: Mapping[str, float] | None = None,
        human_origin: Mapping[str, Any] | None = None,
        source_epoch: int | None = None,
        window: Any = None,
        feedback_sink: Callable[
            [Mapping[str, Any] | None, Mapping[str, Any] | None], None
        ]
        | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        scripted = tuple(dict(event) for event in scripted_events)
        validation = tuple(dict(event) for event in validation_events)
        _validate_script_events(scripted, "scripted")
        _validate_script_events(validation, "validation")
        if scripted and validation:
            raise ValueError("Select either scripted playback or validation injection")
        self.participant_id = participant_id
        self.arm_ids = tuple(arm_ids)
        self.period_ns = period_ns
        self._clock = clock
        self._window = window
        self._feedback_sink = feedback_sink
        self._validation_source = validation
        self._pending_validation = list(validation)
        self._input_sequence = 0
        self._latest_sample: TeleopSample | None = None
        self._latest_payload: dict[str, Any] | None = None
        self._trial_requests: list[dict[str, Any]] = []
        self._request_sequence = 0
        self._episode_active = False
        self._start_pending = False
        self._end_pending = False
        self._stop_pending = False
        self._connected = False
        self.last_feedback: dict[str, Any] = {}
        self.runtime = ParticipantTerminalRuntime(
            participant_id,
            "teleop-keyboard",
            self.arm_ids,
            dataflow_id=dataflow_id,
            period_ns=period_ns,
            linear_speed_m_s=linear_speed_m_s,
            angular_speed_rad_s=angular_speed_rad_s,
            scripted_events=scripted,
            script_identity=dict(script_identity) if script_identity else None,
            clock=clock,
            source_epoch=source_epoch,
            grippers=tuple(grippers),
            gripper_speed_fraction_s=gripper_speed_fraction_s,
            initial_opening_fractions=(
                dict(initial_opening_fractions) if initial_opening_fractions else None
            ),
            human_origin=dict(human_origin) if human_origin else None,
        )

    @property
    def last_input_payload(self) -> dict[str, Any] | None:
        """Return the most recent terminal packet for provenance-level tests."""
        return self._latest_payload

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False
        close = getattr(self._window, "close", None)
        if callable(close):
            close()

    def restart(self, session_id: str | None = None) -> None:
        """Restart the terminal stream explicitly at a session boundary."""
        self.runtime.restart(session_id)
        self._input_sequence = 0
        self._pending_validation = list(self._validation_source)
        self._latest_sample = None
        self._latest_payload = None

    def _window_events(self) -> list[tuple]:
        if self._window is None:
            return []
        poll = getattr(self._window, "poll_timed", None)
        if not callable(poll):
            poll = getattr(self._window, "poll", None)
        return list(poll()) if callable(poll) else []

    def _inject_due_validation_events(self, edges: list[tuple]) -> None:
        while (
            self._pending_validation
            and self._pending_validation[0]["at"] <= self._input_sequence
        ):
            item = self._pending_validation.pop(0)
            edges.append(
                (
                    str(item["key"]).upper(),
                    bool(item["pressed"]),
                    self._clock(),
                    "automated_validation_injection",
                )
            )

    def _request(
        self,
        kind: str,
        edge: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        request = {
            "message_type": TRIAL_REQUEST_MESSAGE,
            "schema_version": 1,
            "dataflow_id": payload["dataflow_id"],
            "producer": f"teleop/keyboard/{self.participant_id}",
            "operator_id": self.participant_id,
            "request_sequence": self._request_sequence,
            "request_kind": kind,
            "source_epoch": payload["source_epoch"],
            "input_sequence": payload["sequence"],
            "client_time_ns": edge["client_time_ns"],
            "client_clock_id": payload["client_clock_id"],
            "key_event": dict(edge),
            "key_events": list(payload["key_events"]),
            "input_origin": dict(payload["input_origin"]),
        }
        self._request_sequence += 1
        return request

    def _capture_trial_requests(self, payload: Mapping[str, Any]) -> None:
        for edge in payload.get("key_events", []):
            if edge.get("pressed") is not True:
                continue
            key = edge.get("key")
            kind = ""
            if key == "N":
                if self._episode_active and not self._end_pending:
                    kind = "trial_end"
                    self._end_pending = True
                elif (
                    not self._episode_active
                    and not self._start_pending
                    and not self._stop_pending
                ):
                    kind = "trial_start"
                    self._start_pending = True
            elif key == "ENTER" and self._episode_active:
                kind = "rearm"
            elif key in {"ESCAPE", "CLOSE"} and not self._stop_pending:
                kind = "session_stop"
                self._stop_pending = True
            if kind:
                self._trial_requests.append(self._request(kind, edge, payload))

    def poll_input(self) -> TeleopSample | None:
        """Close one keyboard input interval and cache it as the newest reading."""
        edges = self._window_events()
        self._inject_due_validation_events(edges)
        payload = self.runtime.sample_input(edges)
        self._input_sequence += 1
        available = self._clock()
        sample = teleop_sample_from_participant_input(
            payload,
            available_time_ns=max(available, payload["client_time_ns"]),
            receive_host_ns=payload["client_time_ns"],
        )
        self._latest_payload = payload
        self._latest_sample = sample
        self._capture_trial_requests(payload)
        return sample

    def read(self, tick_context: TickContext) -> TeleopSample | None:
        """Return the newest keyboard sample, sampling once if none exists yet."""
        del tick_context
        if self._latest_sample is None:
            return self.poll_input()
        return self._latest_sample

    def handle_trial_control(self, control: Mapping[str, Any]) -> None:
        """Track trial state used only to interpret control-key requests."""
        kind = control.get("control_kind")
        if kind == "episode_start":
            self._episode_active = True
            self._start_pending = False
        elif kind == "episode_end":
            self._episode_active = False
            self._end_pending = False
        elif kind == "session_end":
            self._episode_active = False
            self._start_pending = False
            self._end_pending = False
            self._stop_pending = False

    def consume_trial_requests(self) -> list[dict[str, Any]]:
        """Return newly generated trial requests exactly once."""
        requests = list(self._trial_requests)
        self._trial_requests.clear()
        return requests

    def set_feedback_sink(
        self,
        sink: Callable[[Mapping[str, Any] | None, Mapping[str, Any] | None], None]
        | None,
    ) -> None:
        """Install or remove the process-local feedback presentation hook."""
        self._feedback_sink = sink

    def send_feedback(
        self,
        body_state: Mapping[str, Any] | None = None,
        camera_frame: Mapping[str, Any] | None = None,
    ) -> None:
        self.last_feedback = {"body_state": body_state, "camera_frame": camera_frame}
        if self._feedback_sink is not None:
            self._feedback_sink(body_state, camera_frame)

    def status_text(self) -> str:
        return self.runtime.status_text()


def keyboard_teleoperator_producer(
    teleoperator: KeyboardTeleoperator,
    arm_ids: tuple[str, ...] | list[str],
    *,
    dataflow_id: str,
    session_clock_id: str,
    sample_decorator: SampleDecorator | None = None,
) -> ParticipantPoseProducer:
    """Wire a keyboard teleoperator directly into the participant pose contract."""
    assembler = ParticipantPoseAssembler(
        teleoperator.participant_id,
        arm_ids,
        dataflow_id=dataflow_id,
        producer=f"teleop/keyboard/{teleoperator.participant_id}",
        input_kind="teleoperator",
        session_clock_id=session_clock_id,
        sample_decorator=sample_decorator,
    )
    return ParticipantPoseProducer(
        assembler,
        teleoperator.read,
        on_control=teleoperator.handle_trial_control,
    )
