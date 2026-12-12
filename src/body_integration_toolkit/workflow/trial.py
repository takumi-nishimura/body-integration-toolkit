"""Experiment-owned trial control scaffolds and interactive progression."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..scenario import Experiment, episode_tick_frames
from ..transport import is_field_dict
from .messages import WORKFLOW_SCHEMA_VERSION, same_scalar

CONTROL_MESSAGE = "trial_control"
TRIAL_REQUEST_MESSAGE = "trial_request"


def is_canonical_replay_trial_source(value: object) -> bool:
    """Return whether trial-control evidence claims one sealed replay source."""
    return (
        is_field_dict(value)
        and value.get("kind") == "canonical_replay"
        and isinstance(value.get("source_session_id"), str)
        and bool(value["source_session_id"])
    )


def iter_trial_control_messages(
    ex: Experiment, episodes: list[dict], *, dataflow_id: str
) -> Iterator[dict[str, Any]]:
    """Yield the finite trial stream owned by the experiment node.

    Tick weights and boundaries come only from the experiment configuration. The
    messages intentionally contain no pose values; independent input producers fill
    those values downstream. Each message is constructed only when the consumer
    advances the stream so long trials do not allocate their full plan upfront.
    """
    sequence = 0
    start_ns = 0

    def base(kind: str, episode_id: str = "") -> dict[str, Any]:
        nonlocal sequence
        payload = {
            "message_type": CONTROL_MESSAGE,
            "schema_version": 1,
            "dataflow_id": dataflow_id,
            "producer": "experiment",
            "control_sequence": sequence,
            "control_kind": kind,
            "episode_id": episode_id,
            "trial_source": {"kind": "live_experiment"},
        }
        sequence += 1
        return payload

    for episode in episodes:
        episode_id = episode["id"]
        start = base("episode_start", episode_id)
        start.update(
            task=episode.get("task", episode_id),
            metadata=episode.get("metadata", {}),
        )
        yield start
        for frame in episode_tick_frames(ex, episode, start_ns):
            tick = base("tick", episode_id)
            tick.update(
                tick=frame["tick"],
                time_ns=frame["time_ns"],
                decision_ns=frame["decision_ns"],
                period_ns=ex.config["period_ns"],
                events=frame["events"],
                weights=frame["weights"],
                active_targets=list(frame["active_targets"]),
                participants=list(frame["participants"]),
            )
            yield tick
        yield base("episode_end", episode_id)
        start_ns += ex.config["ticks_per_episode"] * ex.config["period_ns"]
    yield base("session_end")


def trial_control_messages(
    ex: Experiment, episodes: list[dict], *, dataflow_id: str
) -> list[dict[str, Any]]:
    """Materialize the finite trial stream for existing in-process callers."""
    return list(iter_trial_control_messages(ex, episodes, dataflow_id=dataflow_id))


class LiveTrialDriver:
    """Experiment-owned interactive trial boundaries for one keyboard operator.

    The driver deliberately emits only experiment controls. Pose integration stays in
    the input producer, while fusion, HOLD and rearm execution stay in ControlEpisode.
    """

    def __init__(
        self, ex: Experiment, episodes: list[dict], *, dataflow_id: str
    ) -> None:
        self.ex = ex
        self.episodes = episodes
        self.dataflow_id = dataflow_id
        self.period_ns = ex.config["period_ns"]
        self.keyboard_operators = {
            who
            for who in ex.config["participants"]
            if ex.participant_assignment(ex.config, who)[0] == "teleoperator"
            and ex.participant_assignment(ex.config, who)[1].get("type") == "keyboard"
        }
        self._sequence = 0
        self._episode_index = -1
        self._episode_tick = 0
        self._session_tick = 0
        self._active = False
        self._start_request: dict[str, Any] | None = None
        self._end_request: dict[str, Any] | None = None
        self._stop_request: dict[str, Any] | None = None
        self._pending_rearms: list[dict[str, Any]] = []
        self._episode_requests: list[dict[str, Any]] = []
        self._latest_request: dict[str, tuple[int, int, int]] = {}
        self._complete_after_end = False
        self.finished = False

    def _base(self, kind: str, episode_id: str = "") -> dict[str, Any]:
        payload = {
            "message_type": CONTROL_MESSAGE,
            "schema_version": 1,
            "dataflow_id": self.dataflow_id,
            "producer": "experiment",
            "control_sequence": self._sequence,
            "control_kind": kind,
            "episode_id": episode_id,
            "trial_source": {"kind": "live_experiment"},
        }
        self._sequence += 1
        return payload

    @staticmethod
    def _evidence(request: dict[str, Any]) -> dict[str, Any]:
        return {
            key: request[key]
            for key in (
                "producer",
                "operator_id",
                "request_sequence",
                "request_kind",
                "source_epoch",
                "input_sequence",
                "client_time_ns",
                "client_clock_id",
                "key_event",
                "key_events",
                "input_origin",
            )
            if key in request
        }

    def accept_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Validate and queue one explicit operator trial request."""
        operator = request.get("operator_id")
        kind = request.get("request_kind")
        sequence = request.get("request_sequence")

        def result(accepted: bool, reason: str) -> dict[str, Any]:
            return {
                "accepted": accepted,
                "reason": reason,
                "operator_id": operator,
                "request_kind": kind,
                "request_sequence": sequence,
            }

        if request.get("message_type") != TRIAL_REQUEST_MESSAGE:
            return result(False, "wrong_message_type")
        if not same_scalar(request.get("schema_version"), WORKFLOW_SCHEMA_VERSION):
            return result(False, "unsupported_schema")
        if request.get("dataflow_id") != self.dataflow_id:
            return result(False, "foreign_dataflow")
        if not isinstance(operator, str) or operator not in self.keyboard_operators:
            return result(False, "unknown_operator")
        keys = {
            "trial_start": ("N",),
            "trial_end": ("N",),
            "session_stop": ("ESCAPE", "CLOSE"),
            "rearm": ("ENTER",),
        }
        if not isinstance(kind, str) or kind not in keys:
            return result(False, "unknown_request_kind")
        if type(sequence) is not int or sequence < 0:
            return result(False, "invalid_request_sequence")
        epoch = request.get("source_epoch")
        input_sequence = request.get("input_sequence")
        client_time = request.get("client_time_ns")
        edge = request.get("key_event")
        if (
            not isinstance(request.get("producer"), str)
            or not request["producer"]
            or not isinstance(request.get("client_clock_id"), str)
            or not request["client_clock_id"]
            or type(epoch) is not int
            or epoch < 0
            or type(input_sequence) is not int
            or input_sequence < 0
            or type(client_time) is not int
            or client_time < 0
            or not isinstance(edge, dict)
            or edge.get("pressed") is not True
            or edge.get("key") not in keys[kind]
            or edge.get("client_time_ns") != client_time
        ):
            return result(False, "invalid_request_evidence")
        latest = self._latest_request.get(operator)
        if latest is not None:
            last_epoch, last_request, last_input = latest
            if epoch < last_epoch:
                return result(False, "stale_request_epoch")
            if epoch == last_epoch and (
                sequence <= last_request or input_sequence < last_input
            ):
                return result(False, "stale_request_sequence")
        self._latest_request[operator] = (epoch, sequence, input_sequence)
        if self.finished:
            return result(False, "session_finished")

        if kind == "trial_start":
            if self._stop_request is not None:
                return result(False, "session_stop_requested")
            if self._active or self._start_request is not None:
                return result(False, "trial_already_active")
            if self._episode_index + 1 >= len(self.episodes):
                return result(False, "no_remaining_episode")
            self._start_request = request
            return result(True, "")
        if kind == "trial_end":
            if not self._active or self._end_request is not None:
                return result(False, "no_active_trial")
            self._end_request = request
            self._episode_requests.append(self._evidence(request))
            return result(True, "")
        if kind == "session_stop":
            if self._stop_request is not None:
                return result(False, "duplicate_session_stop")
            self._stop_request = request
            if self._active:
                self._episode_requests.append(self._evidence(request))
            return result(True, "")
        if not self._active:
            return result(False, "no_active_trial")
        if self._pending_rearms:
            return result(False, "rearm_already_pending")
        self._pending_rearms.append(request)
        self._episode_requests.append(self._evidence(request))
        return result(True, "")

    def _session_end(self) -> dict[str, Any]:
        if self._stop_request is not None:
            key = (self._stop_request.get("key_event") or {}).get("key")
            reason = "window_close" if key == "CLOSE" else "operator_stop"
            control = self._base("session_end")
            control.update(
                session_status="stopped",
                end_reason=reason,
                operator_requests=[self._evidence(self._stop_request)],
            )
        else:
            control = self._base("session_end")
            control.update(
                session_status="complete",
                end_reason="all_episodes_completed",
            )
        self.finished = True
        return control

    def _episode_end(self) -> dict[str, Any]:
        episode = self.episodes[self._episode_index]
        final = self._episode_index + 1 == len(self.episodes)
        requests = list(self._episode_requests)
        control = self._base("episode_end", episode["id"])
        if self._stop_request is not None:
            key = (self._stop_request.get("key_event") or {}).get("key")
            status = "stopped"
            reason = "window_close" if key == "CLOSE" else "operator_stop"
        elif self._end_request is not None:
            status = "completed"
            reason = "operator_finish" if final else "operator_next"
        else:
            status = "completed"
            reason = "tick_limit"
        control.update(
            trial_status=status,
            end_reason=reason,
            operator_requests=requests,
        )
        self._active = False
        self._end_request = None
        self._pending_rearms.clear()
        self._episode_requests.clear()
        self._complete_after_end = final or self._stop_request is not None
        return control

    def _episode_start(self) -> dict[str, Any]:
        self._episode_index += 1
        episode = self.episodes[self._episode_index]
        request = self._start_request
        assert request is not None
        control = self._base("episode_start", episode["id"])
        control.update(
            task=episode.get("task", episode["id"]),
            metadata=episode.get("metadata", {}),
            start_request=self._evidence(request),
        )
        self._episode_tick = 0
        self._active = True
        self._episode_requests = [self._evidence(request)]
        self._start_request = None
        return control

    def _tick(self) -> dict[str, Any]:
        episode = self.episodes[self._episode_index]
        tick = self._episode_tick
        time_ns = self._session_tick * self.period_ns
        events = []
        for request in self._pending_rearms:
            events.append(
                {
                    "kind": "rearm",
                    "targets": list(self.ex.arm_ids),
                    "target_selection": "held",
                    "reason": "operator_rearm",
                    "operator": request.get("operator_id"),
                    "request": self._evidence(request),
                }
            )
        self._pending_rearms.clear()
        control = self._base("tick", episode["id"])
        control.update(
            tick=tick,
            time_ns=time_ns,
            decision_ns=time_ns,
            period_ns=self.period_ns,
            events=events,
            weights=self.ex.target_weights(episode),
            active_targets=tuple(episode.get("active_targets", self.ex.arm_ids)),
            participants=tuple(episode["weights"]),
        )
        self._episode_tick += 1
        self._session_tick += 1
        return control

    @property
    def active(self) -> bool:
        return self._active

    def next_control(self, *, tick_due: bool = True) -> dict[str, Any] | None:
        """Return the next boundary or tick; ticks are paced by the dora node."""
        if self.finished:
            return None
        if self._active:
            limit = self.ex.config.get("ticks_per_episode")
            if (
                self._stop_request is not None
                or self._end_request is not None
                or limit is not None
                and self._episode_tick >= limit
            ):
                return self._episode_end()
            return self._tick() if tick_due else None
        if self._stop_request is not None:
            return self._session_end()
        if self._complete_after_end:
            self._complete_after_end = False
            return self._session_end()
        if self._start_request is not None:
            return self._episode_start()
        return None
