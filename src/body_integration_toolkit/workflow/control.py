"""Distributed execution shell around the shared ControlEpisode implementation."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import asdict
from time import monotonic_ns
from typing import Any

from ..capture import capture_manifest, configured_capture_every
from ..contracts import BodyBackend
from ..controllers.base import Controller
from ..controllers.weighted_fusion import Decision, WeightedFusion
from ..provenance import controller_identity
from ..recording import SessionError
from ..runtime import ControlEpisode, raise_if_control_fault
from ..scenario import Experiment
from ..trials import (
    TRIAL_BOUNDARY,
    episode_end_record,
    episode_summary,
    session_end_record,
)
from .messages import same_scalar
from .trial import is_canonical_replay_trial_source

FUSION_CANDIDATE_MESSAGE = "fusion_candidate"
CONTROL_MANIFEST_MESSAGE = "control_manifest"
SESSION_RECORD_MESSAGE = "session_record"
WORKFLOW_SHUTDOWN_RECORD = "workflow_shutdown"


class WorkflowControlRunner:
    """Apply experiment-supplied frames with the shared control episode state machine.

    The runner owns no input generation. It consumes the aligned frame produced by
    the replaceable alignment boundary, emits every decision before command submission,
    and delegates all body operations to the supplied backend facade. That facade may
    be local in tests or a request/reply transport in the standard dora workflow.
    """

    def __init__(
        self,
        ex: Experiment,
        episodes: list[dict],
        body: BodyBackend,
        *,
        emit_manifest: Callable[[dict[str, Any]], None],
        emit_record: Callable[[dict[str, Any]], None],
        emit_decision: Callable[[dict[str, Any], str, Decision], None],
        controller_type: type[Controller] = WeightedFusion,
        mode: str | None = None,
        capture_every: int | None = None,
        clock_id: str | None = None,
        clock_epoch: int = 0,
    ) -> None:
        self.ex = ex
        self.episodes = episodes
        self.body = body
        self.control = dict(ex.control_parameters)
        if mode is not None:
            self.control["mode"] = mode
        self.controller_type = controller_type
        self.clock_id = ex.session_clock_id if clock_id is None else clock_id
        self.clock_epoch = clock_epoch
        self.capture_every = configured_capture_every(ex.config, capture_every)
        self._emit_manifest = emit_manifest
        self._emit_record = emit_record
        self._emit_decision = emit_decision
        self._episode_index = -1
        self._episode: dict | None = None
        self._trial: ControlEpisode | None = None
        self._tick = 0
        self._summaries: list[dict] = []
        self.finished = False

    def _observe_decision(self, frame: dict, arm: str, decision: Decision) -> None:
        self._emit_decision(frame, arm, decision)
        note = getattr(self.body, "note_decision", None)
        if callable(note):
            note(arm, decision)

    def _initial_hand_fields(self) -> dict[str, Any]:
        observer = getattr(self.body, "observe_hands", None)
        if not callable(observer):
            return {}
        states = {arm: asdict(state) for arm, state in observer().items()}
        return {"initial_hands": states} if states else {}

    def start(self) -> None:
        """Publish the dynamic backend and controller evidence needed by the recorder."""
        description = {}
        describe = getattr(self.body, "describe", None)
        if callable(describe):
            description = describe()
        initial_state = {
            arm: asdict(state) for arm, state in self.body.observe().items()
        }
        capabilities = description.get("capabilities") or asdict(
            self.body.capabilities()
        )
        self._emit_manifest(
            {
                "message_type": CONTROL_MANIFEST_MESSAGE,
                "schema_version": 1,
                "experiment_id": self.ex.config["id"],
                "backend_capabilities": capabilities,
                "initial_state": initial_state,
                **self._initial_hand_fields(),
                "camera_calibration": description.get("camera_calibration", {}),
                "lifecycle_contract": [
                    "connect",
                    "prepare",
                    "record",
                    "enable",
                    "hold_on_fault",
                    "explicit_prepare",
                    "stop",
                    "disconnect",
                ],
                "fusion_controller": controller_identity(self.controller_type),
                "control": self.control,
                "camera_capture": capture_manifest(
                    self.capture_every, snapshot_key=None
                ),
                "trial_boundary": dict(TRIAL_BOUNDARY),
                "clock_id": self.clock_id,
                "clock_epoch": self.clock_epoch,
            }
        )
        self.body.enable()

    def _begin_episode(self, frame: dict) -> None:
        self._episode_index += 1
        if self._episode_index >= len(self.episodes):
            raise SessionError("Unexpected extra episode_start")
        expected = self.episodes[self._episode_index]
        if frame.get("episode_id") != expected["id"]:
            raise SessionError(
                f"Expected episode {expected['id']}, received {frame.get('episode_id')}"
            )
        self._episode = expected
        self._trial = ControlEpisode(
            self.ex,
            self.control,
            self.controller_type,
            clock_id=self.clock_id,
            clock_epoch=self.clock_epoch,
            decision_observer=self._observe_decision,
        )
        self._tick = 0
        self._emit_record(
            {
                "type": "episode_start",
                "episode_id": expected["id"],
                "task": frame.get("task", expected.get("task", expected["id"])),
                **(
                    {"start_request": frame["start_request"]}
                    if "start_request" in frame
                    else {}
                ),
                "metadata": {
                    **expected.get("metadata", {}),
                    **frame.get("metadata", {}),
                },
                "initial_state": {
                    arm: asdict(state) for arm, state in self.body.observe().items()
                },
                **self._initial_hand_fields(),
                **(
                    {"trial_source": copy.deepcopy(frame["trial_source"])}
                    if "trial_source" in frame
                    else {}
                ),
            }
        )

    def _capture(self, frame: dict) -> dict:
        if self.capture_every is None or frame["tick"] % self.capture_every != 0:
            return frame
        capture = getattr(self.body, "capture", None)
        if not callable(capture):
            return frame
        start = monotonic_ns()
        response = capture(
            episode_id=frame["episode_id"],
            tick=frame["tick"],
            time_ns=frame["time_ns"],
            decision_ns=frame["decision_ns"],
            clock_id=self.clock_id,
        )
        refs = response.get("camera_frames") or {}
        if not refs:
            return frame
        if "head_center" not in refs:
            raise ValueError("The standard capture set needs head_center")
        return {
            **frame,
            "camera_frames": refs,
            "head_image": refs["head_center"],
            "host_capture_interval_ns": [start, monotonic_ns()],
        }

    def _step(self, frame: dict) -> None:
        if self._trial is None or self._episode is None:
            raise SessionError("Tick arrived before episode_start")
        if frame.get("episode_id") != self._episode["id"] or not same_scalar(
            frame.get("tick"), self._tick
        ):
            raise SessionError(
                f"Missing or out-of-order tick in {self._episode['id']}: {self._tick}"
            )
        record = self._trial.step(self._capture(frame), self.body)
        self._emit_record(record)
        raise_if_control_fault(record)
        self._tick += 1

    def _end_episode(self, frame: dict) -> None:
        if self._trial is None or self._episode is None:
            raise SessionError("episode_end arrived before episode_start")
        if frame.get("episode_id") != self._episode["id"]:
            raise SessionError("episode_end correlation mismatch")
        expected = self.ex.config.get("ticks_per_episode")
        if (
            expected is not None
            and self.ex.input_source == "synthetic"
            and not is_canonical_replay_trial_source(frame.get("trial_source"))
            and self._tick != expected
        ):
            raise SessionError(
                f"Expected {expected} ticks in {self._episode['id']}, received {self._tick}"
            )
        base = {"type": "episode_end", "episode_id": self._episode["id"]}
        if "trial_source" in frame:
            base["trial_source"] = copy.deepcopy(frame["trial_source"])
        if "operator_requests" in frame:
            base["operator_requests"] = frame["operator_requests"]
        if "metadata" in frame:
            base["metadata"] = frame["metadata"]
        trial_status = frame.get("trial_status", "completed")
        end_reason = frame.get("end_reason", "input_end")
        self._emit_record(
            episode_end_record(
                base,
                self._trial.outcome(),
                trial_status=trial_status,
                end_reason=end_reason,
                ticks=self._tick,
            )
        )
        self._summaries.append(
            episode_summary(
                self._episode["id"],
                trial_status=trial_status,
                end_reason=end_reason,
                ticks=self._tick,
                commands=self._trial.commands,
                rejected=self._trial.rejected,
            )
        )
        self._trial = None
        self._episode = None

    def _end_session(self, frame: dict) -> None:
        if self._episode is not None or self._trial is not None:
            raise SessionError("session_end arrived inside an open episode")
        status = frame.get("session_status", "complete")
        if status != "stopped" and len(self._summaries) != len(self.episodes):
            raise SessionError("Missing planned episode before session_end")
        reason = frame.get("end_reason", "input_end")
        missing = [
            episode_summary(
                episode["id"],
                trial_status="not_started",
                end_reason=reason,
                ticks=0,
            )
            for episode in self.episodes[len(self._summaries) :]
        ]
        record = session_end_record(
            [*self._summaries, *missing],
            session_status=status,
            end_reason=reason,
        )
        if "operator_requests" in frame:
            record["operator_requests"] = frame["operator_requests"]
        if "trial_source" in frame:
            record["trial_source"] = copy.deepcopy(frame["trial_source"])
        self._emit_record(record)
        self.finished = True

    def handle(self, frame: dict) -> None:
        kind = frame.get("type")
        if kind == "episode_start":
            self._begin_episode(frame)
        elif kind == "tick":
            self._step(frame)
        elif kind == "episode_end":
            self._end_episode(frame)
        elif kind == "session_end":
            self._end_session(frame)
        else:
            raise SessionError(f"Unsupported workflow frame type {kind!r}")
