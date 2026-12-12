"""Correlation and retargeting across independent operator input nodes."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from ..scenario import Experiment, retarget
from .messages import (
    WorkflowMessageError,
    require_control_sequence,
    require_envelope,
    same_scalar,
    tick_key,
)
from ..sources.pose_envelope import validate_participant_pose
from .trial import is_canonical_replay_trial_source

ALIGNED_INPUT_MESSAGE = "aligned_input"


@dataclass(frozen=True)
class AlignmentResult:
    """One completed frame paired with the trial control that caused it."""

    frame: dict[str, Any]
    control: dict[str, Any]


def _control_provenance(control: dict[str, Any]) -> dict[str, Any]:
    if "trial_source" not in control:
        return {}
    return {"trial_source": copy.deepcopy(control["trial_source"])}


def require_aligned_frame(payload: dict[str, Any], dataflow_id: str) -> dict[str, Any]:
    """Validate duplicated aligned-input correlation and return its inner frame."""
    require_envelope(payload, ALIGNED_INPUT_MESSAGE, dataflow_id)
    frame = payload.get("frame")
    if not isinstance(frame, dict):
        raise WorkflowMessageError("aligned input frame must be an object")
    mismatches = []
    if payload.get("control_kind") != frame.get("type"):
        mismatches.append(
            f"control_kind/type {payload.get('control_kind')!r} "
            f"!= {frame.get('type')!r}"
        )
    if payload.get("episode_id", "") != frame.get("episode_id", ""):
        mismatches.append(
            f"episode_id {payload.get('episode_id', '')!r} "
            f"!= {frame.get('episode_id', '')!r}"
        )
    if not same_scalar(payload.get("tick"), frame.get("tick")):
        mismatches.append(f"tick {payload.get('tick')!r} != {frame.get('tick')!r}")
    if mismatches:
        raise WorkflowMessageError(
            "aligned input envelope/frame mismatch: " + ", ".join(mismatches)
        )
    return frame


class WorkflowAligner:
    """Join one experiment tick with the required operator pose messages.

    The experiment paces one control message at a time, but dora may deliver the
    tick and its input messages to this node in either order. Inputs are therefore
    keyed explicitly. Only the current expected tick may be pending, so replayed,
    future or foreign evidence is rejected without retaining completed ticks.
    """

    def __init__(self, ex: Experiment, *, dataflow_id: str) -> None:
        self.ex = ex
        self.dataflow_id = dataflow_id
        self._context = ex.frame_context()
        self._pending_control: dict[str, Any] | None = None
        self._pending_poses: dict[str, dict[str, Any]] = {}
        self._open_episode: str | None = None
        self._next_tick = 0
        self._started_episodes: set[str] = set()
        self._session_ended = False
        self._last_control_sequence: int | None = None
        self._open_episode_replay = False

    @staticmethod
    def _control_episode_id(control: dict[str, Any]) -> str:
        episode_id = control.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise WorkflowMessageError("trial control needs a nonempty episode_id")
        return episode_id

    def _check_control_sequence(self, sequence: int) -> None:
        if (
            self._last_control_sequence is not None
            and sequence <= self._last_control_sequence
        ):
            raise WorkflowMessageError(
                "replayed or out-of-order trial control sequence "
                f"{sequence} after {self._last_control_sequence}"
            )

    def _accept_control_sequence(self, sequence: int) -> None:
        self._check_control_sequence(sequence)
        self._last_control_sequence = sequence

    def _configured_episode(self, episode_id: str) -> dict:
        for episode in self.ex.episodes:
            if episode["id"] == episode_id:
                return episode
        raise WorkflowMessageError(f"unknown episode {episode_id!r} in trial control")

    def accept_control(self, control: dict[str, Any]) -> AlignmentResult | None:
        sequence = require_control_sequence(control)
        kind = control.get("control_kind")
        if kind == "episode_start":
            if self._session_ended:
                raise WorkflowMessageError("episode started after session end")
            if self._open_episode is not None:
                raise WorkflowMessageError(
                    "episode started before the previous episode ended"
                )
            if self._pending_control is not None or self._pending_poses:
                raise WorkflowMessageError("episode started before inputs completed")
            episode_id = self._control_episode_id(control)
            self._configured_episode(episode_id)
            if episode_id in self._started_episodes:
                raise WorkflowMessageError(f"replayed episode start for {episode_id!r}")
            self._accept_control_sequence(sequence)
            self._context = self.ex.frame_context()
            self._open_episode = episode_id
            self._next_tick = 0
            self._started_episodes.add(episode_id)
            self._open_episode_replay = is_canonical_replay_trial_source(
                control.get("trial_source")
            )
            frame = {
                "type": "episode_start",
                "episode_id": episode_id,
                "task": control.get("task", episode_id),
                "metadata": control.get("metadata", {}),
                **(
                    {"start_request": control["start_request"]}
                    if "start_request" in control
                    else {}
                ),
                **_control_provenance(control),
            }
            return AlignmentResult(frame, control)
        if kind == "episode_end":
            episode_id = self._control_episode_id(control)
            if self._session_ended:
                raise WorkflowMessageError("episode ended after session end")
            if self._open_episode is None:
                raise WorkflowMessageError("episode end arrived outside an episode")
            if episode_id != self._open_episode:
                raise WorkflowMessageError(
                    f"wrong episode end {episode_id!r}; expected {self._open_episode!r}"
                )
            if self._pending_control is not None or self._pending_poses:
                raise WorkflowMessageError("episode ended before inputs completed")
            tick_count = self.ex.config.get("ticks_per_episode")
            if (
                self.ex.input_source == "synthetic"
                and not self._open_episode_replay
                and self._next_tick != tick_count
            ):
                raise WorkflowMessageError(
                    f"out-of-order episode end for {episode_id!r} after "
                    f"{self._next_tick} of {tick_count} ticks"
                )
            self._accept_control_sequence(sequence)
            self._open_episode = None
            self._next_tick = 0
            frame = {
                "type": "episode_end",
                "episode_id": control["episode_id"],
                **_control_provenance(control),
            }
            self._open_episode_replay = False
            for field in (
                "trial_status",
                "end_reason",
                "operator_requests",
                "metadata",
            ):
                if field in control:
                    frame[field] = control[field]
            return AlignmentResult(frame, control)
        if kind == "session_end":
            if self._session_ended:
                raise WorkflowMessageError("duplicate session end")
            if self._open_episode is not None:
                raise WorkflowMessageError("session ended before episode completed")
            if self._pending_control is not None or self._pending_poses:
                raise WorkflowMessageError("session ended before inputs completed")
            if not self._started_episodes and (
                self.ex.input_source == "synthetic"
                or control.get("session_status") != "stopped"
            ):
                raise WorkflowMessageError(
                    "out-of-order session end before any episode"
                )
            self._accept_control_sequence(sequence)
            self._session_ended = True
            frame = {"type": "session_end", **_control_provenance(control)}
            for field in ("session_status", "end_reason", "operator_requests"):
                if field in control:
                    frame[field] = control[field]
            return AlignmentResult(frame, control)
        if kind != "tick":
            raise WorkflowMessageError(f"unknown trial control kind {kind!r}")
        if self._session_ended:
            raise WorkflowMessageError("tick arrived after session end")
        if self._open_episode is None:
            raise WorkflowMessageError("tick arrived outside an episode")
        key = tick_key(control)
        episode_id, tick = key
        if episode_id != self._open_episode:
            raise WorkflowMessageError(
                f"wrong episode for trial control {key}; expected {self._open_episode!r}"
            )
        if tick != self._next_tick:
            relation = (
                "replayed or duplicate"
                if tick < self._next_tick
                else "out-of-order future"
            )
            raise WorkflowMessageError(
                f"{relation} trial control for {key}; expected "
                f"{(self._open_episode, self._next_tick)}"
            )
        if self._pending_control is not None:
            raise WorkflowMessageError(f"duplicate trial control for {key}")
        self._validate_pending_poses_for_control(control)
        self._accept_control_sequence(sequence)
        self._pending_control = control
        return self._try_assemble()

    def _validate_pending_poses_for_control(self, control: dict[str, Any]) -> None:
        key = tick_key(control)
        participants = tuple(control.get("participants", ()))
        for operator, pose in self._pending_poses.items():
            if pose.get("control_sequence") != control["control_sequence"]:
                raise WorkflowMessageError(f"wrong control sequence for {key}")
            if operator not in participants:
                raise WorkflowMessageError(
                    f"unexpected operator {operator!r} for {key}"
                )

    def accept_pose(self, pose: dict[str, Any]) -> AlignmentResult | None:
        validate_participant_pose(pose, self.dataflow_id)
        sequence = require_control_sequence(pose)
        key = tick_key(pose)
        operator = pose.get("participant_id")
        if not isinstance(operator, str) or not operator:
            raise WorkflowMessageError(
                "participant pose needs a nonempty participant_id"
            )
        if self._session_ended:
            raise WorkflowMessageError(
                f"operator pose for {key} arrived after session end"
            )
        if self._open_episode is None:
            raise WorkflowMessageError(
                f"operator pose for {key} arrived outside an episode"
            )
        episode_id, tick = key
        if episode_id != self._open_episode:
            raise WorkflowMessageError(
                f"wrong episode for operator pose {key}; expected {self._open_episode!r}"
            )
        if tick != self._next_tick:
            relation = (
                "replayed or duplicate"
                if tick < self._next_tick
                else "out-of-order future"
            )
            raise WorkflowMessageError(
                f"operator pose for {key} does not match the expected tick "
                f"{(self._open_episode, self._next_tick)}: {relation} evidence"
            )
        if operator in self._pending_poses:
            raise WorkflowMessageError(
                f"duplicate operator pose for {operator} at {key}"
            )
        if operator not in self.ex.input_profiles:
            raise WorkflowMessageError(f"unexpected operator {operator!r} for {key}")
        if self._pending_control is not None:
            control = self._pending_control
            if sequence != control["control_sequence"]:
                raise WorkflowMessageError(f"wrong control sequence for {key}")
            if operator not in control.get("participants", ()):
                raise WorkflowMessageError(
                    f"unexpected operator {operator!r} for {key}"
                )
        else:
            if (
                self._last_control_sequence is not None
                and sequence <= self._last_control_sequence
            ):
                raise WorkflowMessageError(
                    f"replayed or out-of-order operator pose sequence for {key}"
                )
            if any(
                pending.get("control_sequence") != sequence
                for pending in self._pending_poses.values()
            ):
                raise WorkflowMessageError(f"wrong control sequence for {key}")
        self._validate_pose_samples(pose)
        self._pending_poses[operator] = pose
        return self._try_assemble()

    @staticmethod
    def _validate_pose_samples(pose: dict[str, Any]) -> None:
        samples = pose.get("samples")
        poses = pose.get("poses")
        if not isinstance(samples, dict) or not isinstance(poses, dict):
            raise WorkflowMessageError(
                "operator pose needs per-target samples and poses"
            )
        for arm, sample in samples.items():
            if arm not in poses:
                raise WorkflowMessageError(f"missing pose convenience value for {arm}")
            if sample.get("operator_id") != pose.get("participant_id"):
                raise WorkflowMessageError(
                    "sample operator does not match its envelope"
                )
            if poses[arm] != sample.get("pose"):
                raise WorkflowMessageError(f"pose and sample payload differ for {arm}")

    def _try_assemble(self) -> AlignmentResult | None:
        control = self._pending_control
        poses = self._pending_poses
        if control is None or not poses:
            return None
        key = tick_key(control)
        if any(
            pose.get("control_sequence") != control["control_sequence"]
            for pose in poses.values()
        ):
            raise WorkflowMessageError(f"wrong control sequence for {key}")
        required = tuple(control.get("participants") or control.get("weights", {}))
        if any(who not in poses for who in required):
            return None
        if set(poses) != set(required):
            raise WorkflowMessageError(
                f"operator set mismatch for {key}: {sorted(poses)} != {sorted(required)}"
            )
        raw: dict[str, dict[str, Any]] = {arm: {} for arm in self.ex.arm_ids}
        input_streams: dict[str, dict[str, Any]] = {}
        input_key_events: dict[str, list[dict[str, Any]]] = {}
        for who, pose in poses.items():
            stream = dict(pose.get("input_metadata") or {})
            for field in (
                "producer",
                "input_adapter",
                "input_origin",
                "source_epoch",
                "sequence",
                "source_time_ns",
                "source_clock_id",
                "available_time_ns",
                "available_clock_id",
            ):
                if field in pose:
                    stream[field] = pose[field]
            stream["operator_id"] = who
            input_streams[who] = stream
            input_key_events[who] = list(pose.get("key_events", []))
            for arm in self.ex.arm_ids:
                if arm not in pose["samples"]:
                    raise WorkflowMessageError(
                        f"missing {arm} sample for operator {who}"
                    )
                raw[arm][who] = pose["samples"][arm]
        applied_rebases = set(self._context.applied_rebases)
        mapped = retarget(
            raw,
            self.ex.input_profiles,
            self._context,
            decision_ns=control["decision_ns"],
            time_ns=control["time_ns"],
            events=control.get("events", []),
        )
        new_rebases = sorted(set(self._context.applied_rebases) - applied_rebases)
        frame = {
            "type": "tick",
            "episode_id": control["episode_id"],
            **_control_provenance(control),
            "tick": control["tick"],
            "time_ns": control["time_ns"],
            "decision_ns": control["decision_ns"],
            "events": control.get("events", []),
            "weights": control["weights"],
            "samples": raw,
            "participant_inputs": {
                "streams": input_streams,
                "key_events": input_key_events,
            },
            "mapped_samples": mapped,
            "applied_rebases": [list(item) for item in new_rebases],
        }
        self._next_tick += 1
        self._pending_control = None
        self._pending_poses.clear()
        return AlignmentResult(frame, control)

    @staticmethod
    def envelope(
        frame: dict[str, Any], control: dict[str, Any], dataflow_id: str
    ) -> dict:
        """Wrap a boundary or assembled tick in the downstream fusion input contract."""
        payload = {
            "message_type": ALIGNED_INPUT_MESSAGE,
            "schema_version": 1,
            "dataflow_id": dataflow_id,
            "producer": "align",
            "control_sequence": control["control_sequence"],
            "control_kind": control["control_kind"],
            "episode_id": control.get("episode_id", ""),
            "frame": frame,
        }
        if "tick" in control:
            payload["tick"] = control["tick"]
            payload["time_ns"] = control["time_ns"]
            payload["decision_ns"] = control["decision_ns"]
        return payload
