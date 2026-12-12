"""Canonical replay planning and input re-emission for sealed sessions."""

from __future__ import annotations

import copy
import hashlib
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..provenance import (
    DataflowCapture,
    workflow_node_content_digests,
    workflow_node_content_identities,
)
from ..recording import SessionError, read_session
from ..scenario import Experiment
from ..sources.pose_envelope import build_participant_pose
from ..transport import is_field_dict
from .trial import CONTROL_MESSAGE

CANONICAL_REPLAY_INPUT_ADAPTER = "recorded_canonical_input"
CANONICAL_REPLAY_INPUT_FORMAT = "canonical-replay-input/1"
CANONICAL_REPLAY_EVIDENCE_FORMAT = "canonical-replay-evidence/1"
CANONICAL_REPLAY_PROVENANCE_FORMAT = "canonical-replay-provenance/2"
CANONICAL_REPLAY_DECLARATION_KIND = "canonical_input_replay_declaration"
CANONICAL_REPLAY_PACING = "fusion_control_receipt_backpressure"


def resolve_replay_session(root: Path, raw: str | None) -> Path:
    """Resolve BIT_REPLAY_SESSION with the same root rule as BIT_CONFIG."""
    if not raw:
        raise ValueError("BIT_REPLAY_SESSION must name a sealed source session")
    return (Path(root) / raw).resolve()


class CanonicalReplayError(SessionError):
    """A verified session cannot be interpreted as one canonical replay plan."""


@dataclass(frozen=True)
class ReplayEpisode:
    """The recorded control structure of one episode, excluding control outcomes."""

    episode_id: str
    start: dict[str, Any]
    ticks: tuple[dict[str, Any], ...]
    end: dict[str, Any]


def _type(value: object) -> str:
    return value if isinstance(value, str) else ""


class CanonicalReplayPlan:
    """Index a sealed session as deterministic trial control plus canonical input.

    The plan intentionally excludes annotations and control outcomes. Those values
    remain in the source log, but neither is part of the experiment-owned control
    scaffold or the canonical operator input contract.
    """

    def __init__(self, path: Path, manifest: dict[str, Any], records: list[dict]):
        self.path = Path(path)
        self.manifest = manifest
        self.source_session_id = manifest.get("session_id")
        if not isinstance(self.source_session_id, str) or not self.source_session_id:
            raise CanonicalReplayError("canonical replay source needs a session_id")
        self.episodes: tuple[ReplayEpisode, ...] = ()
        self.session_end: dict[str, Any] = {}
        self._ticks: dict[tuple[str, int], dict[str, Any]] = {}
        self._parse(records)

    @classmethod
    def load(cls, path: Path) -> CanonicalReplayPlan:
        """Read and verify a sealed session before constructing its replay plan."""
        manifest, records = read_session(Path(path))
        return cls(Path(path), manifest, records)

    def _parse(self, records: list[dict]) -> None:
        episodes: list[ReplayEpisode] = []
        ticks: dict[tuple[str, int], dict[str, Any]] = {}
        seen: set[str] = set()
        active_id = ""
        active_start: dict[str, Any] | None = None
        active_ticks: list[dict[str, Any]] = []
        session_end: dict[str, Any] | None = None

        for record in records:
            kind = record.get("type")
            if kind == "workflow_shutdown":
                if session_end is None:
                    raise CanonicalReplayError("workflow_shutdown precedes session_end")
                continue
            if session_end is not None:
                raise CanonicalReplayError(f"{kind} record follows session_end")
            if kind == "episode_start":
                episode_id = _type(record.get("episode_id"))
                if not episode_id or active_start is not None or episode_id in seen:
                    raise CanonicalReplayError(
                        f"invalid episode_start in replay source: {episode_id!r}"
                    )
                active_id = episode_id
                active_start = record
                active_ticks = []
                continue
            if kind in {"tick", "annotation", "episode_end"}:
                episode_id = _type(record.get("episode_id"))
                if active_start is None or episode_id != active_id:
                    raise CanonicalReplayError(f"{kind} outside its episode")
                if kind == "annotation":
                    continue
                if kind == "tick":
                    tick = record.get("tick")
                    if type(tick) is not int or tick < 0:
                        raise CanonicalReplayError(
                            f"invalid tick number in {active_id}: {tick!r}"
                        )
                    if tick != len(active_ticks):
                        raise CanonicalReplayError(
                            f"canonical replay cannot fabricate missing tick "
                            f"{len(active_ticks)} in {active_id}; found {tick}"
                        )
                    for field in ("time_ns", "decision_ns"):
                        if type(record.get(field)) is not int:
                            raise CanonicalReplayError(
                                f"tick {(active_id, tick)} lacks integer {field}"
                            )
                    if not isinstance(record.get("raw_inputs"), dict):
                        raise CanonicalReplayError(
                            f"tick {(active_id, tick)} lacks canonical raw_inputs"
                        )
                    active_ticks.append(record)
                    ticks[(active_id, tick)] = record
                    continue
                episodes.append(
                    ReplayEpisode(
                        active_id,
                        active_start,
                        tuple(active_ticks),
                        record,
                    )
                )
                seen.add(active_id)
                active_id = ""
                active_start = None
                active_ticks = []
                continue
            if kind == "session_end":
                if active_start is not None:
                    raise CanonicalReplayError("session_end inside an open episode")
                session_end = record
                continue
            raise CanonicalReplayError(f"unsupported session record type {kind!r}")

        if active_start is not None:
            raise CanonicalReplayError(f"unclosed replay source episode {active_id!r}")
        if session_end is None:
            raise CanonicalReplayError("canonical replay source has no session_end")
        self.episodes = tuple(episodes)
        self.session_end = session_end
        self._ticks = ticks

    def tick_record(self, episode_id: str, tick: int) -> dict[str, Any]:
        record = self._ticks.get((episode_id, tick))
        if record is None:
            raise CanonicalReplayError(
                f"no recorded canonical input tick for {(episode_id, tick)}"
            )
        return record

    def validate_experiment(
        self, ex: Experiment, selected_episodes: list[dict]
    ) -> None:
        """Reject configurations whose shared replay prerequisites visibly differ."""
        if list(self.manifest.get("arm_ids") or []) != list(ex.arm_ids):
            raise CanonicalReplayError(
                "replay arm set does not match the source session"
            )
        if self.manifest.get("period_ns") != ex.config["period_ns"]:
            raise CanonicalReplayError(
                "replay control period does not match the source session"
            )
        if self.manifest.get("clock_id") != ex.session_clock_id:
            raise CanonicalReplayError("replay session clock does not match the source")
        source_experiment = self.manifest.get("experiment")
        if not isinstance(source_experiment, dict):
            raise CanonicalReplayError("source manifest lacks experiment configuration")
        if source_experiment.get("participants") != ex.config["participants"]:
            raise CanonicalReplayError("replay input mapping does not match the source")
        if self.manifest.get("tracking") != ex.tracking:
            raise CanonicalReplayError(
                "replay tracking settings differ from the source"
            )
        if json.loads(json.dumps(self.manifest.get("body"))) != json.loads(
            json.dumps(ex.body_config)
        ):
            raise CanonicalReplayError(
                "replay body configuration differs from the source"
            )

        selected_ids = [episode["id"] for episode in selected_episodes]
        source_selected = self.manifest.get("selected_episodes")
        if source_selected is not None and selected_ids != source_selected:
            raise CanonicalReplayError(
                "BIT_EPISODE selection does not match the source session: "
                f"{selected_ids!r} != {source_selected!r}"
            )
        replay_ids = [episode.episode_id for episode in self.episodes]
        if replay_ids != selected_ids[: len(replay_ids)]:
            raise CanonicalReplayError(
                "recorded episode order is not a prefix of the selected experiment: "
                f"{replay_ids!r} vs {selected_ids!r}"
            )
        source_by_id = {
            episode.get("id"): episode
            for episode in source_experiment.get("episodes", [])
            if isinstance(episode, dict)
        }
        current_by_id = {episode["id"]: episode for episode in selected_episodes}
        for episode_id in replay_ids:
            if source_by_id.get(episode_id) != current_by_id.get(episode_id):
                raise CanonicalReplayError(
                    f"episode configuration differs from the source: {episode_id!r}"
                )

    def configured_episode(self, ex: Experiment, episode_id: str) -> dict:
        for episode in ex.episodes:
            if episode["id"] == episode_id:
                return episode
        raise CanonicalReplayError(f"unknown replay episode {episode_id!r}")

    def control_messages(
        self, ex: Experiment, *, dataflow_id: str
    ) -> list[dict[str, Any]]:
        """Materialize deterministic controls with recorded logical times verbatim."""
        sequence = 0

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
                "trial_source": {
                    "kind": "canonical_replay",
                    "source_session_id": self.source_session_id,
                },
            }
            sequence += 1
            return payload

        messages: list[dict[str, Any]] = []
        for episode in self.episodes:
            configured = self.configured_episode(ex, episode.episode_id)
            start = base("episode_start", episode.episode_id)
            start.update(
                task=episode.start.get(
                    "task", configured.get("task", episode.episode_id)
                ),
                metadata=copy.deepcopy(episode.start.get("metadata", {})),
            )
            if "start_request" in episode.start:
                start["start_request"] = copy.deepcopy(episode.start["start_request"])
            messages.append(start)

            for record in episode.ticks:
                control = base("tick", episode.episode_id)
                control.update(
                    tick=record["tick"],
                    time_ns=record["time_ns"],
                    decision_ns=record["decision_ns"],
                    period_ns=ex.config["period_ns"],
                    events=copy.deepcopy(record.get("events", [])),
                    weights=copy.deepcopy(record["weights"]),
                    active_targets=tuple(configured.get("active_targets", ex.arm_ids)),
                    participants=tuple(configured["weights"]),
                )
                messages.append(control)

            end = base("episode_end", episode.episode_id)
            for field in ("trial_status", "end_reason", "operator_requests"):
                if field in episode.end:
                    end[field] = copy.deepcopy(episode.end[field])
            messages.append(end)

        final = base("session_end")
        for field in ("session_status", "end_reason", "operator_requests"):
            if field in self.session_end:
                final[field] = copy.deepcopy(self.session_end[field])
        final.setdefault("session_status", "complete")
        final.setdefault("end_reason", "input_end")
        messages.append(final)
        return messages


def _json_copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _canonical_int(sample: dict[str, Any], field: str, key: tuple[str, int]) -> int:
    value = sample.get(field)
    if type(value) is not int or value < 0:
        raise CanonicalReplayError(
            f"canonical sample at {key} needs a nonnegative integer {field}"
        )
    return value


class RecordedInputProducer:
    """Re-emit one operator's sealed canonical samples for current trial controls."""

    def __init__(
        self,
        plan: CanonicalReplayPlan,
        ex: Experiment,
        operator_id: str,
        *,
        dataflow_id: str,
    ) -> None:
        if operator_id not in ex.input_profiles:
            raise ValueError(f"Unknown input operator {operator_id!r}")
        self.plan = plan
        self.ex = ex
        self.operator_id = operator_id
        self.dataflow_id = dataflow_id

    def _samples(self, record: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
        key = (record["episode_id"], record["tick"])
        found: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        raw_inputs = record["raw_inputs"]
        for arm in self.ex.arm_ids:
            arm_inputs = raw_inputs.get(arm)
            if not isinstance(arm_inputs, dict):
                raise CanonicalReplayError(f"tick {key} lacks the {arm} input group")
            sample = arm_inputs.get(self.operator_id)
            if sample is None:
                missing.append(arm)
                continue
            if not isinstance(sample, dict):
                raise CanonicalReplayError(
                    f"canonical sample for {self.operator_id}/{arm} at {key} "
                    "is not an object"
                )
            if sample.get("operator_id") != self.operator_id:
                raise CanonicalReplayError(
                    f"canonical sample operator mismatch at {key}/{arm}"
                )
            for field in (
                "source_epoch",
                "sequence",
                "session_time_ns",
                "available_time_ns",
            ):
                _canonical_int(sample, field, key)
            if "pose" not in sample:
                raise CanonicalReplayError(
                    f"canonical sample at {key}/{arm} lacks a pose field"
                )
            found[arm] = sample
        if not found:
            return None
        if missing:
            raise CanonicalReplayError(
                f"partial canonical input for {self.operator_id} at {key}; "
                f"missing {missing}, refusing to fabricate it"
            )
        for field in (
            "source_epoch",
            "sequence",
            "session_time_ns",
            "available_time_ns",
        ):
            values = {sample[field] for sample in found.values()}
            if len(values) != 1:
                raise CanonicalReplayError(
                    f"inconsistent canonical {field} for {self.operator_id} at {key}"
                )
        return found

    def handle_control(self, control: dict[str, Any]) -> dict[str, Any] | None:
        """Return one operator pose for a replayed tick, or nothing when absent."""
        if control.get("control_kind") != "tick":
            return None
        if self.operator_id not in control.get("participants", ()):
            return None
        episode_id = control.get("episode_id")
        tick = control.get("tick")
        if not isinstance(episode_id, str) or type(tick) is not int:
            raise CanonicalReplayError("replay input received a malformed tick control")
        key = (episode_id, tick)
        record = self.plan.tick_record(episode_id, tick)
        for field in ("time_ns", "decision_ns"):
            if control.get(field) != record.get(field):
                raise CanonicalReplayError(
                    f"replay control {field} mismatch at {key}: "
                    f"{control.get(field)!r} != {record.get(field)!r}"
                )
        samples = self._samples(record)
        if samples is None:
            return None

        participant_inputs = record.get("participant_inputs") or {}
        streams = participant_inputs.get("streams") or {}
        key_events = participant_inputs.get("key_events") or {}
        stream = streams.get(self.operator_id) or {}
        if not isinstance(stream, dict):
            raise CanonicalReplayError(f"input stream metadata at {key} is malformed")
        first = samples[self.ex.arm_ids[0]]

        def stream_value(field: str, fallback: Any) -> Any:
            value = stream.get(field)
            return _json_copy(fallback if value is None else value)

        original_adapter = stream.get("input_adapter")
        original_origin = stream.get("input_origin")
        input_origin = {
            "kind": "sealed_session",
            "format": CANONICAL_REPLAY_INPUT_FORMAT,
            "source_session_id": self.plan.source_session_id,
            "original_input_adapter": _json_copy(original_adapter),
            "original_input_origin": _json_copy(original_origin),
        }
        input_metadata = _json_copy(stream)
        input_metadata["recorded_input"] = {
            "kind": "canonical_replay",
            "source_session_id": self.plan.source_session_id,
            "source_record": {"episode_id": episode_id, "tick": tick},
            "original_input_adapter": _json_copy(original_adapter),
            "original_input_origin": _json_copy(original_origin),
        }
        copied_samples = _json_copy(samples)
        return build_participant_pose(
            dataflow_id=self.dataflow_id,
            producer=f"recorded-input/{self.operator_id}",
            control_sequence=control["control_sequence"],
            episode_id=episode_id,
            tick=tick,
            time_ns=record["time_ns"],
            decision_ns=record["decision_ns"],
            participant_id=self.operator_id,
            input_kind="source",
            input_adapter=CANONICAL_REPLAY_INPUT_ADAPTER,
            input_origin=input_origin,
            source_epoch=stream_value("source_epoch", first["source_epoch"]),
            sequence=stream_value("sequence", first["sequence"]),
            source_time_ns=stream_value(
                "source_time_ns",
                stream.get("session_time_ns", first["session_time_ns"]),
            ),
            source_clock_id=stream_value(
                "source_clock_id",
                first.get("source_clock_id", self.ex.session_clock_id),
            ),
            available_time_ns=stream_value(
                "available_time_ns",
                stream.get("session_time_ns", first["available_time_ns"]),
            ),
            available_clock_id=stream_value(
                "available_clock_id",
                first.get("available_clock_id", self.ex.session_clock_id),
            ),
            samples=copied_samples,
            key_events=_json_copy(key_events.get(self.operator_id, [])),
            input_metadata=input_metadata,
        )


class CanonicalReplayEvidenceTracker:
    """Aggregate runtime trial/input provenance without blocking the recording path."""

    _CONTROL_RECORD_TYPES = frozenset(
        ("episode_start", "tick", "episode_end", "session_end")
    )

    def __init__(self, *, declared_source_session_id: str | None = None) -> None:
        self.declared_source_session_id = declared_source_session_id
        self._control_records = 0
        self._tick_records = 0
        self._trial_observations: dict[tuple[str | None, str | None], dict] = {}
        self._missing_trial_source: list[str] = []
        self._inputs: dict[str, dict] = {}
        self._input_issues: list[str] = []
        self._missing_input_ticks = 0
        self._episode_started: set[str] = set()
        self._episode_ended: set[str] = set()
        self._episode_ticks: dict[str, int] = {}
        self._saw_session_end = False

    @staticmethod
    def _label(record: dict[str, Any]) -> str:
        kind = str(record.get("type", "record"))
        episode = record.get("episode_id")
        tick = record.get("tick")
        if isinstance(episode, str) and type(tick) is int:
            return f"{kind} {episode}/{tick}"
        if isinstance(episode, str) and episode:
            return f"{kind} {episode}"
        return kind

    @staticmethod
    def _valid_source_id(value: object) -> bool:
        return isinstance(value, str) and bool(value)

    def accept(self, record: dict[str, Any]) -> None:
        """Observe one session record in recorder order."""
        kind = record.get("type")
        if kind == "episode_start":
            episode = record.get("episode_id")
            if isinstance(episode, str):
                self._episode_started.add(episode)
                self._episode_ticks.setdefault(episode, 0)
        elif kind == "tick":
            self._tick_records += 1
            episode = record.get("episode_id")
            if isinstance(episode, str):
                self._episode_ticks[episode] = self._episode_ticks.get(episode, 0) + 1
        elif kind == "episode_end":
            episode = record.get("episode_id")
            if isinstance(episode, str):
                self._episode_ended.add(episode)
                self._episode_ticks.setdefault(episode, 0)
        elif kind == "session_end":
            self._saw_session_end = True

        if kind not in self._CONTROL_RECORD_TYPES:
            return
        self._control_records += 1
        label = self._label(record)
        source = record.get("trial_source")
        if source is None:
            self._missing_trial_source.append(label)
        elif not isinstance(source, dict):
            key = (None, None)
            entry = self._trial_observations.setdefault(
                key,
                {
                    "kind": None,
                    "source_session_id": None,
                    "records": 0,
                    "record_types": set(),
                    "invalid": True,
                },
            )
            entry["records"] += 1
            entry["record_types"].add(str(kind))
        else:
            source_kind = source.get("kind")
            source_id = source.get("source_session_id")
            key = (
                source_kind if isinstance(source_kind, str) else None,
                source_id if isinstance(source_id, str) else None,
            )
            entry = self._trial_observations.setdefault(
                key,
                {
                    "kind": key[0],
                    "source_session_id": key[1],
                    "records": 0,
                    "record_types": set(),
                    "invalid": False,
                },
            )
            entry["records"] += 1
            entry["record_types"].add(str(kind))

        if kind == "tick":
            self._accept_input_evidence(record, label)

    def _accept_input_evidence(self, record: dict[str, Any], label: str) -> None:
        participant_inputs = record.get("participant_inputs")
        streams = (
            participant_inputs.get("streams")
            if isinstance(participant_inputs, dict)
            else None
        )
        if not isinstance(streams, dict) or not streams:
            self._missing_input_ticks += 1
            self._input_issues.append(f"{label}: no consumed input stream evidence")
            return
        for operator, stream in sorted(streams.items()):
            state, source_ids, issues = self._classify_input_stream(stream)
            entry = self._inputs.setdefault(
                str(operator),
                {
                    "ticks": 0,
                    "canonical": 0,
                    "other": 0,
                    "inconsistent": 0,
                    "source_ids": set(),
                    "issues": [],
                },
            )
            entry["ticks"] += 1
            entry[
                {"canonical_replay": "canonical", "live_or_other": "other"}.get(
                    state, "inconsistent"
                )
            ] += 1
            entry["source_ids"].update(source_ids)
            for issue in issues:
                message = f"{label}/{operator}: {issue}"
                if len(entry["issues"]) < 8:
                    entry["issues"].append(message)
                if len(self._input_issues) < 32:
                    self._input_issues.append(message)

    def _classify_input_stream(self, stream: object) -> tuple[str, set[str], list[str]]:
        if not is_field_dict(stream):
            return "inconsistent", set(), ["stream evidence is not an object"]
        origin = stream.get("input_origin")
        recorded = stream.get("recorded_input")
        origin_id = (
            origin.get("source_session_id") if isinstance(origin, dict) else None
        )
        recorded_id = (
            recorded.get("source_session_id") if isinstance(recorded, dict) else None
        )
        source_ids = {
            str(value)
            for value in (origin_id, recorded_id)
            if self._valid_source_id(value)
        }
        adapter_matches = stream.get("input_adapter") == CANONICAL_REPLAY_INPUT_ADAPTER
        origin_matches = (
            isinstance(origin, dict)
            and origin.get("kind") == "sealed_session"
            and origin.get("format") == CANONICAL_REPLAY_INPUT_FORMAT
            and self._valid_source_id(origin_id)
        )
        replay_marker = (
            adapter_matches
            or origin_matches
            or isinstance(recorded, dict)
            or self._valid_source_id(origin_id)
        )
        issues: list[str] = []
        recorded_matches = False
        if recorded is not None:
            recorded_matches = (
                isinstance(recorded, dict)
                and recorded.get("kind") == "canonical_replay"
                and self._valid_source_id(recorded_id)
            )
            if not recorded_matches:
                issues.append("recorded_input evidence is malformed")
            elif recorded_id != origin_id:
                issues.append("recorded_input source session differs from input_origin")
        if adapter_matches and origin_matches and not issues:
            return "canonical_replay", {str(origin_id)}, []
        if replay_marker:
            if not adapter_matches:
                issues.append("input_adapter is not recorded_canonical_input")
            if not origin_matches:
                issues.append("input_origin is not sealed canonical replay evidence")
            return "inconsistent", source_ids, issues
        return "live_or_other", set(), issues

    @staticmethod
    def _trial_summary(observations: list[dict]) -> list[dict[str, Any]]:
        return [
            {
                "kind": item["kind"],
                "source_session_id": item["source_session_id"],
                "records": item["records"],
                "record_types": sorted(item["record_types"]),
                "invalid": item["invalid"],
            }
            for item in observations
        ]

    def finish(self) -> dict[str, Any]:
        """Return the terminal confirmation or rejection evidence."""
        observations = sorted(
            self._trial_observations.values(),
            key=lambda item: (str(item["kind"]), str(item["source_session_id"])),
        )
        invalid_observations = [item for item in observations if item["invalid"]]
        single = len(observations) == 1 and not self._missing_trial_source
        sole = observations[0] if single else None
        trial_consistent = bool(
            self._control_records
            and single
            and sole is not None
            and not invalid_observations
            and sole["kind"] is not None
        )
        trial_matches = bool(
            trial_consistent
            and sole is not None
            and sole["kind"] == "canonical_replay"
            and sole["source_session_id"] == self.declared_source_session_id
        )
        if not observations:
            trial_kind = "missing"
        elif len(observations) != 1 or self._missing_trial_source:
            trial_kind = "mixed"
        else:
            trial_kind = observations[0]["kind"] or "invalid"
        trial_source_id = (
            observations[0]["source_session_id"] if len(observations) == 1 else None
        )

        inputs: dict[str, dict[str, Any]] = {}
        inconsistent_inputs = 0
        noncanonical_inputs = 0
        mismatched_inputs = 0
        for operator, item in sorted(self._inputs.items()):
            source_ids = sorted(item["source_ids"])
            if item["inconsistent"]:
                state = "inconsistent"
            elif item["canonical"] and item["other"]:
                state = "mixed"
            elif item["canonical"] and len(source_ids) == 1:
                state = "canonical_replay"
            elif item["canonical"]:
                state = "mixed"
            else:
                state = "live_or_other"
            inconsistent_inputs += int(state in {"inconsistent", "mixed"})
            noncanonical_inputs += int(state != "canonical_replay")
            mismatched_inputs += int(
                state == "canonical_replay"
                and source_ids != [self.declared_source_session_id]
            )
            inputs[operator] = {
                "evidence": state,
                "source_session_ids": source_ids,
                "ticks": item["ticks"],
                "issues": list(item["issues"]),
            }

        input_evidence_consistent = inconsistent_inputs == 0
        consumed_inputs_consistent = noncanonical_inputs == 0
        consumed_inputs_match = mismatched_inputs == 0 and all(
            item["source_session_ids"] == [self.declared_source_session_id]
            for item in inputs.values()
        )
        checks = {
            "declaration_present": self._valid_source_id(
                self.declared_source_session_id
            ),
            "trial_source_observed": bool(observations),
            "trial_source_consistent": trial_consistent,
            "trial_source_matches_declaration": trial_matches,
            "input_coverage_complete": self._missing_input_ticks == 0,
            "input_evidence_consistent": input_evidence_consistent,
            "consumed_inputs_consistent": consumed_inputs_consistent,
            "consumed_inputs_match_declaration": consumed_inputs_match,
            "session_end_observed": self._saw_session_end,
        }
        confirmed = all(checks.values())
        mismatches: list[str] = []
        if not checks["declaration_present"]:
            mismatches.append("no replay source session was declared")
        if self._missing_trial_source:
            mismatches.append(
                "trial source evidence is missing for "
                + ", ".join(self._missing_trial_source[:8])
            )
        if observations and not trial_matches:
            mismatches.append(
                "trial control evidence is not the declared replay source"
            )
        if self._missing_input_ticks:
            mismatches.append(
                f"{self._missing_input_ticks} tick(s) lack consumed input evidence"
            )
        for operator, item in inputs.items():
            if item["evidence"] != "canonical_replay":
                mismatches.append(f"input {operator} is {item['evidence']}")
            elif item["source_session_ids"] != [self.declared_source_session_id]:
                mismatches.append(
                    f"input {operator} used source session(s) "
                    f"{item['source_session_ids']}"
                )
        mismatches.extend(self._input_issues[:16])
        if not self._saw_session_end:
            mismatches.append("session_end evidence was not observed")

        return {
            "format": CANONICAL_REPLAY_EVIDENCE_FORMAT,
            "status": "confirmed" if confirmed else "rejected",
            "kind": "canonical_input_replay"
            if confirmed
            else "not_canonical_input_replay",
            "declared_source_session_id": self.declared_source_session_id,
            "confirmed_source_session_id": self.declared_source_session_id
            if confirmed
            else None,
            "trial_source": {
                "kind": trial_kind,
                "source_session_id": trial_source_id,
                "observations": self._trial_summary(observations),
            },
            "inputs": inputs,
            "checks": checks,
            "mismatches": mismatches,
            "control_records": self._control_records,
            "tick_records": self._tick_records,
            "zero_tick_episodes": sorted(
                episode
                for episode in self._episode_started & self._episode_ended
                if self._episode_ticks.get(episode, 0) == 0
            ),
        }


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _endpoint_node(value: object) -> str:
    if is_field_dict(value):
        value = value.get("source")
    if not isinstance(value, str):
        return ""
    return value.partition("/")[0]


def _workflow_nodes(capture: DataflowCapture) -> dict[str, dict[str, Any]]:
    return {
        node.get("id"): node
        for node in (capture.provenance.get("descriptor") or {}).get("nodes", [])
        if isinstance(node, dict) and isinstance(node.get("id"), str)
    }


def _workflow_align(nodes: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    candidates = []
    for node in nodes.values():
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict) or "trial_control" not in inputs:
            continue
        if any(str(name).startswith("participant_pose_") for name in inputs):
            candidates.append(node)
    return candidates[0] if len(candidates) == 1 else None


def _replacement_nodes(capture: DataflowCapture | None) -> list[dict[str, Any]]:
    """Describe replay substitutions from graph roles and exact file content."""
    if capture is None:
        return []
    nodes = _workflow_nodes(capture)
    align = _workflow_align(nodes)
    if align is None:
        return []
    inputs = align.get("inputs") or {}
    digests = workflow_node_content_digests(capture)
    identities = workflow_node_content_identities()

    def implementation(node: dict[str, Any]) -> str | None:
        return identities.get(digests.get(str(node.get("id")), ""))

    replaced = []

    def append(node: dict[str, Any], role: str, replaces: str) -> None:
        digest = digests.get(str(node.get("id")))
        item = {
            "node_id": node.get("id"),
            "path": node.get("path"),
            "role": role,
            "replaces": replaces,
            "implementation": implementation(node) or "unrecognized_content",
            "implementation_sha256": digest,
        }
        args = shlex.split(str(node.get("args") or ""))
        if role == "recorded_input" and args:
            item["operator_id"] = args[0]
        replaced.append(item)

    trial = nodes.get(_endpoint_node(inputs.get("trial_control")))
    if trial is not None and implementation(trial) == "canonical_replay_trial_control":
        append(trial, "deterministic_trial_control", "experiment.py")
    for name, endpoint in inputs.items():
        if not str(name).startswith("participant_pose_"):
            continue
        producer = nodes.get(_endpoint_node(endpoint))
        if (
            producer is not None
            and implementation(producer) == "canonical_replay_input"
        ):
            append(producer, "recorded_input", "live operator input producer")
    align_id = align.get("id")
    for node in nodes.values():
        node_inputs = node.get("inputs") or {}
        if not isinstance(node_inputs, dict):
            continue
        aligned = node_inputs.get("aligned_input")
        if _endpoint_node(aligned) != align_id:
            continue
        digest = digests.get(str(node.get("id")))
        if digest and implementation(node) != "controller":
            append(node, "fusion_replacement", "controllers/weighted_fusion.py")
    return replaced


def canonical_replay_provenance(
    source: Path, capture: DataflowCapture | None
) -> dict[str, Any]:
    """Verify a replay source and describe how this dataflow re-executes it."""
    source = Path(source)
    manifest, _records = read_session(source)
    status_path = source / "status.json"
    try:
        status = json.loads(status_path.read_bytes())
    except (OSError, ValueError) as exc:
        raise CanonicalReplayError(
            f"verified replay source has unreadable status: {exc}"
        ) from exc
    source_session_id = manifest.get("session_id")
    return {
        "format": CANONICAL_REPLAY_PROVENANCE_FORMAT,
        "kind": CANONICAL_REPLAY_DECLARATION_KIND,
        "declaration": {
            "intent": "canonical_input_replay",
            "source_session_id": source_session_id,
            "meaning": (
                "BIT_REPLAY_SESSION declares the intended source; it is not "
                "evidence that this dataflow consumed it"
            ),
        },
        "confirmation": {
            "status": "pending_runtime_evidence",
            "evidence_record": "workflow_shutdown.replay_evidence",
        },
        "source_session": {
            "session_id": manifest.get("session_id"),
            "path": str(source),
            "schema_version": manifest.get("schema_version"),
            "backend": manifest.get("backend"),
            "transport": manifest.get("transport"),
            "manifest_sha256": _sha256_file(source / "manifest.json"),
            "records_sha256": status.get("records_sha256"),
            "recording_status": status.get("status"),
        },
        "pacing": {
            "method": CANONICAL_REPLAY_PACING,
            "wall_clock_interactive_requests": False,
            "description": (
                "one trial_control is sent at a time and the experiment waits for "
                "the fusion receipt; pacing never reconstructs logical times"
            ),
        },
        "time_meaning": {
            "trial_control.time_ns": "recorded tick time_ns verbatim",
            "trial_control.decision_ns": "recorded tick decision_ns verbatim",
            "input_samples": (
                "recorded canonical source_epoch, sequence, session_time_ns, "
                "available_time_ns and pose verbatim"
            ),
            "host_clock": "transport and recorder bookkeeping only",
        },
        "replaced_nodes": _replacement_nodes(capture),
        "initial_state": {
            "source_manifest_initial_state": copy.deepcopy(
                manifest.get("initial_state")
            ),
            "replay_recording": (
                "the re-execution backend initial state is recorded in manifest "
                "initial_state and each episode_start initial_state"
            ),
        },
    }
