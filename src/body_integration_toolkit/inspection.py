"""Headless structural and integrity inspection of recorded sessions.

The report is plain JSON data for CI and remote shells. Inspection never opens a
window, never decodes image payloads and never connects to a body backend.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import cast

from .recording import SessionError, read_session, recover_records, session_image_path

INSPECTION_FORMAT = "body-integration-inspection/1"

_STATUS_KEYS = ("format", "status", "reason", "submitted", "written")
_EPISODE_END_KEYS = (
    "trial_status",
    "end_reason",
    "ticks",
    "control_outcome",
    "hold_ticks",
    "rejected_commands",
    "unknown_commands",
)
_EPISODE_RECORDS = ("episode_start", "tick", "annotation", "episode_end")
_SHUTDOWN_KEYS = ("session_status", "control_complete", "end_reason", "primary_error")
_FINAL_RECEIPT_STATES = {"interrupted", "invalid", "recording"}


def _mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _json_safe(value: object) -> object:
    """Return the closest strict-JSON representation of a parsed JSON value."""
    if isinstance(value, dict):
        return {
            key: _json_safe(item) for key, item in value.items() if isinstance(key, str)
        }
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _label(value: object, default: str = "missing") -> str:
    """Convert a malformed categorical value to a hashable, readable label."""
    if isinstance(value, str):
        return value if value else default
    if value is None:
        return default
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(
        _json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _counts(counter: Counter[str]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}


def _read_object(path: Path) -> tuple[dict | None, str | None]:
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(value, dict):
        return None, "Expected a JSON object"
    return value, None


def _recover(path: Path) -> tuple[list[dict], dict]:
    """Use the newline-terminated parseable prefix of a log that failed verification."""
    source = path / "records.jsonl"
    try:
        records = list(recover_records(path))
        with source.open("rb") as stream:
            consumed = sum(len(stream.readline()) for _ in records)
        size = source.stat().st_size
    except OSError as exc:
        return [], {
            "source": "unavailable",
            "count": 0,
            "unrecovered_bytes": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return records, {
        "source": "recovered_prefix",
        "count": len(records),
        "unrecovered_bytes": size - consumed,
        "error": None,
    }


def _image_reason(
    key: str,
    ref: dict,
    *,
    session_clock: object,
    episode_id: object,
    tick: object,
    time_ns: object,
    decision_ns: object,
    schema_version: int,
) -> tuple[str, str]:
    """Return why a reference is not causal evidence for its tick, and its timing."""
    legacy = schema_version < 2
    timing = "legacy_unknown" if legacy else "session"
    if ref.get("encoding", "rgb8") != "rgb8":
        return "unsupported_encoding", timing
    clock = ref.get("clock_id")
    if clock is None:
        if not legacy:
            return "unknown_clock", "missing_clock"
    elif clock != session_clock:
        return "foreign_clock", "foreign_clock"
    capture = ref.get("capture_id")
    frame = ref.get("frame_id")
    camera = ref.get("camera_id")
    if not legacy and (camera is None or capture is None or frame is None):
        return "missing_frame_identity", timing
    if not legacy and camera != key:
        return "wrong_camera_id", timing
    if capture is not None and capture != f"{episode_id}/{tick}":
        return "wrong_episode_or_tick", timing
    if frame is not None and frame != f"{episode_id}/{tick}/{key}":
        return "wrong_episode_or_tick", timing
    source = ref.get("source_time_ns")
    available = ref.get("available_time_ns")
    if source is None or available is None:
        if not legacy:
            return "unknown_time", timing
    elif (
        type(source) is not int
        or type(available) is not int
        or type(time_ns) is not int
        or type(decision_ns) is not int
    ):
        return "unknown_time", timing
    elif source > time_ns or available > decision_ns:
        return "future_image", timing
    return "", timing


def camera_frame_evidence(record: dict, manifest: dict) -> dict[str, dict]:
    """Classify only the image references embedded in this exact tick record.

    A reference is causal evidence when ``reason`` is empty: it uses the session
    clock, names this episode, tick and camera, and was not captured or made
    available after the tick's control time and decision time.
    """
    raw_schema_version = manifest.get("schema_version", 1)
    schema_version = (
        cast(int, raw_schema_version) if type(raw_schema_version) is int else 1
    )
    time_ns = record.get("time_ns", 0)
    frames = record.get("camera_frames")
    head = record.get("head_image")
    if schema_version >= 2 and frames is None and isinstance(head, dict):
        frames = {"head_center": head}
    result: dict[str, dict] = {}
    if isinstance(frames, dict):
        for key, ref in frames.items():
            camera_key = str(key)
            if not isinstance(ref, dict):
                result[camera_key] = {
                    "camera_id": camera_key,
                    "path": None,
                    "reason": "malformed_reference",
                    "timing": "unknown",
                }
                continue
            reason, timing = _image_reason(
                camera_key,
                ref,
                session_clock=manifest.get("clock_id"),
                episode_id=record.get("episode_id"),
                tick=record.get("tick"),
                time_ns=time_ns,
                decision_ns=record.get("decision_ns", time_ns),
                schema_version=schema_version,
            )
            result[camera_key] = {
                "camera_id": ref.get("camera_id") or camera_key,
                "path": ref.get("path"),
                "reason": reason,
                "timing": timing,
            }
    elif schema_version < 2 and isinstance(head, dict):
        result["head_center"] = {
            "camera_id": "head_center",
            "path": head.get("path"),
            "reason": "",
            "timing": "legacy_unknown",
        }
    return result


def _ranges(ticks: list) -> list[list]:
    """Collapse consecutive integer ticks into inclusive ``[first, last]`` pairs."""
    ranges: list[list] = []
    for tick in ticks:
        if (
            ranges
            and type(tick) is int
            and type(ranges[-1][1]) is int
            and tick == ranges[-1][1] + 1
        ):
            ranges[-1][1] = tick
        else:
            ranges.append([tick, tick])
    return ranges


class _Episode:
    def __init__(self, episode_id: str, planned: bool | None):
        self.episode_id = episode_id
        self.planned = planned
        self.recorded = False
        self.closed = False
        self.tick_records = 0
        self.first_tick: int | None = None
        self.last_tick: int | None = None
        self.tick_discontinuities = 0
        self.episode_end: dict | None = None
        self.session_summary: dict | None = None
        self.commands: dict[str, Counter[str]] = {}
        self.decisions: dict[str, Counter[str]] = {}
        self.control_faults: list[dict] = []
        self.inputs: dict[str, dict[str, dict]] = {}
        self.input_notices: Counter[str] = Counter()
        self.input_sequence_gap = 0
        self.events: Counter[str] = Counter()
        self.cameras: dict[str, dict] = {}
        self.ticks_with_images = 0
        self.annotations: Counter[str] = Counter()
        self.attempted_commands = 0
        self.hold_ticks = 0
        self.outcome_totals: Counter[str] = Counter()
        self.head_image_mismatches = 0
        self._capture_ticks: set[int] = set()
        self._camera_ticks: dict[str, set[int]] = {}

    def add_tick(self, record: dict, manifest: dict, session: Path | None) -> None:
        tick = record.get("tick")
        self.tick_records += 1
        if type(tick) is int:
            expected = 0 if self.last_tick is None else self.last_tick + 1
            self.tick_discontinuities += int(tick != expected)
            self.first_tick = tick if self.first_tick is None else self.first_tick
            self.last_tick = tick
        else:
            self.tick_discontinuities += 1

        targets = _mapping(record.get("targets"))
        hold = False
        for arm, value in targets.items():
            target = _mapping(value)
            result = _mapping(target.get("command_result")) or _mapping(
                target.get("command")
            )
            outcome = _label(result.get("outcome"))
            self.commands.setdefault(str(arm), Counter())[outcome] += 1
            self.outcome_totals[outcome] += 1
            attempted = result.get("attempted")
            if attempted is True or (
                "attempted" not in result
                and outcome in {"accepted", "rejected", "unknown"}
            ):
                self.attempted_commands += 1
            decision = _mapping(target.get("decision"))
            status = _label(decision.get("status"))
            self.decisions.setdefault(str(arm), Counter())[status] += 1
            lifecycle = _mapping(target.get("lifecycle"))
            hold = (
                hold
                or status == "HOLD"
                or lifecycle.get("state_after")
                in {
                    "HOLD",
                    "FAULT",
                }
            )
        self.hold_ticks += int(hold)

        fault = record.get("control_fault")
        if fault is not None:
            detail = fault if isinstance(fault, dict) else {"fault": fault}
            self.control_faults.append({"tick": tick, **detail})
        self._add_inputs(record, tick)

        notices = _mapping(record.get("participant_inputs")).get("notices")
        for notice in notices if isinstance(notices, list) else []:
            notice = _mapping(notice)
            self.input_notices[_label(notice.get("kind"), "unknown")] += 1
            gap = notice.get("sequence_gap")
            if type(gap) is int and gap > 0:
                self.input_sequence_gap += gap

        events = record.get("events")
        for event in events if isinstance(events, list) else []:
            self.events[_label(_mapping(event).get("kind"), "unknown")] += 1
        self._check_head_alias(record, manifest)
        self._add_images(record, manifest, tick, session)

    def _add_inputs(self, record: dict, tick: object) -> None:
        raw = _mapping(record.get("raw_inputs") or record.get("samples"))
        weights = _mapping(record.get("weights"))
        arms = set(raw) | {
            arm for arm, value in weights.items() if isinstance(value, dict)
        }
        for arm in sorted(arms):
            samples = _mapping(raw.get(arm))
            operators = set(_mapping(weights.get(arm))) | set(samples)
            for who in sorted(operators):
                stats = self.inputs.setdefault(str(arm), {}).setdefault(
                    str(who), {"samples": 0, "missing_samples": 0, "missing_ticks": []}
                )
                sample = samples.get(who)
                if isinstance(sample, dict) and sample.get("pose") is not None:
                    stats["samples"] += 1
                else:
                    stats["missing_samples"] += 1
                    stats["missing_ticks"].append(tick)

    def _check_head_alias(self, record: dict, manifest: dict) -> None:
        schema_version = manifest.get("schema_version", 1)
        if type(schema_version) is not int or schema_version < 2:
            return
        frames = record.get("camera_frames")
        if isinstance(frames, dict) and frames:
            head = record.get("head_image")
            if ("head_center" in frames or head is not None) and head != frames.get(
                "head_center"
            ):
                self.head_image_mismatches += 1

    def _add_images(
        self, record: dict, manifest: dict, tick: object, session: Path | None
    ) -> None:
        evidence = camera_frame_evidence(record, manifest)
        self.ticks_with_images += int(bool(evidence))
        integer_tick = tick if type(tick) is int else None
        if evidence and integer_tick is not None:
            self._capture_ticks.add(integer_tick)
        for camera_key, item in evidence.items():
            stats = self.cameras.setdefault(
                camera_key,
                {
                    "frames": 0,
                    "causal_frames": 0,
                    "first_tick": None,
                    "last_tick": None,
                    "timing": Counter(),
                    "rejected": Counter(),
                    "missing_files": 0,
                },
            )
            stats["frames"] += 1
            if item["reason"]:
                stats["rejected"][_label(item["reason"])] += 1
            else:
                stats["causal_frames"] += 1
            stats["timing"][_label(item["timing"], "unknown")] += 1
            if stats["first_tick"] is None:
                stats["first_tick"] = tick
            stats["last_tick"] = tick
            if integer_tick is not None:
                self._camera_ticks.setdefault(camera_key, set()).add(integer_tick)
            if session is not None:
                try:
                    session_image_path(session, item["path"])
                except (TypeError, ValueError):
                    stats["missing_files"] += 1

    def recorded_outcome(self) -> dict[str, int]:
        return {
            "ticks": self.tick_records,
            "commands": self.attempted_commands,
            "accepted_commands": self.outcome_totals["accepted"],
            "rejected_commands": self.outcome_totals["rejected"],
            "unknown_commands": self.outcome_totals["unknown"],
            "not_sent_commands": self.outcome_totals["not_sent"],
        }

    def report(self) -> dict:
        inputs = {
            arm: {
                who: {
                    "samples": stats["samples"],
                    "missing_samples": stats["missing_samples"],
                    "missing_tick_ranges": _ranges(stats["missing_ticks"]),
                }
                for who, stats in sorted(by_operator.items())
            }
            for arm, by_operator in sorted(self.inputs.items())
        }
        all_capture_ticks = sorted(self._capture_ticks)
        cameras = {}
        for camera, stats in sorted(self.cameras.items()):
            captured = sorted(self._camera_ticks.get(camera, set()))
            missing = sorted(
                self._capture_ticks - self._camera_ticks.get(camera, set())
            )
            cameras[camera] = {
                **stats,
                "capture_ticks": len(captured),
                "capture_tick_ranges": _ranges(captured),
                "missing_capture_ticks": len(missing),
                "missing_capture_tick_ranges": _ranges(missing),
                "timing": _counts(stats["timing"]),
                "rejected": _counts(stats["rejected"]),
            }
        return {
            "episode_id": self.episode_id,
            "planned": self.planned,
            "recorded": self.recorded,
            "closed": self.closed,
            "tick_records": self.tick_records,
            "first_tick": self.first_tick,
            "last_tick": self.last_tick,
            "tick_discontinuities": self.tick_discontinuities,
            "episode_end": self.episode_end,
            "session_summary": self.session_summary,
            "recorded_outcome": self.recorded_outcome(),
            "commands": {arm: _counts(c) for arm, c in sorted(self.commands.items())},
            "decisions": {arm: _counts(c) for arm, c in sorted(self.decisions.items())},
            "control_faults": self.control_faults,
            "inputs": inputs,
            "input_notices": _counts(self.input_notices),
            "input_sequence_gap": self.input_sequence_gap,
            "events": _counts(self.events),
            "ticks_with_images": self.ticks_with_images,
            "capture_tick_ranges": _ranges(all_capture_ticks),
            "cameras": cameras,
            "head_image_mismatches": self.head_image_mismatches,
            "annotations": {
                "count": sum(self.annotations.values()),
                "names": _counts(self.annotations),
            },
        }


class _Issues:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, severity: str, code: str, message: str, **context: object) -> None:
        self.items.append(
            {"severity": severity, "code": code, "message": message, **context}
        )

    @property
    def errors(self) -> list[dict]:
        return [item for item in self.items if item["severity"] == "error"]


def _planned_episode_ids(manifest: dict) -> list[str] | None:
    selected = manifest.get("selected_episodes")
    if isinstance(selected, list):
        return [eid for eid in selected if isinstance(eid, str)]
    experiment = _mapping(manifest.get("experiment"))
    configured = experiment.get("episodes")
    if isinstance(configured, list):
        ids = [
            episode.get("id")
            for episode in configured
            if isinstance(episode, dict) and isinstance(episode.get("id"), str)
        ]
        return ids or None
    return None


def _episodes(
    records: list[dict], manifest: dict, session: Path | None, issues: _Issues
) -> tuple[dict[str, _Episode], dict | None, Counter[str]]:
    planned = _planned_episode_ids(manifest)
    episodes: dict[str, _Episode] = {
        eid: _Episode(eid, True) for eid in dict.fromkeys(planned or [])
    }

    def episode(eid: str) -> _Episode:
        if eid not in episodes:
            episodes[eid] = _Episode(eid, None if planned is None else False)
        return episodes[eid]

    kinds: Counter[str] = Counter()
    active: _Episode | None = None
    first_session_end: dict | None = None
    outside: list[int] = []
    after_end: list[int] = []
    for index, record in enumerate(records):
        kind = record.get("type")
        if not isinstance(kind, str) or not kind:
            kinds["missing"] += 1
            issues.add(
                "error",
                "missing_record_type",
                "A record has no type",
                record_index=index,
            )
            continue
        kinds[kind] += 1
        if first_session_end is not None and kind in _EPISODE_RECORDS:
            after_end.append(index)
        if kind == "episode_start":
            eid = record.get("episode_id")
            if not isinstance(eid, str) or not eid:
                issues.add(
                    "error",
                    "invalid_episode_start",
                    f"Invalid episode ID: {eid!r}",
                    record_index=index,
                )
                continue
            if active is not None:
                issues.add(
                    "error",
                    "unclosed_episode",
                    f"Episode {active.episode_id!r} starts {eid!r} before its end",
                    episode_id=active.episode_id,
                    record_index=index,
                )
            if eid in episodes and episodes[eid].recorded:
                issues.add(
                    "error",
                    "duplicate_episode",
                    f"Episode {eid!r} starts twice",
                    episode_id=eid,
                    record_index=index,
                )
            active = episode(eid)
            active.recorded = True
        elif kind in ("tick", "annotation", "episode_end"):
            if active is None or record.get("episode_id") != active.episode_id:
                outside.append(index)
                continue
            if kind == "tick":
                active.add_tick(record, manifest, session)
            elif kind == "annotation":
                name = record.get("name")
                active.annotations[_label(name, "unnamed")] += 1
                if not isinstance(name, str) or not name:
                    issues.add(
                        "warning",
                        "malformed_annotation",
                        "An annotation has no nonempty string name",
                        episode_id=active.episode_id,
                        record_index=index,
                    )
            else:
                active.closed = True
                active.episode_end = {
                    key: record[key] for key in _EPISODE_END_KEYS if key in record
                }
                active = None
        elif kind == "session_end" and first_session_end is None:
            first_session_end = record
    for code, indices, message in (
        ("record_outside_episode", outside, "episode records outside their episode"),
        ("record_after_session_end", after_end, "episode records after session_end"),
    ):
        if indices:
            issues.add(
                "error",
                code,
                f"{len(indices)} {message}",
                record_index=indices[0],
                count=len(indices),
            )
    final_end = next(
        (r for r in reversed(records) if r.get("type") == "session_end"), None
    )
    if final_end is not None:
        summaries = final_end.get("episodes")
        for summary in summaries if isinstance(summaries, list) else []:
            eid = _mapping(summary).get("episode_id")
            if isinstance(eid, str) and eid:
                episode(eid).session_summary = summary
    return episodes, final_end, kinds


def _int_value(value: object) -> int | None:
    return value if type(value) is int else None


def _check_episode(
    ep: _Episode, issues: _Issues, *, verified: bool, has_session_end: bool
) -> None:
    context = {"episode_id": ep.episode_id}
    if ep.planned is False:
        issues.add(
            "error",
            "unplanned_episode",
            f"Episode {ep.episode_id!r} is not in selected_episodes",
            **context,
        )
    end = _mapping(ep.episode_end)
    summary = _mapping(ep.session_summary)
    recorded = ep.recorded_outcome()

    if verified and ep.recorded and not ep.closed:
        issues.add(
            "error",
            "unclosed_episode",
            f"Episode {ep.episode_id!r} has no episode_end",
            **context,
        )
    summary_status = summary.get("trial_status")
    if not ep.recorded and summary_status not in (None, "not_started"):
        issues.add(
            "error",
            "missing_episode_records",
            f"session_end marks an unrecorded episode as {summary_status!r}",
            **context,
        )
    if (
        verified
        and has_session_end
        and ep.session_summary is None
        and (ep.recorded or ep.planned is True)
    ):
        issues.add(
            "error",
            "missing_session_summary",
            f"Episode {ep.episode_id!r} is absent from session_end.episodes",
            **context,
        )

    for source, values in (("episode_end", end), ("session_end", summary)):
        ticks = _int_value(values.get("ticks"))
        if ticks is not None and ticks != ep.tick_records:
            issues.add(
                "error",
                f"{source}_tick_count_mismatch",
                f"{source} declares {ticks} ticks but {ep.tick_records} tick records exist",
                **context,
            )
        if values.get("trial_status") == "not_started" and ep.tick_records:
            issues.add(
                "error",
                "not_started_with_ticks",
                f"{source} marks a trial with tick records as not_started",
                **context,
            )

    end_status = end.get("trial_status")
    if end_status is not None and summary_status not in (None, end_status):
        issues.add(
            "error",
            "trial_status_mismatch",
            f"episode_end is {end_status!r} but session_end is {summary_status!r}",
            **context,
        )
    end_reason = end.get("end_reason")
    summary_reason = summary.get("end_reason")
    if end_reason is not None and summary_reason not in (None, end_reason):
        issues.add(
            "error",
            "trial_end_reason_mismatch",
            f"episode_end end_reason is {end_reason!r} but session_end is {summary_reason!r}",
            **context,
        )

    comparisons = (
        ("episode_end", end, "hold_ticks", ep.hold_ticks),
        ("episode_end", end, "rejected_commands", recorded["rejected_commands"]),
        ("episode_end", end, "unknown_commands", recorded["unknown_commands"]),
        ("session_end", summary, "commands", recorded["commands"]),
        ("session_end", summary, "rejected_commands", recorded["rejected_commands"]),
    )
    for source, values, key, actual in comparisons:
        expected = _int_value(values.get(key))
        if expected is not None and expected != actual:
            issues.add(
                "error",
                f"{source}_{key}_mismatch",
                f"{source} declares {expected} {key} but records contain {actual}",
                **context,
            )

    control_outcome = end.get("control_outcome")
    if isinstance(control_outcome, str):
        expected_outcome = "completed"
        if recorded["unknown_commands"]:
            expected_outcome = "ambiguous"
        elif ep.hold_ticks or recorded["rejected_commands"]:
            expected_outcome = "held_or_rejected"
        if control_outcome != expected_outcome:
            issues.add(
                "error",
                "control_outcome_mismatch",
                f"episode_end control_outcome is {control_outcome!r} but records imply {expected_outcome!r}",
                **context,
            )
    if ep.head_image_mismatches:
        issues.add(
            "error",
            "head_image_mismatch",
            f"{ep.head_image_mismatches} tick records have head_image different from camera_frames.head_center",
            count=ep.head_image_mismatches,
            **context,
        )
    if ep.tick_discontinuities:
        issues.add(
            "warning",
            "tick_discontinuity",
            f"{ep.tick_discontinuities} tick records do not continue from the previous tick",
            **context,
        )


def inspect_session(path: Path) -> dict:
    """Verify one session directory and summarize what its records can support.

    ``complete`` is true only when ``read_session`` verifies the receipt, manifest,
    records and image/artifact hashes and no structural error was found. Logs
    that fail verification are summarized from their recoverable record prefix.
    """
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"Not a session directory: {path}")
    status, status_error = _read_object(path / "status.json")
    try:
        manifest, records = read_session(path)
        verified, verification_error, manifest_error = True, None, None
        record_info = {
            "source": "verified",
            "count": len(records),
            "unrecovered_bytes": 0,
            "error": None,
        }
    except SessionError as exc:
        verified, verification_error = False, str(exc)
        loaded, manifest_error = _read_object(path / "manifest.json")
        manifest = loaded or {}
        records, record_info = _recover(path)

    issues = _Issues()
    if not verified:
        issues.add("error", "unverified", verification_error or "")
    episodes, session_end, kinds = _episodes(
        records, manifest, None if verified else path, issues
    )
    for ep in episodes.values():
        _check_episode(
            ep, issues, verified=verified, has_session_end=session_end is not None
        )

    schema_version = manifest.get("schema_version")
    legacy = type(schema_version) is not int or schema_version < 2
    if verified and session_end is None and not legacy:
        issues.add("warning", "missing_session_end", "No session_end record")
    shutdown = next(
        (r for r in reversed(records) if r.get("type") == "workflow_shutdown"), None
    )
    reports = [ep.report() for ep in episodes.values()]
    cameras: Counter[str] = Counter()
    for item in reports:
        for camera, stats in item["cameras"].items():
            cameras[camera] += stats["frames"]

    receipt_status = status.get("status") if status is not None else None
    if verified:
        recording_status = "complete"
    elif receipt_status in _FINAL_RECEIPT_STATES:
        recording_status = str(receipt_status)
    else:
        recording_status = "partial"
    planned = _planned_episode_ids(manifest)
    replay_evidence = (
        shutdown.get("replay_evidence")
        if isinstance(shutdown, dict)
        and isinstance(shutdown.get("replay_evidence"), dict)
        else None
    )
    confirmed_replay_of = (
        replay_evidence.get("confirmed_source_session_id")
        if replay_evidence is not None and replay_evidence.get("status") == "confirmed"
        else None
    )

    report = {
        "inspection_format": INSPECTION_FORMAT,
        "session": str(path),
        "complete": verified and not issues.errors,
        "verified": verified,
        "verification_error": verification_error,
        "recording_status": recording_status,
        "status": (
            {key: status[key] for key in _STATUS_KEYS if key in status}
            if status is not None
            else None
        ),
        "status_error": None if status_error == "missing" else status_error,
        "manifest_error": manifest_error,
        "session_id": manifest.get("session_id"),
        "schema_version": schema_version,
        "backend": manifest.get("backend"),
        "clock_id": manifest.get("clock_id"),
        "period_ns": manifest.get("period_ns"),
        "replay_of": confirmed_replay_of or manifest.get("replay_of"),
        "replay_evidence": (
            None
            if replay_evidence is None
            else {
                "status": replay_evidence.get("status"),
                "kind": replay_evidence.get("kind"),
                "declared_source_session_id": replay_evidence.get(
                    "declared_source_session_id"
                ),
                "confirmed_source_session_id": replay_evidence.get(
                    "confirmed_source_session_id"
                ),
                "checks": replay_evidence.get("checks"),
            }
        ),
        "episode_ids": [item["episode_id"] for item in reports],
        "planned_episode_ids": planned,
        "records": record_info,
        "session_end": (
            None
            if session_end is None
            else {
                "session_status": session_end.get("session_status"),
                "end_reason": session_end.get("end_reason"),
            }
        ),
        "workflow_shutdown": (
            None
            if shutdown is None
            else {key: shutdown.get(key) for key in _SHUTDOWN_KEYS}
        ),
        "totals": {
            "planned_episodes": sum(ep.planned is True for ep in episodes.values()),
            "recorded_episodes": sum(ep.recorded for ep in episodes.values()),
            "tick_records": sum(ep.tick_records for ep in episodes.values()),
            "annotations": sum(r["annotations"]["count"] for r in reports),
            "control_faults": sum(len(r["control_faults"]) for r in reports),
            "camera_frames": _counts(cameras),
            "record_types": _counts(kinds),
        },
        "episodes": reports,
        "issues": issues.items,
    }
    return cast(dict, _json_safe(report))
