"""Validation and ordering helpers for distributed live participant terminals."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
from typing import Any, cast
from urllib.parse import quote

from .contracts import Pose
from .transport import is_field_dict, rgb_sha256, viewport_rgb

_INPUT_TYPE = "participant_input"
_ACK_TYPE = "presentation_ack"
_SCHEMA_VERSION = 1
_CONTROL_KEYS = {"ENTER", "N", "ESCAPE", "CLOSE"}
RECEIVE_TIME_OBSERVATION_EVENT = "single_event_before_decode"
RECEIVE_TIME_OBSERVATION_DRAIN_BATCH = "drain_batch_start_before_decode"


def _integer(value: object) -> bool:
    return type(value) is int and value >= 0


def _check_receive_time_observation(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError("receive_time_observation must be a nonempty string")


def presentation_delivery_id(camera_frame_id: str, destination: str) -> str:
    """Build a deterministic command identity for one recipient of one camera frame."""
    material = (
        f"{len(camera_frame_id)}:{camera_frame_id}|{len(destination)}:{destination}"
    )
    digest = sha256(material.encode("utf-8")).hexdigest()[:24]
    return f"{camera_frame_id}/delivery/{quote(destination, safe='')}-{digest}"


def participant_for_port(
    port: str, prefix: str, participants: tuple[str, ...] | list[str]
) -> str | None:
    """Resolve the canonical input_a/input_b-style port owner without guessing."""
    if not port.startswith(prefix):
        return None
    suffix = port.removeprefix(prefix)
    matches = [who for who in participants if who.lower() == suffix]
    return matches[0] if len(matches) == 1 else None


def _pose(value: object) -> Pose | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError("invalid_pose")
    return Pose(**cast(dict[str, Any], value))


def _key_events(value: object) -> tuple[dict, ...]:
    if not isinstance(value, list):
        raise TypeError("invalid_key_events")
    events = []
    for raw in value:
        if not isinstance(raw, dict):
            raise TypeError("invalid_key_events")
        item = cast(dict[str, Any], raw)
        key = item.get("key")
        pressed = item.get("pressed")
        if not isinstance(key, str) or not key or type(pressed) is not bool:
            raise ValueError("invalid_key_events")
        event = {"key": key.upper(), "pressed": pressed}
        if "origin" in item:
            origin = item["origin"]
            if not isinstance(origin, str) or not origin:
                raise ValueError("invalid_key_events")
            event["origin"] = origin
        if "client_time_ns" in raw:
            if not _integer(item["client_time_ns"]):
                raise ValueError("invalid_key_events")
            event["client_time_ns"] = item["client_time_ns"]
        events.append(event)
    return tuple(events)


class ControlTickClockMapper:
    """Map receiver host times into the wall-paced logical session clock.

    Control tick times are counter-generated, while live execution only paces them
    against the receiver-visible host clock. The mapper therefore treats each
    observed control tick as a correspondence point and linearly interpolates
    arrivals inside the preceding host interval. Before the first tick it uses a
    zero-drift nanosecond extrapolation; after the newest tick it extends the
    newest observed slope. This makes sub-tick arrival order and age visible
    without pretending that client acquisition clocks are synchronized.
    """

    kind = "piecewise_control_tick_interpolation"

    def __init__(self, source_clock_id: str, target_clock_id: str) -> None:
        if not source_clock_id or not target_clock_id:
            raise ValueError("Arrival clock mapping needs nonempty clock IDs")
        self.source_clock_id = source_clock_id
        self.target_clock_id = target_clock_id
        self.mapping_ref = f"{self.kind}:{source_clock_id}->{target_clock_id}"
        self._anchors: list[tuple[int, int]] = []

    @staticmethod
    def _time(value: object, field: str) -> int:
        if type(value) is not int or value < 0:
            raise ValueError(f"{field} must be a nonnegative integer")
        return value

    def reset(self) -> None:
        """Start a new correspondence segment at an episode boundary."""
        self._anchors.clear()

    def observe_tick(self, time_ns: int, tick_host_ns: int) -> None:
        """Record one receiver-observed control tick boundary."""
        time_ns = self._time(time_ns, "logical tick time_ns")
        tick_host_ns = self._time(tick_host_ns, "tick_host_ns")
        if self._anchors:
            last_host, last_time = self._anchors[-1]
            if (tick_host_ns, time_ns) == (last_host, last_time):
                return
            if tick_host_ns == last_host and time_ns > last_time:
                # Nanosecond monotonic clocks may report equal readings for very
                # fast successive ticks. Re-anchor that ambiguous instant at the
                # latest tick instead of manufacturing an impossible zero-width
                # interpolation interval; already emitted samples stay immutable.
                self._anchors[-1] = (tick_host_ns, time_ns)
                return
            if tick_host_ns < last_host or time_ns <= last_time:
                raise ValueError(
                    "Control tick clock anchors must increase in both clock domains"
                )
        self._anchors.append((tick_host_ns, time_ns))
        del self._anchors[:-2]

    @staticmethod
    def _round_ratio(numerator: int, denominator: int) -> int:
        return (2 * numerator + denominator) // (2 * denominator)

    def map(self, receive_host_ns: int) -> tuple[int, dict]:
        """Convert one host reception time and return its mapping evidence."""
        receive_host_ns = self._time(receive_host_ns, "receive_host_ns")
        if not self._anchors:
            raise ValueError(
                "Cannot map an input arrival before the first control tick"
            )
        first = self._anchors[0]
        latest = self._anchors[-1]
        mode = "between_ticks"
        if receive_host_ns < first[0]:
            # There is no observed earlier control rate yet. Use the nanosecond
            # identity slope required by the wall-paced logical clock convention.
            mapped = first[1] + receive_host_ns - first[0]
            mode = "before_first_tick"
            start = end = first
        elif len(self._anchors) == 2 and receive_host_ns <= latest[0]:
            start, end = self._anchors
            host_delta = end[0] - start[0]
            logical_delta = end[1] - start[1]
            offset = self._round_ratio(
                (receive_host_ns - start[0]) * logical_delta, host_delta
            )
            mapped = start[1] + offset
            if receive_host_ns == end[0]:
                mode = "at_tick_anchor"
        elif receive_host_ns == latest[0]:
            mapped = latest[1]
            mode = "at_tick_anchor"
            start = end = latest
        else:
            start = self._anchors[-2] if len(self._anchors) == 2 else latest
            end = latest
            if start == end:
                slope_numerator = slope_denominator = 1
            else:
                slope_numerator = end[1] - start[1]
                slope_denominator = end[0] - start[0]
            offset = self._round_ratio(
                (receive_host_ns - latest[0]) * slope_numerator,
                slope_denominator,
            )
            mapped = latest[1] + offset
            mode = "after_latest_tick"
        evidence = {
            "kind": self.kind,
            "source_clock_id": self.source_clock_id,
            "target_clock_id": self.target_clock_id,
            "anchor_start_host_ns": start[0],
            "anchor_start_session_ns": start[1],
            "anchor_end_host_ns": end[0],
            "anchor_end_session_ns": end[1],
            "interpolation": mode,
        }
        return mapped, evidence


class ParticipantInputAssembler:
    """Order independent terminal streams and expose causal samples for one tick.

    The terminal owns pose integration. This assembler stamps each accepted
    packet with the receiver-observed arrival time, mapped into the wall-paced
    logical session clock. Because ingestion into this assembler is the entry
    point of the alignment/fusion input path, availability is the same physical
    instant as receiver arrival in this implementation; the fields remain
    distinct in the serialized contract for multi-hop input adapters. Duplicate
    or overtaken packets are dropped here, while absence of newer packets is
    left to the existing fusion staleness checks.
    """

    def __init__(
        self,
        arm_ids: tuple[str, ...] | list[str],
        participants: tuple[str, ...] | list[str],
        *,
        dataflow_id: str,
        session_id: str | None = None,
        session_clock_id: str = "simulation_tick",
    ) -> None:
        self._arms = tuple(arm_ids)
        self._participants = tuple(participants)
        if not self._arms or not self._participants or not dataflow_id:
            raise ValueError("Participant arms, IDs and dataflow ID must be nonempty")
        self._dataflow_id = dataflow_id
        self._session_id = session_id
        self._latest: dict[str, dict] = {}
        self._pending_keys: dict[str, list[dict]] = {
            who: [] for who in self._participants
        }
        self._connected = dict.fromkeys(self._participants, True)
        self._arrival_clock = ControlTickClockMapper(
            "local_monotonic_ns", session_clock_id
        )

    def _reject(self, reason: str, participant: str = "") -> dict:
        return {
            "accepted": False,
            "reason": reason,
            "participant": participant,
            "epoch_changed": False,
            "sequence_gap": 0,
        }

    def ingest(
        self,
        message: dict,
        *,
        receive_host_ns: int,
        receive_time_observation: str | None = None,
    ) -> dict:
        """Accept one decoded terminal packet or explain why it was dropped."""
        _check_receive_time_observation(receive_time_observation)
        participant = message.get("participant", "")
        if not isinstance(participant, str):
            participant = ""
        try:
            if message.get("message_type") != _INPUT_TYPE:
                return self._reject("wrong_message_type", participant)
            if message.get("schema_version") != _SCHEMA_VERSION:
                return self._reject("unsupported_schema", participant)
            if message.get("dataflow_id") != self._dataflow_id:
                return self._reject("foreign_dataflow", participant)
            if (
                self._session_id is not None
                and message.get("session_id") != self._session_id
            ):
                return self._reject("session_mismatch", participant)
            if participant not in self._participants:
                return self._reject("unknown_participant", participant)
            epoch = message.get("source_epoch")
            sequence = message.get("sequence")
            client_time = message.get("client_time_ns")
            if not all(map(_integer, (epoch, sequence, client_time))):
                return self._reject("invalid_sequence_or_time", participant)
            if (
                not isinstance(message.get("client_clock_id"), str)
                or not message["client_clock_id"]
            ):
                return self._reject("invalid_client_clock", participant)
            raw_poses = message.get("poses")
            if not isinstance(raw_poses, dict):
                return self._reject("missing_pose", participant)
            raw_samples = message.get("samples")
            if raw_samples is not None and not isinstance(raw_samples, dict):
                return self._reject("invalid_samples", participant)
            poses = {}
            sample_records = {}
            for arm in self._arms:
                if arm not in raw_poses:
                    return self._reject("missing_pose", participant)
                try:
                    poses[arm] = _pose(raw_poses[arm])
                except (TypeError, ValueError):
                    return self._reject("invalid_pose", participant)
                sample_record: dict[str, Any] = {}
                if raw_samples is not None:
                    if arm not in raw_samples or not isinstance(raw_samples[arm], dict):
                        return self._reject("invalid_samples", participant)
                    sample_record = dict(cast(dict[str, Any], raw_samples[arm]))
                    if sample_record.get("pose") != raw_poses[arm]:
                        return self._reject("sample_pose_mismatch", participant)
                sample_records[arm] = sample_record
            adapter = message.get("input_adapter", "unspecified")
            if not isinstance(adapter, str) or not adapter:
                return self._reject("invalid_input_adapter", participant)
            origin = message.get("input_origin", {"kind": "unspecified"})
            if not isinstance(origin, dict):
                return self._reject("invalid_input_origin", participant)
            events = _key_events(message.get("key_events", []))
            period_ns = message.get("period_ns")
            if period_ns is not None and not _integer(period_ns):
                return self._reject("invalid_period", participant)
            input_stalled = message.get("input_stalled", False)
            if type(input_stalled) is not bool:
                return self._reject("invalid_stall_flag", participant)
        except (TypeError, ValueError):
            return self._reject("malformed_input", participant)

        latest = self._latest.get(participant)
        epoch_changed = False
        if latest is not None:
            if epoch < latest["source_epoch"]:
                return self._reject("stale_epoch", participant)
            if epoch == latest["source_epoch"] and sequence <= latest["sequence"]:
                return self._reject("stale_sequence", participant)
            epoch_changed = epoch != latest["source_epoch"]
        gap = 0
        if latest is not None and epoch == latest["source_epoch"]:
            gap = max(0, sequence - latest["sequence"] - 1)
        self._latest[participant] = {
            "participant": participant,
            "input_adapter": adapter,
            "input_origin": dict(origin),
            "source_epoch": epoch,
            "sequence": sequence,
            "client_time_ns": client_time,
            "client_clock_id": message["client_clock_id"],
            "receive_host_ns": receive_host_ns,
            "receive_time_observation": receive_time_observation,
            "poses": poses,
            "samples": sample_records,
            "session_time_ns": None,
            "available_time_ns": None,
            "arrival_time_mapping": None,
            "key_events": events,
            "period_ns": period_ns,
            "input_stalled": input_stalled,
            "session_id": message.get("session_id"),
        }
        pending_keys = []
        for event in events:
            pending = {
                **event,
                "source_epoch": epoch,
                "input_sequence": sequence,
                "client_clock_id": message["client_clock_id"],
                "receive_host_ns": receive_host_ns,
            }
            if receive_time_observation is not None:
                pending["receive_time_observation"] = receive_time_observation
            pending_keys.append(pending)
        self._pending_keys[participant].extend(pending_keys)
        self._connected[participant] = True
        return {
            "accepted": True,
            "reason": "",
            "participant": participant,
            "epoch_changed": epoch_changed,
            "sequence_gap": gap,
        }

    def mark_disconnected(self, participant: str, reason: str) -> bool:
        """Latch a terminal close once; existing samples age out naturally."""
        if participant not in self._connected or not self._connected[participant]:
            return False
        self._connected[participant] = False
        for state in (self._latest.get(participant),):
            if state is not None:
                state["disconnect_reason"] = reason
        return True

    def reset_arrival_clock(self) -> None:
        """Restart receiver clock correspondence at a trial boundary."""
        self._arrival_clock.reset()

    def frame_samples(
        self,
        time_ns: int,
        participants: tuple[str, ...] | list[str],
        *,
        tick_host_ns: int,
    ) -> dict:
        """Return current input samples in the control-frame mapping shape."""
        self._arrival_clock.observe_tick(time_ns, tick_host_ns)
        samples: dict[str, dict[str, Any]] = {arm: {} for arm in self._arms}
        for who in participants:
            state = self._latest.get(who)
            if state is None:
                continue
            if state["session_time_ns"] is None:
                logical_time, mapping = self._arrival_clock.map(
                    state["receive_host_ns"]
                )
                state["session_time_ns"] = logical_time
                state["available_time_ns"] = logical_time
                state["arrival_time_mapping"] = mapping
            logical_time = state["session_time_ns"]
            available_time = state["available_time_ns"]
            for arm in self._arms:
                pose = state["poses"][arm]
                sample = dict(state["samples"][arm])
                sample.update(
                    operator_id=who,
                    source_epoch=state["source_epoch"],
                    sequence=state["sequence"],
                    session_time_ns=logical_time,
                    available_time_ns=available_time,
                    available_clock_id=self._arrival_clock.target_clock_id,
                    receive_time_ns=state["receive_host_ns"],
                    receive_clock_id=self._arrival_clock.source_clock_id,
                    clock_mapping_ref=self._arrival_clock.mapping_ref,
                    arrival_time_mapping=dict(state["arrival_time_mapping"]),
                    pose=asdict(pose) if pose is not None else None,
                )
                sample.pop("receive_time_observation", None)
                if state["receive_time_observation"] is not None:
                    sample["receive_time_observation"] = state[
                        "receive_time_observation"
                    ]
                samples[arm][who] = sample
        return samples

    def consume_key_events(self) -> dict[str, list[dict]]:
        """Return terminal key edges since the previous control tick, once."""
        events = self._pending_keys
        self._pending_keys = {who: [] for who in self._participants}
        return events

    def frame_metadata(self, participants: tuple[str, ...] | list[str]) -> dict:
        """Describe the newest stream state without exposing unneeded window events."""
        metadata = {}
        for who in participants:
            state = self._latest.get(who)
            item = {
                "connected": self._connected.get(who, False),
                "source_epoch": None,
                "sequence": None,
                "client_time_ns": None,
                "client_clock_id": None,
                "receive_host_ns": None,
                "receive_time_ns": None,
                "receive_clock_id": None,
                "session_time_ns": None,
                "available_time_ns": None,
                "available_clock_id": None,
                "clock_mapping_ref": None,
                "arrival_time_mapping": None,
            }
            if state is not None:
                item.update(
                    input_adapter=state["input_adapter"],
                    input_origin=dict(state["input_origin"]),
                    source_epoch=state["source_epoch"],
                    sequence=state["sequence"],
                    client_time_ns=state["client_time_ns"],
                    client_clock_id=state["client_clock_id"],
                    receive_host_ns=state["receive_host_ns"],
                    receive_time_ns=state["receive_host_ns"],
                    receive_clock_id=self._arrival_clock.source_clock_id,
                    session_time_ns=state["session_time_ns"],
                    available_time_ns=state["available_time_ns"],
                    available_clock_id=self._arrival_clock.target_clock_id,
                    clock_mapping_ref=self._arrival_clock.mapping_ref,
                    arrival_time_mapping=state["arrival_time_mapping"],
                    period_ns=state.get("period_ns"),
                    input_stalled=state.get("input_stalled", False),
                    session_id=state.get("session_id"),
                )
                if state["receive_time_observation"] is not None:
                    item["receive_time_observation"] = state["receive_time_observation"]
                if "disconnect_reason" in state:
                    item["disconnect_reason"] = state["disconnect_reason"]
            metadata[who] = item
        return metadata


class PresentationTracker:
    """Match display acknowledgements with per-destination presentation commands."""

    def __init__(
        self,
        *,
        session_id: str,
        dataflow_id: str,
        ack_timeout_ns: int,
        retired_capacity: int = 4096,
    ) -> None:
        if not session_id or not dataflow_id or ack_timeout_ns <= 0:
            raise ValueError("Presentation tracking needs IDs and a positive timeout")
        if type(retired_capacity) is not int or retired_capacity < 1:
            raise ValueError("retired_capacity must be a positive integer")
        self.session_id = session_id
        self.dataflow_id = dataflow_id
        self.ack_timeout_ns = ack_timeout_ns
        self._pending: dict[str, dict[str, Any]] = {}
        self._retired: OrderedDict[str, str] = OrderedDict()
        self._retired_capacity = retired_capacity
        self._ack_ordering: dict[str, tuple[int, int]] = {}

    def _retire(self, delivery_id: str, status: str) -> None:
        self._retired[delivery_id] = status
        self._retired.move_to_end(delivery_id)
        while len(self._retired) > self._retired_capacity:
            self._retired.popitem(last=False)

    def register(self, frame: dict, *, host_send_ns: int, now_host_ns: int) -> None:
        delivery_id = frame["delivery_id"]
        if delivery_id in self._pending or delivery_id in self._retired:
            raise ValueError(f"Duplicate presentation delivery: {delivery_id!r}")
        self._pending[delivery_id] = {
            **frame,
            "host_send_ns": host_send_ns,
            "expires_host_ns": now_host_ns + self.ack_timeout_ns,
        }

    def _drop(self, reason: str, message: dict | None = None) -> dict:
        return {"status": "dropped", "reason": reason, "message": message or {}}

    def expire(self, now_host_ns: int) -> list[dict]:
        """Retire timed-out commands and return their evidence for annotation."""
        expired_ids = [
            delivery_id
            for delivery_id, pending in self._pending.items()
            if pending["expires_host_ns"] < now_host_ns
        ]
        expired = []
        for delivery_id in expired_ids:
            pending = self._pending.pop(delivery_id)
            item = {
                **pending,
                "missing_reason": "ack_timeout",
                "expired_host_ns": now_host_ns,
            }
            expired.append(item)
            self._retire(delivery_id, "expired")
        return expired

    def retire_pending(self, reason: str) -> list[dict]:
        """Retire all outstanding commands once a bounded boundary wait has ended."""
        retired = []
        for delivery_id, pending in list(self._pending.items()):
            retired.append({**pending, "missing_reason": reason})
            del self._pending[delivery_id]
            self._retire(delivery_id, reason)
        return retired

    def missing(self) -> list[dict]:
        return list(self._pending.values())

    @staticmethod
    def _proof_matches(probe: object, pending: dict) -> bool:
        if not is_field_dict(probe):
            return False
        if probe.get("method") != "glfw_framebuffer_rgb_readback_before_swap":
            return False
        if probe.get("matches_payload") is not True:
            return False
        if probe.get("swap_completed") is not True:
            return False
        if probe.get("sha256") != probe.get("expected_sha256"):
            return False
        if not isinstance(probe.get("sha256"), str) or not probe["sha256"]:
            return False
        for field in ("payload_sha256", "payload_width", "payload_height"):
            if probe.get(field) != pending[field]:
                return False
        width = probe.get("width")
        height = probe.get("height")
        if type(width) is not int or not 0 < width <= pending["payload_width"]:
            return False
        if type(height) is not int or not 0 < height <= pending["payload_height"]:
            return False
        if (width, height) == (pending["payload_width"], pending["payload_height"]):
            return (
                probe.get("scaling", "none") == "none"
                and probe["sha256"] == pending["payload_sha256"]
            )
        if probe.get("scaling") != "nearest" or pending.get("rgb") is None:
            return False
        return probe["sha256"] == rgb_sha256(
            viewport_rgb(pending["rgb"], width, height)
        )

    def handle_ack(
        self,
        message: dict,
        *,
        receive_host_ns: int,
        receive_time_observation: str | None = None,
    ) -> dict:
        """Validate one decoded display acknowledgement."""
        _check_receive_time_observation(receive_time_observation)
        if message.get("message_type") != _ACK_TYPE:
            return self._drop("wrong_message_type", message)
        if message.get("schema_version") != _SCHEMA_VERSION:
            return self._drop("unsupported_schema", message)
        if message.get("dataflow_id") != self.dataflow_id:
            return self._drop("foreign_dataflow", message)
        if message.get("session_id") != self.session_id:
            return self._drop("session_mismatch", message)
        delivery_id = message.get("delivery_id")
        if not isinstance(delivery_id, str):
            return self._drop("unknown_delivery", message)
        pending = self._pending.get(delivery_id)
        if pending is None:
            retired = self._retired.get(delivery_id)
            if retired == "accepted":
                return self._drop("duplicate_ack", message)
            if retired is not None:
                return self._drop("stale_frame", message)
            return self._drop("unknown_delivery", message)
        if receive_host_ns > pending["expires_host_ns"]:
            # expire() emits the missing receipt once, including when a late ack arrives first.
            return self._drop("stale_frame", message)
        for field, reason in (
            ("frame_id", "frame_mismatch"),
            ("destination", "destination_mismatch"),
            ("participant", "participant_mismatch"),
            ("camera", "camera_mismatch"),
            ("command_time_ns", "command_time_mismatch"),
        ):
            if message.get(field) != pending[field]:
                return self._drop(reason, message)
        if not self._proof_matches(message.get("probe"), pending):
            return self._drop("render_probe_mismatch", message)
        if not _integer(message.get("display_time_ns")) or not isinstance(
            message.get("display_clock_id"), str
        ):
            return self._drop("invalid_display_clock", message)
        source_epoch = message.get("source_epoch")
        sequence = message.get("sequence")
        if (
            type(source_epoch) is not int
            or type(sequence) is not int
            or source_epoch < 0
            or sequence < 0
        ):
            return self._drop("invalid_ack_sequence", message)
        participant = pending["participant"]
        latest = self._ack_ordering.get(participant)
        if latest is not None:
            latest_epoch, latest_sequence = latest
            if source_epoch < latest_epoch or (
                source_epoch == latest_epoch and sequence <= latest_sequence
            ):
                return self._drop("stale_ack_sequence", message)
        self._ack_ordering[participant] = (source_epoch, sequence)
        del self._pending[delivery_id]
        self._retire(delivery_id, "accepted")
        data = {
            key: message[key]
            for key in (
                "frame_id",
                "delivery_id",
                "destination",
                "participant",
                "camera",
                "command_time_ns",
                "display_time_ns",
                "display_clock_id",
                "source_epoch",
                "sequence",
                "probe",
            )
        }
        data.update(
            episode_id=pending["episode_id"],
            path=pending["path"],
            host_send_ns=pending["host_send_ns"],
            controller_receive_host_ns=receive_host_ns,
        )
        if receive_time_observation is not None:
            data["controller_receive_time_observation"] = receive_time_observation
        return {"status": "accepted", "reason": "", "data": data}
