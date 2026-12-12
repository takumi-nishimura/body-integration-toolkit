"""Serialization of control decisions, measurements and dispatch receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from .contracts import BodyState, SendResult


def not_sent(frame: dict, arm: str, reason: str, command_id: int | None) -> dict:
    return {
        "command_id": command_id,
        "target_id": arm,
        "attempt_tick": frame["tick"],
        "time_ns": frame["time_ns"],
        "decision_ns": frame["decision_ns"],
        "attempted": False,
        "outcome": "not_sent",
        "reason": reason,
        "accepted_target": None,
        "command_space": None,
        "sent_values": None,
        "sent_time_ns": None,
        "exception": None,
    }


def send_payload(
    frame: dict,
    arm: str,
    command_id: int,
    result: SendResult | None,
    outcome: str,
    reason: str,
    exception: Mapping | None,
    *,
    attempted: bool = True,
) -> dict:
    fields = asdict(result) if result is not None else {}
    accepted = fields.get("accepted_target")
    payload = {
        "command_id": command_id,
        "target_id": arm,
        "attempt_tick": frame["tick"],
        "time_ns": frame["time_ns"],
        "decision_ns": frame["decision_ns"],
        "attempted": attempted,
        "outcome": outcome,
        "reason": reason,
        "accepted_target": accepted,
        "command_space": fields.get("command_space"),
        "sent_values": fields.get("sent_values"),
        "sent_time_ns": frame["decision_ns"] if outcome == "accepted" else None,
        "exception": exception,
    }
    if fields.get("evidence"):
        payload["evidence"] = fields["evidence"]
    return payload


def hand_result_payload(
    frame: dict,
    arm: str,
    result,
    outcome: str,
    reason: str,
    exception: dict | None = None,
) -> dict:
    fields = asdict(result) if result is not None else {}
    return {
        "target_id": arm,
        "attempt_tick": frame["tick"],
        "time_ns": frame["time_ns"],
        "decision_ns": frame["decision_ns"],
        "attempted": result is not None or outcome != "not_sent",
        "outcome": outcome,
        "reason": reason,
        "command_space": fields.get("command_space"),
        "sent_values": fields.get("sent_values"),
        "actuator_space": fields.get("actuator_space"),
        "actuator_values": fields.get("actuator_values"),
        "sent_time_ns": frame["decision_ns"] if outcome == "accepted" else None,
        **(
            {"retry_at_physics_ns": result.retry_at_physics_ns}
            if outcome == "deferred"
            else {}
        ),
        "exception": exception,
    }


def legacy_command(result: dict) -> dict | None:
    if not result["attempted"] or result["outcome"] == "unknown":
        return None
    return {
        key: result[key]
        for key in (
            "accepted_target",
            "command_space",
            "sent_values",
            "reason",
            "command_id",
            "sent_time_ns",
            "outcome",
            "target_id",
            "attempt_tick",
        )
    }


def state_fields(state: BodyState | None) -> dict:
    return {
        "observed": asdict(state) if state is not None else None,
        "observed_time_ns": state.observed_time_ns if state is not None else None,
        "available_time_ns": state.available_time_ns if state is not None else None,
        "clock_id": state.clock_id if state is not None else None,
    }


def build_tick_record(
    frame: dict,
    mapped: dict,
    targets: dict[str, dict],
    hands: dict[str, dict],
    received_ns: int,
    finish_ns: int,
    host_send_intervals: dict[str, list[int]],
    fault: dict | None,
    backend_lifecycle_state: str,
) -> dict:
    record_frame = {
        key: value for key, value in frame.items() if key != "mapped_samples"
    }
    record = {
        **record_frame,
        "raw_inputs": frame["samples"],
        "samples": mapped,
        "targets": targets,
        "host_receive_ns": received_ns,
        "host_finish_ns": finish_ns,
        "host_send_intervals_ns": host_send_intervals,
        "control_fault": fault,
        "backend_lifecycle_state": backend_lifecycle_state,
    }
    if hands:
        record["hands"] = hands
    return record
