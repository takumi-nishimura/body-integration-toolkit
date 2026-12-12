"""Reusable dora-boundary runner for participant-side LeRobot policies."""

from __future__ import annotations

from time import monotonic_ns
from typing import Any

from ..scenario import Experiment
from ..transport import arrow_packet, decode_arrow_packet
from ..workflow.messages import require_envelope
from ..workflow.trial import CONTROL_MESSAGE
from .base import policy_producer
from .lerobot import LeRobotParticipantPolicy, LeRobotPolicyConfig


def policy_spec(ex: Experiment, participant: str) -> dict:
    spec = (ex.config.get("participants") or {}).get(participant, {}).get("policy")
    if spec is None:
        raise ValueError(f"Participant {participant!r} does not configure a policy")
    if spec.get("type", "lerobot") != "lerobot":
        raise ValueError(f"Participant {participant!r} policy is not lerobot")
    return spec


def run_lerobot_node(node: Any, ex: Experiment, participant: str) -> None:
    """Observe camera/body inputs and emit participant poses on trial ticks."""
    spec = policy_spec(ex, participant)
    dataflow_id = str(node.dataflow_id())
    policy = LeRobotParticipantPolicy(
        LeRobotPolicyConfig(
            participant_id=participant,
            checkpoint=spec["checkpoint"],
            arm_ids=tuple(ex.arm_ids),
            observations=tuple(
                spec.get("observations", ("camera_frame", "body_state"))
            ),
            device=spec.get("device"),
            policy_type=spec.get("policy_type"),
        )
    )
    producer = policy_producer(
        policy,
        ex.arm_ids,
        dataflow_id=dataflow_id,
        session_clock_id=ex.session_clock_id,
    )
    policy.connect()
    while True:
        event = node.next()
        if event is None or event["type"] in {"STOP", "ERROR", "INPUT_CLOSED"}:
            return
        if event["type"] != "INPUT":
            continue
        if event["id"] == "camera_frame":
            policy.observe(
                camera_frame=decode_arrow_packet(event["value"], binary_key="png")
            )
        elif event["id"] == "body_state":
            policy.observe(body_state=decode_arrow_packet(event["value"]))
        elif event["id"] == "trial_control":
            observed_ns = monotonic_ns()
            control = require_envelope(
                decode_arrow_packet(event["value"]), CONTROL_MESSAGE, dataflow_id
            )
            pose = producer.handle_control(control, tick_host_ns=observed_ns)
            if pose is not None:
                node.send_output("participant_pose", arrow_packet(pose))
            if control.get("control_kind") == "session_end":
                return
