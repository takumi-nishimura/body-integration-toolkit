"""Reusable dora-boundary runners for the thin teleoperator node entry points."""

from __future__ import annotations

import os
from pathlib import Path
from time import monotonic_ns
from typing import Any

from .terminal import load_participant_script
from ..scenario import Experiment
from ..sources import require_mocap_frame
from ..sources.pose_envelope import ExperimentSampleMetadata
from ..transport import arrow_packet, decode_arrow_packet, decode_png
from ..workflow.body_server import BODY_STATE_MESSAGE, CAMERA_FRAME_MESSAGE
from ..workflow.dora_io import is_timeout_event
from ..workflow.messages import require_envelope
from ..workflow.trial import CONTROL_MESSAGE
from .keyboard import KeyboardTeleoperator, keyboard_teleoperator_producer
from .mocap import MocapTeleoperator, mocap_teleoperator_producer
from .xr_controller import (
    XrControllerConfig,
    XrControllerTeleoperator,
    xr_controller_producer,
)


def keyboard_window_enabled(script: Any, validation: Any, args: list[str], env) -> bool:
    raw = env.get("BIT_KEYBOARD_WINDOW", "").lower()
    if "--no-window" in args or raw in {"0", "false", "off", "headless"}:
        return False
    if "--window" in args or raw in {"1", "true", "on"}:
        return True
    return script is None and validation is None


def run_keyboard_node(node: Any, root: Path, argv: list[str], env=os.environ) -> None:
    """Run the focus-bound keyboard teleoperator behind a generic dora node object."""
    if not argv:
        raise ValueError(
            "Usage: teleop/keyboard.py PARTICIPANT [script.json] [--window|--no-window]"
        )
    participant, args = argv[0], argv[1:]
    script_args = [arg for arg in args if not arg.startswith("--")]
    script = load_participant_script(root / script_args[0]) if script_args else None
    injection = env.get("BIT_KEYBOARD_VALIDATION_EVENTS")
    validation = load_participant_script(root / injection) if injection else None
    ex = Experiment.load(root / env["BIT_CONFIG"])
    profile = ex.participant_profile(participant)
    dataflow_id = str(node.dataflow_id())
    window = None
    if keyboard_window_enabled(script, validation, args, env):
        from .participant_window import ParticipantWindow

        rig = ex.head_camera
        window = ParticipantWindow(
            participant=participant,
            destination="teleop-keyboard",
            camera=env.get("BIT_KEYBOARD_CAMERA", "head_center"),
            image_size=(rig.width, rig.height) if rig is not None else (672, 376),
            focus_on_open=script is None and validation is None,
        )
    grippers = tuple(arm.id for arm in ex.body.arms if arm.gripper is not None)
    teleop = KeyboardTeleoperator(
        participant,
        ex.arm_ids,
        dataflow_id=dataflow_id,
        period_ns=ex.config["period_ns"],
        linear_speed_m_s=profile.get("linear_speed_m_s", 0.10),
        angular_speed_rad_s=profile.get("angular_speed_rad_s", 0.50),
        scripted_events=script.events if script else (),
        script_identity=script.identity if script else None,
        validation_events=validation.events if validation else (),
        grippers=grippers,
        gripper_speed_fraction_s=profile.get("gripper_speed_fraction_s", 0.5),
        initial_opening_fractions=dict.fromkeys(grippers, 1.0),
        human_origin=(
            {
                "kind": "human_window",
                "window": "teleop_keyboard",
                "focus_required": True,
            }
            if validation is None
            else {**validation.identity, "kind": "automated_validation_injection"}
        ),
        window=window,
    )
    selected_camera = env.get("BIT_KEYBOARD_CAMERA", "head_center")

    def present(_body_state, camera_frame) -> None:
        if (
            window is None
            or camera_frame is None
            or camera_frame.get("camera_id") != selected_camera
        ):
            return
        window.present(decode_png(camera_frame["png"]), teleop.status_text())

    if window is not None:
        teleop.set_feedback_sink(present)
    producer = keyboard_teleoperator_producer(
        teleop,
        ex.arm_ids,
        dataflow_id=dataflow_id,
        session_clock_id=ex.session_clock_id,
    )
    teleop.connect()
    deadline = monotonic_ns()
    try:
        while True:
            event = node.next(timeout=max(0.0, (deadline - monotonic_ns()) / 1e9))
            if event is not None and is_timeout_event(event):
                event = None
            if event is not None:
                observed_ns = monotonic_ns()
                if event["type"] in {"STOP", "ERROR", "INPUT_CLOSED"}:
                    return
                if event["type"] == "INPUT" and event["id"] == "trial_control":
                    control = require_envelope(
                        decode_arrow_packet(event["value"]),
                        CONTROL_MESSAGE,
                        dataflow_id,
                    )
                    pose = producer.handle_control(control, tick_host_ns=observed_ns)
                    if pose is not None:
                        node.send_output("participant_pose", arrow_packet(pose))
                    if control.get("control_kind") == "session_end":
                        return
                elif event["type"] == "INPUT" and event["id"] == "camera_frame":
                    frame = require_envelope(
                        decode_arrow_packet(event["value"], binary_key="png"),
                        CAMERA_FRAME_MESSAGE,
                        dataflow_id,
                    )
                    teleop.send_feedback(camera_frame=frame)
                elif event["type"] == "INPUT" and event["id"] == "body_state":
                    state = decode_arrow_packet(event["value"])
                    if state.get("message_type") == BODY_STATE_MESSAGE:
                        teleop.send_feedback(body_state=state)
            now = monotonic_ns()
            if now >= deadline:
                teleop.poll_input()
                deadline = now + teleop.period_ns
            for request in teleop.consume_trial_requests():
                node.send_output("trial_request", arrow_packet(request))
    finally:
        teleop.disconnect()


def mocap_spec(ex: Experiment, participant: str) -> dict:
    spec = (
        (ex.config.get("participants") or {}).get(participant, {}).get("teleoperator")
    )
    if spec is None:
        raise ValueError(
            f"Participant {participant!r} does not configure a mocap teleoperator"
        )
    return spec


def run_mocap_node(node: Any, ex: Experiment, participant: str) -> None:
    """Run shared-frame extraction and participant-pose emission for one participant."""
    dataflow_id = str(node.dataflow_id())
    teleop = MocapTeleoperator.from_mapping(participant, mocap_spec(ex, participant))
    producer = mocap_teleoperator_producer(
        teleop,
        dataflow_id=dataflow_id,
        session_clock_id=ex.session_clock_id,
        sample_decorator=ExperimentSampleMetadata.optional(ex, participant),
    )
    teleop.connect()
    while True:
        event = node.next()
        if event is None or event["type"] in {"STOP", "ERROR", "INPUT_CLOSED"}:
            return
        if event["type"] != "INPUT":
            continue
        observed_ns = monotonic_ns()
        if event["id"] == "mocap_frame":
            frame = require_mocap_frame(
                decode_arrow_packet(event["value"]), dataflow_id
            )
            teleop.ingest_frame(frame, available_time_ns=observed_ns)
        elif event["id"] == "trial_control":
            control = require_envelope(
                decode_arrow_packet(event["value"]), CONTROL_MESSAGE, dataflow_id
            )
            pose = producer.handle_control(control, tick_host_ns=observed_ns)
            if pose is not None:
                node.send_output("participant_pose", arrow_packet(pose))
            if control.get("control_kind") == "session_end":
                return


def run_xr_controller_node(node: Any, ex: Experiment, participant: str) -> None:
    """Run the runtime-neutral XR adapter; missing runtimes fail at connect."""
    dataflow_id = str(node.dataflow_id())
    teleop = XrControllerTeleoperator(XrControllerConfig(participant_id=participant))
    producer = xr_controller_producer(
        teleop, dataflow_id=dataflow_id, session_clock_id=ex.session_clock_id
    )
    teleop.connect()
    while True:
        event = node.next()
        if event is None or event["type"] in {"STOP", "ERROR", "INPUT_CLOSED"}:
            return
        if event["type"] != "INPUT" or event["id"] != "trial_control":
            continue
        observed_ns = monotonic_ns()
        control = require_envelope(
            decode_arrow_packet(event["value"]), CONTROL_MESSAGE, dataflow_id
        )
        pose = producer.handle_control(control, tick_host_ns=observed_ns)
        if pose is not None:
            node.send_output("participant_pose", arrow_packet(pose))
        if control.get("control_kind") == "session_end":
            return
