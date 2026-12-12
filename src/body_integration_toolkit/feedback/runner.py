"""Thin dora event loops behind the ``nodes/feedback/`` entry points.

Every feedback node only subscribes to backend outputs and may emit an
acknowledgement that no control node waits for. Presentation conditions are
therefore chosen in the dataflow YAML alone, for example::

    - id: feedback_a_screen          # participant A: screen + haptics
      path: ../nodes/feedback/screen.py
      args: A --camera head_center
      inputs:
        camera_frame: delay_a/camera_frame   # backend -> delay -> feedback_a
        body_state: body/body_state
    - id: feedback_a_haptic
      path: ../nodes/feedback/haptic.py
      args: A --headless
      inputs:
        haptic_stimulus: contact/haptic_stimulus
        body_state: body/body_state
    - id: feedback_b_screen          # participant B: screen only
      path: ../nodes/feedback/screen.py
      args: B --stereo head_left,head_right --ack
      inputs:
        camera_frame: body/camera_frame
        body_state: body/body_state
      outputs: [feedback_ack]

A no-visual-feedback condition simply omits the screen node, or runs it with
``--headless`` to record explicit ``not_presented`` receipts.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from time import monotonic_ns
from typing import Any

from ..transport import arrow_packet, decode_arrow_packet
from ..workflow.dora_io import is_timeout_event
from ..workflow.messages import require_envelope
from .base import (
    BODY_STATE_MESSAGE,
    CAMERA_FRAME_MESSAGE,
    HOST_MONOTONIC_CLOCK,
    Feedback,
    FeedbackConfig,
    NullFeedback,
    PresentationReceipt,
    feedback_ack_payload,
)
from .haptic import (
    HAPTIC_ACK_MESSAGE,
    HAPTIC_STIMULUS_MESSAGE,
    HapticChannelGate,
    HapticFeedback,
    HapticReceipt,
    HapticStimulus,
    open_haptic_device,
)
from .hmd import HmdFeedback, HmdFeedbackConfig, XrAdapter, open_xr_adapter
from .screen import (
    ScreenFeedbackRuntime,
    frame_metadata,
    frame_rgb,
    open_screen_feedback,
)

_TRUE = {"1", "true", "on", "yes"}
_FALSE = {"0", "false", "off", "no", ""}


def _flag(environ: Mapping[str, str], name: str) -> bool:
    raw = environ.get(name, "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f"{name} must be a boolean flag, received {raw!r}")


def _size(raw: str) -> tuple[int, int]:
    width, _, height = raw.lower().partition("x")
    return int(width), int(height)


def parse_feedback_args(
    argv: Sequence[str], environ: Mapping[str, str], *, modality: str
) -> FeedbackConfig:
    """Read a feedback node configuration from arguments, then BIT_FEEDBACK_* vars."""
    parser = argparse.ArgumentParser(prog=f"feedback/{modality}")
    parser.add_argument("participant", nargs="?")
    parser.add_argument("--participant", dest="participant_option")
    parser.add_argument("--camera")
    parser.add_argument("--stereo", help="LEFT,RIGHT camera IDs")
    parser.add_argument("--destination")
    parser.add_argument("--image-size", help="WIDTHxHEIGHT")
    parser.add_argument("--clock-id")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--ack", action="store_true")
    args = parser.parse_args(list(argv))
    participant = (
        args.participant_option
        or args.participant
        or environ.get("BIT_FEEDBACK_PARTICIPANT", "")
    )
    if not participant:
        parser.error(
            "a participant ID is required (argument or BIT_FEEDBACK_PARTICIPANT)"
        )
    stereo_raw = args.stereo or environ.get("BIT_FEEDBACK_STEREO")
    stereo = None
    if stereo_raw:
        parts = [part.strip() for part in stereo_raw.split(",")]
        if len(parts) != 2 or not all(parts):
            parser.error("--stereo needs LEFT,RIGHT camera IDs")
        stereo = (parts[0], parts[1])
    if modality == "hmd" and stereo is None:
        stereo = ("head_left", "head_right")
    size_raw = args.image_size or environ.get("BIT_FEEDBACK_IMAGE_SIZE")
    return FeedbackConfig(
        participant_id=participant,
        modality=modality,
        camera_id=args.camera or environ.get("BIT_FEEDBACK_CAMERA") or "head_center",
        destination=args.destination or environ.get("BIT_FEEDBACK_DESTINATION", ""),
        headless=args.headless or _flag(environ, "BIT_FEEDBACK_HEADLESS"),
        stereo_camera_ids=stereo,
        image_size=_size(size_raw) if size_raw else (672, 376),
        emit_ack=args.ack or _flag(environ, "BIT_FEEDBACK_ACK"),
        clock_id=(
            args.clock_id
            or environ.get("BIT_FEEDBACK_CLOCK_ID")
            or HOST_MONOTONIC_CLOCK
        ),
    )


def _dora_node(node: Any | None) -> Any:
    if node is not None:
        return node
    from dora import Node

    return Node()


def _events(node: Any, timeout_s: Callable[[], float]):
    """Yield ``(port, payload_value)`` inputs and ``(None, None)`` on idle timeouts."""
    while True:
        event = node.next(timeout=timeout_s())
        if event is None:
            return
        if is_timeout_event(event):
            yield None, None
            continue
        kind = event.get("type")
        if kind in {"STOP", "ERROR"}:
            return
        if kind == "INPUT":
            yield str(event.get("id")), event["value"]


def _visual_loop(
    node: Any,
    *,
    on_frame: Callable[[dict[str, Any]], PresentationReceipt | None],
    on_state: Callable[[dict[str, Any]], None],
    on_idle: Callable[[], None],
    emit_ack: bool,
    refresh_interval_s: float,
) -> None:
    dataflow_id = str(node.dataflow_id())
    for port, value in _events(node, lambda: refresh_interval_s):
        if port is None:
            on_idle()
        elif port == "camera_frame":
            frame = require_envelope(
                decode_arrow_packet(value, binary_key="png"),
                CAMERA_FRAME_MESSAGE,
                dataflow_id,
            )
            receipt = on_frame(frame)
            if receipt is not None and emit_ack:
                payload = feedback_ack_payload(receipt, dataflow_id=dataflow_id)
                node.send_output("feedback_ack", arrow_packet(payload))
        elif port == "body_state":
            on_state(
                require_envelope(
                    decode_arrow_packet(value), BODY_STATE_MESSAGE, dataflow_id
                )
            )


def run_screen_feedback_node(
    config: FeedbackConfig,
    *,
    node: Any | None = None,
    feedback: Feedback | None = None,
    refresh_interval_s: float = 0.1,
) -> ScreenFeedbackRuntime:
    """Present one participant's camera view until the dataflow stops.

    Inputs ``camera_frame`` and ``body_state``; optional output ``feedback_ack``.
    When the participant closes the window, presentation continues as explicit
    ``not_presented`` receipts instead of stopping the dataflow.
    """
    node = _dora_node(node)
    runtime = ScreenFeedbackRuntime(
        config, feedback if feedback is not None else open_screen_feedback(config)
    )

    def poll_surface() -> None:
        poll = getattr(runtime.feedback, "poll", None)
        if callable(poll) and poll():
            runtime.feedback.close()
            runtime.feedback = NullFeedback(config, reason="window_closed")

    def frame(frame_message: dict[str, Any]) -> PresentationReceipt | None:
        poll_surface()
        return runtime.on_camera_frame(frame_message)

    def state(body_state: dict[str, Any]) -> None:
        poll_surface()
        runtime.on_body_state(body_state)

    def idle() -> None:
        poll_surface()
        runtime.refresh()

    try:
        _visual_loop(
            node,
            on_frame=frame,
            on_state=state,
            on_idle=idle,
            emit_ack=config.emit_ack,
            refresh_interval_s=refresh_interval_s,
        )
    finally:
        runtime.close()
    return runtime


def run_hmd_feedback_node(
    config: FeedbackConfig,
    *,
    node: Any | None = None,
    adapter: XrAdapter | None = None,
    refresh_interval_s: float = 0.1,
) -> HmdFeedback:
    """Pair ``head_left``/``head_right`` frames and submit them to an XR adapter.

    Without an adapter and without ``--headless`` this raises
    ``XrRuntimeUnavailableError`` before subscribing to any input.
    """
    hmd_config = HmdFeedbackConfig.from_feedback_config(config)
    hmd = HmdFeedback(
        hmd_config, adapter if adapter is not None else open_xr_adapter(hmd_config)
    )
    node = _dora_node(node)

    def frame(message: dict[str, Any]) -> PresentationReceipt | None:
        camera_id = message.get("camera_id")
        if not isinstance(camera_id, str) or not hmd.accepts(camera_id):
            return None
        return hmd.present_camera(
            camera_id, frame_rgb(message), metadata=frame_metadata(message)
        )

    try:
        _visual_loop(
            node,
            on_frame=frame,
            on_state=hmd.present_state,
            on_idle=lambda: None,
            emit_ack=config.emit_ack,
            refresh_interval_s=refresh_interval_s,
        )
    finally:
        hmd.close()
    return hmd


def haptic_ack_payload(receipt: HapticReceipt, *, dataflow_id: str) -> dict[str, Any]:
    return {
        "message_type": HAPTIC_ACK_MESSAGE,
        "schema_version": 1,
        "dataflow_id": dataflow_id,
        "producer": f"feedback/haptic/{receipt.participant_id}",
        "receipt": receipt.to_dict(),
    }


def run_haptic_feedback_node(
    config: FeedbackConfig,
    *,
    node: Any | None = None,
    device: HapticFeedback | None = None,
    clock: Callable[[], int] = monotonic_ns,
    max_idle_s: float = 0.05,
) -> HapticChannelGate:
    """Apply live ``haptic_stimulus`` messages and cancel them on expiry.

    ``clock`` must read the clock named by ``config.clock_id``. Stimuli for other
    participants on a shared topic are ignored; ``body_state`` is forwarded to the
    device for state-dependent rendering.
    """
    gate = HapticChannelGate(
        config.participant_id,
        device
        if device is not None
        else open_haptic_device(config.participant_id, headless=config.headless),
        clock_id=config.clock_id,
    )
    node = _dora_node(node)
    dataflow_id = str(node.dataflow_id())

    def timeout() -> float:
        deadline = gate.next_expiry_ns()
        if deadline is None:
            return max_idle_s
        return min(max_idle_s, max(0.0, (deadline - clock()) / 1e9))

    def emit(receipts: list[HapticReceipt]) -> None:
        if config.emit_ack:
            for receipt in receipts:
                payload = haptic_ack_payload(receipt, dataflow_id=dataflow_id)
                node.send_output("feedback_ack", arrow_packet(payload))

    try:
        for port, value in _events(node, timeout):
            if port == "haptic_stimulus":
                message = require_envelope(
                    decode_arrow_packet(value), HAPTIC_STIMULUS_MESSAGE, dataflow_id
                )
                stimulus = HapticStimulus.from_dict(message["stimulus"])
                if stimulus.participant_id == config.participant_id:
                    emit([gate.submit(stimulus, now_ns=clock())])
            elif port == "body_state":
                gate.device.present_state(
                    require_envelope(
                        decode_arrow_packet(value), BODY_STATE_MESSAGE, dataflow_id
                    )
                )
            emit(gate.expire(now_ns=clock()))
    finally:
        gate.close(now_ns=clock())
    return gate
