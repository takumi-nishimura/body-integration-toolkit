import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from body_integration_toolkit.feedback import (
    FeedbackConfig,
    HapticChannelGate,
    HapticStimulus,
    HmdFeedback,
    HmdFeedbackConfig,
    MockHapticFeedback,
    NullFeedback,
    NullXrAdapter,
    OverviewScreenFeedback,
    PresentationReceipt,
    ScreenFeedbackRuntime,
    StereoPairError,
    XrRuntimeUnavailableError,
    feedback_ack_payload,
)
from body_integration_toolkit.feedback import runner
from body_integration_toolkit.feedback.base import frame_digest
from body_integration_toolkit.feedback.haptic import (
    HapticDeviceUnavailableError,
    open_haptic_device,
)
from body_integration_toolkit.feedback.hmd import open_xr_adapter
from body_integration_toolkit.feedback.layout import (
    body_status_lines,
    compose_quad,
    fit_image,
    nearest_resize,
    quad_panels,
    wrap_status_lines,
)
from body_integration_toolkit.feedback.screen import FeedbackMessageError

ROOT = Path(__file__).resolve().parents[1]
NODES = ("screen", "hmd", "haptic")


def _rgb(seed: int, shape=(6, 8)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (*shape, 3), dtype=np.uint8)


def _frame(camera: str, rgb: np.ndarray, *, tick: int = 0, **extra) -> dict:
    return {
        "message_type": "camera_frame",
        "schema_version": 1,
        "dataflow_id": "flow",
        "producer": "backend",
        "camera_id": camera,
        "episode_id": "ep",
        "tick": tick,
        "capture_id": f"ep/{tick}",
        "frame_id": f"ep/{tick}/{camera}",
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "rgb_sha256": frame_digest(rgb),
        "rgb": rgb,
        **extra,
    }


def _body_state(lifecycle: str = "ENABLED") -> dict:
    return {
        "message_type": "body_state",
        "schema_version": 1,
        "dataflow_id": "flow",
        "producer": "backend",
        "states": {"left": {"pose": {"position": [0.1, 0.2, 0.3]}}},
        "hand_states": {"left": {"opening_fraction": 0.5}},
        "lifecycle_state": lifecycle,
    }


class RecordingFeedback:
    """A Feedback fake that keeps every presented frame and state."""

    def __init__(self, config: FeedbackConfig) -> None:
        self.config = config
        self.frames: list[tuple[str, np.ndarray, dict]] = []
        self.states: list[dict] = []
        self.closed = False

    def present_camera(self, camera_id, rgb, *, metadata=None):
        meta = dict(metadata or {})
        self.frames.append((camera_id, rgb, meta))
        return PresentationReceipt(
            participant_id=self.config.participant_id,
            modality="screen",
            destination=self.config.destination,
            camera_id=camera_id,
            presented=True,
            method="recording",
            presented_time_ns=len(self.frames),
            swap_completed=True,
            frame_digest=frame_digest(rgb),
            frame_id=meta.get("frame_id"),
            matches_payload=True,
            metadata=meta,
        )

    def present_state(self, body_state):
        self.states.append(body_state)

    def close(self):
        self.closed = True


# --- configuration and receipts -------------------------------------------------


def test_feedback_config_defaults_and_rejects_invalid_values():
    config = FeedbackConfig(participant_id="A")
    assert config.destination == "participant-a"
    assert config.camera_ids == ("head_center",)
    stereo = FeedbackConfig("B", stereo_camera_ids=("head_left", "head_right"))
    assert stereo.camera_ids == ("head_left", "head_right")
    with pytest.raises(ValueError, match="modality"):
        FeedbackConfig("A", modality="smell")
    with pytest.raises(ValueError, match="participant_id"):
        FeedbackConfig("")
    with pytest.raises(ValueError, match="distinct"):
        FeedbackConfig("A", stereo_camera_ids=("head_left", "head_left"))
    with pytest.raises(ValueError, match="image_size"):
        FeedbackConfig("A", image_size=(0, 10))


def test_null_feedback_returns_an_explicit_not_presented_receipt():
    config = FeedbackConfig("A", headless=True)
    feedback = NullFeedback(config, clock=lambda: 42)
    rgb = _rgb(1)
    receipt = feedback.present_camera("head_center", rgb, metadata={"frame_id": "f"})
    assert receipt.presented is False and receipt.swap_completed is False
    assert receipt.method == "not_presented" and receipt.reason == "headless"
    assert receipt.frame_digest == frame_digest(rgb)
    assert receipt.frame_id == "f" and receipt.presented_time_ns == 42
    assert receipt.clock_id == config.clock_id
    feedback.present_state({"lifecycle_state": "ENABLED"})
    assert feedback.latest_state == {"lifecycle_state": "ENABLED"}


def test_presented_receipt_requires_a_completed_swap():
    with pytest.raises(ValueError, match="swap"):
        PresentationReceipt("A", "screen", "d", "c", True, "m", 1, False, "x")


# --- screen runtime -------------------------------------------------------------


def test_screen_runtime_filters_by_camera_and_presents_matching_frames():
    config = FeedbackConfig("A", camera_id="head_left")
    feedback = RecordingFeedback(config)
    runtime = ScreenFeedbackRuntime(config, feedback)

    assert runtime.on_camera_frame(_frame("head_right", _rgb(1))) is None
    assert runtime.on_camera_frame(_frame("head_center", _rgb(2))) is None
    rgb = _rgb(3)
    receipt = runtime.on_camera_frame(_frame("head_left", rgb, tick=7))

    assert runtime.frames_ignored == 2 and runtime.frames_presented == 1
    assert receipt is not None and receipt.camera_id == "head_left"
    assert receipt.frame_id == "ep/7/head_left"
    assert len(feedback.frames) == 1
    np.testing.assert_array_equal(feedback.frames[0][1], rgb)
    assert list(runtime.receipts) == [receipt]


def test_screen_runtime_updates_status_from_body_state():
    config = FeedbackConfig("A")
    feedback = RecordingFeedback(config)
    runtime = ScreenFeedbackRuntime(config, feedback)
    assert "waiting for head_center" in runtime.status_text()

    runtime.on_body_state(_body_state("ENABLED"))
    runtime.on_camera_frame(_frame("head_center", _rgb(1), tick=3))
    status = feedback.frames[-1][2]["status_text"]
    assert "head_center  ep tick 3" in status
    assert "body ENABLED" in status
    assert "left (0.100,0.200,0.300)" in status and "left grip 0.50" in status
    assert feedback.states[-1]["lifecycle_state"] == "ENABLED"

    runtime.on_body_state(_body_state("FAULT"))
    refreshed = runtime.refresh()
    assert refreshed is not None and refreshed.metadata["refresh"] is True
    assert "body FAULT" in feedback.frames[-1][2]["status_text"]


def test_screen_runtime_decodes_png_into_null_feedback_receipts():
    pytest.importorskip("PIL")
    from body_integration_toolkit.transport import encode_png

    config = FeedbackConfig("B", headless=True)
    runtime = ScreenFeedbackRuntime(config, NullFeedback(config))
    rgb = _rgb(5, (12, 16))
    frame = _frame("head_center", rgb)
    del frame["rgb"]
    frame["png"] = encode_png(rgb)

    receipt = runtime.on_camera_frame(frame)
    assert receipt is not None
    assert receipt.presented is False and receipt.method == "not_presented"
    assert receipt.frame_digest == frame_digest(rgb)
    assert "png" not in receipt.metadata and "rgb" not in receipt.metadata
    assert receipt.destination == "participant-b"


def test_screen_runtime_rejects_pixels_that_contradict_the_announced_evidence():
    config = FeedbackConfig("A")
    runtime = ScreenFeedbackRuntime(config, RecordingFeedback(config))
    bad_digest = _frame("head_center", _rgb(1))
    bad_digest["rgb_sha256"] = "0" * 64
    with pytest.raises(FeedbackMessageError, match="rgb_sha256"):
        runtime.on_camera_frame(bad_digest)
    bad_size = _frame("head_center", _rgb(1))
    bad_size["width"] += 1
    with pytest.raises(FeedbackMessageError, match="width"):
        runtime.on_camera_frame(bad_size)


def test_delayed_frames_pass_their_stimulus_metadata_through_unchanged():
    config = FeedbackConfig("A")
    feedback = RecordingFeedback(config)
    runtime = ScreenFeedbackRuntime(config, feedback)
    delay = {
        "producer": "delay_a",
        "stimulus_delay_ns": 120_000_000,
        "delay_release_time_ns": 9_000_000_000,
    }
    # A delayed frame from an old tick arrives with no control-loop state at all.
    old = runtime.on_camera_frame(_frame("head_center", _rgb(1), tick=2, **delay))
    new = runtime.on_camera_frame(_frame("head_center", _rgb(2), tick=1, **delay))

    assert old is not None and new is not None
    for receipt in (old, new):
        for key, value in delay.items():
            assert receipt.metadata[key] == value
    ack = feedback_ack_payload(new, dataflow_id="flow")
    assert ack["message_type"] == "feedback_ack" and ack["tick"] == 1
    assert ack["receipt"]["metadata"]["stimulus_delay_ns"] == 120_000_000
    assert "status_text" not in ack["receipt"]["metadata"]


def test_stereo_screen_presents_side_by_side_pairs_from_one_capture():
    config = FeedbackConfig("A", stereo_camera_ids=("head_left", "head_right"))
    feedback = RecordingFeedback(config)
    runtime = ScreenFeedbackRuntime(config, feedback)
    left, right = _rgb(1), _rgb(2)
    delay = {"stimulus_delay_ns": 40_000_000, "producer": "delay_a"}

    assert runtime.on_camera_frame(_frame("head_left", left, tick=4, **delay)) is None
    receipt = runtime.on_camera_frame(_frame("head_right", right, tick=4, **delay))

    assert receipt is not None and receipt.camera_id == "head_left+head_right"
    np.testing.assert_array_equal(feedback.frames[0][1], np.hstack((left, right)))
    assert receipt.metadata["left"]["frame_id"] == "ep/4/head_left"
    assert receipt.metadata["stimulus_delay_ns"] == 40_000_000
    assert receipt.metadata["producer"] == "delay_a"
    assert "rgb_sha256" not in receipt.metadata
    assert receipt.metadata["left"]["rgb_sha256"] == frame_digest(left)
    assert receipt.metadata["right"]["rgb_sha256"] == frame_digest(right)


def test_overview_screen_tiles_four_views_into_one_presentation():
    config = FeedbackConfig("A")
    inner = RecordingFeedback(config)
    quad = OverviewScreenFeedback(inner, cell_size=(8, 6))
    receipt = quad.present_camera(
        "head_left", _rgb(1), metadata={"frame_id": "ep/0/head_left"}
    )
    mosaic = inner.frames[-1][1]
    assert mosaic.shape == (12, 16, 3)
    np.testing.assert_array_equal(mosaic[6:12, 0:8], _rgb(1))
    assert receipt.metadata["panels"]["head_left"] == "ep/0/head_left"
    assert receipt.metadata["panels"]["overview"] is None
    with pytest.raises(ValueError):
        quad.present_camera("wrist", _rgb(1))


def test_layout_helpers_match_the_legacy_display_geometry():
    assert fit_image((720, 472), (672, 376), 48) == (24, 72, 672, 376)
    panels = list(quad_panels(800, 600, 20, 40, [(16, 10), (4, 3), (4, 3), (4, 3)]))
    assert [index for index, _view, _bar in panels] == [0, 1, 2, 3]
    assert all(view[1] >= 40 for _index, view, _bar in panels)
    assert len(list(quad_panels(800, 600, 20, 40, [(4, 3)] * 4, selected=2))) == 1
    assert wrap_status_lines("ab\nc\u00e9", 100, lambda _c: 10) == ["ab", "c?"]
    assert nearest_resize(_rgb(1, (4, 4)), 2, 2).shape == (2, 2, 3)
    assert body_status_lines(None) == []
    assert compose_quad({}, cell_size=(2, 2)).shape == (4, 4, 3)


# --- HMD -----------------------------------------------------------------------


def test_hmd_pairs_left_and_right_eyes_by_capture():
    config = HmdFeedbackConfig("A", headless=True)
    hmd = HmdFeedback(config, NullXrAdapter(clock=lambda: 5))
    left, right = _rgb(1), _rgb(2)

    assert hmd.accepts("head_left") and hmd.accepts("head_right")
    assert not hmd.accepts("head_center")
    meta_l = {"capture_id": "ep/1", "frame_id": "ep/1/head_left"}
    meta_r = {"capture_id": "ep/1", "frame_id": "ep/1/head_right"}
    assert hmd.present_camera("head_left", left, metadata=meta_l) is None
    receipt = hmd.present_camera("head_right", right, metadata=meta_r)

    assert receipt is not None and receipt.modality == "hmd"
    assert receipt.camera_id == "head_left+head_right"
    assert receipt.presented is False and receipt.method == "not_presented"
    assert receipt.metadata["left_digest"] == frame_digest(left)
    assert receipt.metadata["right_digest"] == frame_digest(right)


def test_hmd_never_pairs_eyes_from_different_captures():
    hmd = HmdFeedback(HmdFeedbackConfig("A"), NullXrAdapter())
    hmd.present_camera("head_left", _rgb(1), metadata={"capture_id": "ep/1"})
    # The right eye of capture 1 was lost; capture 2 must not reuse the old left.
    assert (
        hmd.present_camera("head_right", _rgb(2), metadata={"capture_id": "ep/2"})
        is None
    )
    assert hmd.pairer.dropped_captures == 1
    pair = hmd.present_camera("head_left", _rgb(3), metadata={"capture_id": "ep/2"})
    assert pair is not None and pair.frame_id == "ep/2"
    with pytest.raises(StereoPairError, match="already presented"):
        hmd.present_camera("head_left", _rgb(3), metadata={"capture_id": "ep/2"})
    with pytest.raises(StereoPairError, match="not part"):
        hmd.present_camera("head_center", _rgb(3), metadata={"capture_id": "ep/3"})


def test_hmd_rejects_mismatched_eye_sizes_and_missing_capture():
    hmd = HmdFeedback(HmdFeedbackConfig("A"), NullXrAdapter())
    hmd.present_camera("head_left", _rgb(1, (4, 4)), metadata={"capture_id": "c"})
    with pytest.raises(StereoPairError, match="differ in size"):
        hmd.present_camera("head_right", _rgb(1, (4, 6)), metadata={"capture_id": "c"})
    with pytest.raises(StereoPairError, match="capture_id"):
        hmd.present_camera("head_left", _rgb(1), metadata={})


def test_hmd_rejects_eye_pixels_that_contradict_the_announced_evidence():
    hmd = HmdFeedback(HmdFeedbackConfig("A"), NullXrAdapter())
    rgb = _rgb(1)
    bad_digest = {"capture_id": "c", "rgb_sha256": "0" * 64}
    with pytest.raises(StereoPairError, match="rgb_sha256"):
        hmd.present_camera("head_left", rgb, metadata=bad_digest)
    bad_size = {"capture_id": "c", "width": rgb.shape[1] + 1}
    with pytest.raises(StereoPairError, match="width"):
        hmd.present_camera("head_left", rgb, metadata=bad_size)


def test_hmd_rejects_eyes_whose_episode_identity_disagrees_within_one_capture():
    hmd = HmdFeedback(HmdFeedbackConfig("A"), NullXrAdapter())
    left = {"capture_id": "c", "episode_id": "ep", "tick": 1, "dataflow_id": "flow"}
    right = {**left, "tick": 2}
    hmd.present_camera("head_left", _rgb(1), metadata=left)
    with pytest.raises(StereoPairError, match="tick"):
        hmd.present_camera("head_right", _rgb(2), metadata=right)


def test_hmd_without_a_connected_xr_runtime_fails_explicitly():
    config = HmdFeedbackConfig(
        "A", left_camera_id="zed_left", right_camera_id="zed_right"
    )
    with pytest.raises(XrRuntimeUnavailableError, match="undecided"):
        open_xr_adapter(config)
    with pytest.raises(XrRuntimeUnavailableError):
        HmdFeedback(config, None)
    with pytest.raises(XrRuntimeUnavailableError):
        runner.run_hmd_feedback_node(FeedbackConfig("A", modality="hmd"))
    assert isinstance(
        open_xr_adapter(HmdFeedbackConfig("A", headless=True)), NullXrAdapter
    )
    with pytest.raises(ValueError, match="distinct"):
        HmdFeedbackConfig("A", left_camera_id="x", right_camera_id="x")
    with pytest.raises(ValueError, match="left_camera_id"):
        HmdFeedbackConfig("A", left_camera_id="", right_camera_id="x")


# --- haptics -------------------------------------------------------------------


def _stimulus(kind: str = "vibration", **overrides: Any) -> HapticStimulus:
    values_by_kind: dict[str, dict[str, Any]] = {
        "force": {"vector_n": [0.0, 0.0, -1.5], "frame_id": "left_hand"},
        "vibration": {"amplitude": 0.4, "frequency_hz": 180.0},
        "contact": {"in_contact": True, "location": "left_index"},
    }
    fields: dict[str, Any] = {
        "participant_id": "A",
        "device_id": "glove_left",
        "kind": kind,
        "values": values_by_kind.get(kind, values_by_kind["vibration"]),
        "issued_time_ns": 1_000,
        "expires_time_ns": 2_000,
        "clock_id": "host_monotonic",
        "stimulus_id": f"{kind}-1",
    }
    return HapticStimulus(**{**fields, **overrides})


@pytest.mark.parametrize("kind", ["force", "vibration", "contact"])
def test_haptic_stimulus_round_trips_each_kind(kind):
    stimulus = _stimulus(kind)
    assert HapticStimulus.from_dict(stimulus.to_dict()) == stimulus


def test_haptic_stimulus_defaults_to_the_host_clock_with_the_required_fields():
    stimulus = HapticStimulus(
        participant_id="A",
        device_id="glove_left",
        kind="contact",
        values={"in_contact": True},
        issued_time_ns=1,
        expires_time_ns=2,
    )
    assert stimulus.clock_id == "host_monotonic"
    with pytest.raises(ValueError, match="unknown"):
        HapticStimulus.from_dict({**stimulus.to_dict(), "vector": [0, 0, 1]})
    incomplete = stimulus.to_dict()
    del incomplete["expires_time_ns"]
    with pytest.raises(ValueError, match="missing"):
        HapticStimulus.from_dict(incomplete)


@pytest.mark.parametrize(
    ("kind", "values", "match"),
    [
        ("force", 1.5, "bare scalar"),
        ("vibration", 0.4, "bare scalar"),
        ("force", {"amplitude": 0.4, "frequency_hz": 100.0}, "missing"),
        (
            "vibration",
            {"amplitude": 0.4, "frequency_hz": 100.0, "in_contact": True},
            "does not accept",
        ),
        ("contact", {"in_contact": 1}, "boolean"),
        ("force", {"vector_n": [0.0, 1.0], "frame_id": "h"}, "three components"),
        ("force", {"vector_n": [0.0, float("nan"), 0.0], "frame_id": "h"}, "finite"),
        ("force", {"vector_n": [True, 0.0, 0.0], "frame_id": "h"}, "real number"),
        ("vibration", {"amplitude": 1.5, "frequency_hz": 100.0}, r"\[0, 1\]"),
        ("vibration", {"amplitude": 0.5, "frequency_hz": 0.0}, "positive"),
    ],
)
def test_haptic_stimulus_rejects_merged_or_invalid_values(kind, values, match):
    with pytest.raises(ValueError, match=match):
        _stimulus(kind, values=values)


def test_haptic_stimulus_keeps_extension_kinds_structured():
    stimulus = HapticStimulus(
        participant_id="A",
        device_id="thermal_probe",
        kind="temperature",
        values={"celsius": 42.0, "location": "left_index"},
        issued_time_ns=1,
        expires_time_ns=2,
    )
    assert HapticStimulus.from_dict(stimulus.to_dict()) == stimulus
    with pytest.raises(ValueError, match="bare scalar"):
        _stimulus("temperature", device_id="thermal_probe", values=42.0)
    with pytest.raises(ValueError, match="finite"):
        _stimulus(
            "temperature",
            device_id="thermal_probe",
            values={"celsius": float("nan")},
        )


def test_haptic_stimulus_rejects_invalid_header_fields():
    with pytest.raises(ValueError, match="kind"):
        _stimulus(kind="")
    with pytest.raises(ValueError, match="later"):
        _stimulus(expires_time_ns=1_000)
    with pytest.raises(ValueError, match="device_id"):
        _stimulus(device_id="")


def test_haptic_gate_separates_channels_and_cancels_expired_stimuli():
    device = MockHapticFeedback()
    gate = HapticChannelGate("A", device, clock_id="host_monotonic")
    force = _stimulus("force", expires_time_ns=3_000)
    vibration = _stimulus("vibration", expires_time_ns=2_000)

    assert gate.submit(force, now_ns=1_500).delivered
    assert gate.submit(vibration, now_ns=1_500).delivered
    assert set(gate.active) == {("glove_left", "force"), ("glove_left", "vibration")}
    assert gate.next_expiry_ns() == 2_000

    expired = gate.expire(now_ns=2_000)
    assert [(r.kind, r.action) for r in expired] == [("vibration", "expired")]
    assert device.cancelled == [("glove_left", "vibration", 2_000)]
    assert set(gate.active) == {("glove_left", "force")}

    gate.close(now_ns=2_500)
    assert device.cancelled[-1] == ("glove_left", "force", 2_500) and device.closed


def test_haptic_gate_never_applies_stale_foreign_or_cross_clock_stimuli():
    device = MockHapticFeedback()
    gate = HapticChannelGate("A", device, clock_id="host_monotonic")
    cases = {
        "expired": (_stimulus(), 2_000),
        "not_yet_issued": (_stimulus(), 999),
        "foreign_participant": (_stimulus(participant_id="B"), 1_500),
        "clock_mismatch": (_stimulus(clock_id="session"), 1_500),
    }
    for reason, (stimulus, now) in cases.items():
        receipt = gate.submit(stimulus, now_ns=now)
        assert (receipt.action, receipt.reason, receipt.delivered) == (
            "rejected",
            reason,
            False,
        )
    assert device.applied == [] and gate.active == {}


def test_haptic_device_requires_an_explicit_headless_choice():
    with pytest.raises(HapticDeviceUnavailableError, match="headless"):
        open_haptic_device("A", headless=False)
    assert isinstance(open_haptic_device("A", headless=True), MockHapticFeedback)


# --- dora runner with a fake node ----------------------------------------------


class FakeNode:
    def __init__(self, events):
        self.events = list(events)
        self.outputs = []
        self.timeouts = []

    def dataflow_id(self):
        return "flow"

    def next(self, timeout=None):
        self.timeouts.append(timeout)
        return self.events.pop(0) if self.events else None

    def send_output(self, port, value):
        from body_integration_toolkit.transport import decode_arrow_packet

        self.outputs.append((port, decode_arrow_packet(value)))


def _input(port, payload, binary_key=None):
    from body_integration_toolkit.transport import arrow_packet

    return {
        "type": "INPUT",
        "id": port,
        "value": arrow_packet(payload, binary_key=binary_key),
    }


def _png_frame(camera, rgb, tick=0):
    from body_integration_toolkit.transport import encode_png

    frame = _frame(camera, rgb, tick=tick)
    frame.pop("rgb")
    frame["png"] = encode_png(rgb)
    return _input("camera_frame", frame, binary_key="png")


def test_screen_runner_presents_filtered_frames_and_emits_acks():
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    config = FeedbackConfig("A", camera_id="head_left", headless=True, emit_ack=True)
    timeout = {"type": "ERROR", "error": "Receiver timed out"}
    node = FakeNode(
        [
            _input("body_state", _body_state()),
            _png_frame("head_right", _rgb(1)),
            _png_frame("head_left", _rgb(2), tick=5),
            timeout,
            {"type": "INPUT_CLOSED", "id": "camera_frame"},
            {"type": "STOP"},
            _png_frame("head_left", _rgb(3), tick=6),
        ]
    )
    runtime = runner.run_screen_feedback_node(config, node=node)

    assert runtime.frames_presented == 1 and runtime.frames_ignored == 1
    assert [r.metadata.get("refresh", False) for r in runtime.receipts] == [False, True]
    assert [port for port, _payload in node.outputs] == ["feedback_ack"]
    ack = node.outputs[0][1]
    assert ack["frame_id"] == "ep/5/head_left" and ack["receipt"]["presented"] is False
    feedback = runtime.feedback
    assert isinstance(feedback, NullFeedback) and feedback.closed


def test_screen_runner_detects_window_close_while_frames_are_arriving():
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")

    class ClosingFeedback(RecordingFeedback):
        def poll(self):
            return True

    config = FeedbackConfig("A", headless=False)
    closing = ClosingFeedback(config)
    node = FakeNode([_png_frame("head_center", _rgb(1)), {"type": "STOP"}])
    runtime = runner.run_screen_feedback_node(config, node=node, feedback=closing)

    assert closing.closed
    assert isinstance(runtime.feedback, NullFeedback)
    assert runtime.receipts[0].method == "not_presented"
    assert runtime.receipts[0].reason == "window_closed"


def test_screen_runner_rejects_foreign_dataflow_frames():
    pytest.importorskip("pyarrow")
    from body_integration_toolkit.workflow.messages import WorkflowMessageError

    state = {**_body_state(), "dataflow_id": "other"}
    node = FakeNode([_input("body_state", state)])
    with pytest.raises(WorkflowMessageError, match="foreign"):
        runner.run_screen_feedback_node(FeedbackConfig("A", headless=True), node=node)


def test_hmd_runner_pairs_png_frames_in_headless_mode():
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    node = FakeNode(
        [
            _png_frame("head_center", _rgb(1)),
            _png_frame("head_left", _rgb(2)),
            _png_frame("head_right", _rgb(3)),
        ]
    )
    config = FeedbackConfig("A", modality="hmd", headless=True, emit_ack=True)
    hmd = runner.run_hmd_feedback_node(config, node=node)
    assert hmd.closed
    assert [ack["frame_id"] for _port, ack in node.outputs] == ["ep/0"]


def test_haptic_runner_filters_participants_and_expires_stimuli():
    pytest.importorskip("pyarrow")
    now = iter([1_500, 1_500, 1_600, 1_600, 2_100, 2_100, 2_200])
    mine, theirs = _stimulus("contact"), _stimulus("contact", participant_id="B")
    envelope = {
        "message_type": "haptic_stimulus",
        "schema_version": 1,
        "dataflow_id": "flow",
    }
    node = FakeNode(
        [
            _input("haptic_stimulus", {**envelope, "stimulus": theirs.to_dict()}),
            _input("haptic_stimulus", {**envelope, "stimulus": mine.to_dict()}),
            {"type": "ERROR", "error": "Receiver timed out"},
        ]
    )
    device = MockHapticFeedback()
    config = FeedbackConfig("A", modality="haptic", emit_ack=True)
    runner.run_haptic_feedback_node(
        config, node=node, device=device, clock=lambda: next(now)
    )
    assert device.applied == [mine]
    actions = [ack["receipt"]["action"] for _port, ack in node.outputs]
    assert actions == ["applied", "expired"]
    assert device.cancelled[0][:2] == ("glove_left", "contact")


# --- argument parsing and thin nodes -------------------------------------------


def test_parse_feedback_args_prefers_arguments_over_environment():
    environ = {
        "BIT_FEEDBACK_PARTICIPANT": "B",
        "BIT_FEEDBACK_CAMERA": "head_right",
        "BIT_FEEDBACK_HEADLESS": "1",
    }
    from_env = runner.parse_feedback_args([], environ, modality="screen")
    assert (from_env.participant_id, from_env.camera_id, from_env.headless) == (
        "B",
        "head_right",
        True,
    )
    config = runner.parse_feedback_args(
        ["A", "--stereo", "zed_left,zed_right", "--ack", "--image-size", "320x240"],
        {},
        modality="screen",
    )
    assert config.participant_id == "A" and config.emit_ack and not config.headless
    assert config.stereo_camera_ids == ("zed_left", "zed_right")
    assert config.image_size == (320, 240)
    hmd = runner.parse_feedback_args(["A"], {}, modality="hmd")
    assert hmd.stereo_camera_ids == ("head_left", "head_right")
    with pytest.raises(SystemExit):
        runner.parse_feedback_args([], {}, modality="screen")
    with pytest.raises(SystemExit):
        runner.parse_feedback_args(
            ["A", "--stereo", "left,right,extra"], {}, modality="screen"
        )
    with pytest.raises(ValueError, match="boolean"):
        runner.parse_feedback_args(
            ["A"], {"BIT_FEEDBACK_HEADLESS": "maybe"}, modality="screen"
        )


@pytest.mark.parametrize("name", NODES)
def test_feedback_nodes_are_thin_entries_into_the_shared_runner(name):
    path = ROOT / "nodes" / "feedback" / f"{name}.py"
    # dataflows/*.yml reference nodes relative to their own directory.
    assert (ROOT / "dataflows" / f"../nodes/feedback/{name}.py").resolve() == path
    assert len(path.read_text().splitlines()) <= 40
    module = importlib.import_module(f"nodes.feedback.{name}")
    assert module.__file__ is not None
    assert Path(module.__file__).resolve() == path
    entry = getattr(runner, f"run_{name}_feedback_node")
    assert getattr(module, f"run_{name}_feedback_node") is entry
    assert module.parse_feedback_args is runner.parse_feedback_args

    spec = importlib.util.spec_from_file_location(f"feedback_{name}_node", path)
    assert spec is not None and spec.loader is not None
    standalone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone)
    assert callable(standalone.main)


def test_feedback_package_import_does_not_load_gui_xr_or_dora():
    code = (
        "import sys\n"
        "import body_integration_toolkit.feedback.runner\n"
        "loaded = {'glfw', 'mujoco', 'dora', 'OpenGL'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
