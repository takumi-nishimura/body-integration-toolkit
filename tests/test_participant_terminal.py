import json

import pytest

from body_integration_toolkit.teleoperators.terminal import (
    ParticipantTerminalRuntime,
    load_scripted_events,
    presentation_payload_error,
)
from tests.participant_cases import production_rgb, rgb_sha256

ARMS = ("left_arm", "right_arm")


class Clock:
    def __init__(self):
        self.ns = 1_000_000_000

    def read(self):
        return self.ns

    def advance(self, ns):
        self.ns += ns


def runtime(clock, script=(), script_identity=None):
    return ParticipantTerminalRuntime(
        "A",
        "participant-a",
        ARMS,
        dataflow_id="flow",
        period_ns=20_000_000,
        scripted_events=script,
        script_identity=script_identity,
        clock=clock.read,
        source_epoch=11,
    )


def test_manual_input_without_key_presses_keeps_both_hands_static():
    clock = Clock()
    terminal = runtime(clock)
    first = terminal.sample_input([])
    clock.advance(20_000_000)
    second = terminal.sample_input([])
    assert first["key_events"] == []
    assert second["key_events"] == []
    assert first["input_adapter"] == "participant_keyboard_terminal"
    assert first["input_origin"] == {"kind": "human_window"}
    for message in (first, second):
        assert message["poses"]["left_arm"]["position"] == (0.0, 0.0, 0.0)
        assert message["poses"]["right_arm"]["position"] == (0.0, 0.0, 0.0)


def test_each_terminal_drives_both_arm_banks_through_keyboard_input():
    clock = Clock()
    terminal = runtime(clock)
    first = terminal.sample_input([])
    assert first["poses"]["left_arm"]["position"] == (0.0, 0.0, 0.0)
    clock.advance(20_000_000)
    pressed = terminal.sample_input([("W", True), ("O", True)])
    assert pressed["sequence"] == 1
    assert pressed["source_epoch"] == 11
    assert pressed["poses"]["left_arm"]["position"] == (0.0, 0.0, 0.0)
    assert pressed["key_events"] == [
        {
            "key": "W",
            "pressed": True,
            "client_time_ns": clock.ns,
            "origin": "human_window",
        },
        {
            "key": "O",
            "pressed": True,
            "client_time_ns": clock.ns,
            "origin": "human_window",
        },
    ]
    clock.advance(20_000_000)
    moved = terminal.sample_input([])
    assert moved["poses"]["left_arm"]["position"] == pytest.approx((0.002, 0.0, 0.0))
    assert moved["poses"]["right_arm"]["position"] == pytest.approx((0.0, 0.0, 0.002))


def test_focus_loss_clears_both_banks_and_fresh_motion_is_required():
    clock = Clock()
    terminal = runtime(clock)
    terminal.sample_input([])
    clock.advance(20_000_000)
    terminal.sample_input([("W", True), ("O", True)])
    clock.advance(20_000_000)
    terminal.sample_input([])
    clock.advance(20_000_000)
    focus = terminal.sample_input([("FOCUS_LOST", True)])
    assert focus["key_events"][0]["key"] == "FOCUS_LOST"
    clock.advance(20_000_000)
    held = terminal.sample_input([])
    assert held["poses"]["left_arm"]["position"] == pytest.approx((0.004, 0.0, 0.0))
    assert held["poses"]["right_arm"]["position"] == pytest.approx((0.0, 0.0, 0.004))
    clock.advance(20_000_000)
    terminal.sample_input([("W", True)])
    clock.advance(20_000_000)
    resumed = terminal.sample_input([])
    assert resumed["poses"]["left_arm"]["position"][0] == pytest.approx(0.006)


def test_long_terminal_pause_discards_held_time_and_queued_motion_edges():
    clock = Clock()
    terminal = runtime(clock)
    terminal.sample_input([])
    clock.advance(20_000_000)
    terminal.sample_input([("W", True)])
    clock.advance(20_000_000)
    terminal.sample_input([])
    clock.advance(400_000_000)
    stalled = terminal.sample_input([("D", True)])
    assert stalled["input_stalled"] is True
    clock.advance(20_000_000)
    paused = terminal.sample_input([])
    assert paused["poses"]["left_arm"]["position"] == pytest.approx((0.002, 0.0, 0.0))
    clock.advance(20_000_000)
    terminal.sample_input([("W", True)])
    clock.advance(20_000_000)
    resumed = terminal.sample_input([])
    assert resumed["poses"]["left_arm"]["position"] == pytest.approx((0.004, 0.0, 0.0))


def test_scripted_events_use_the_same_key_edge_path(tmp_path):
    path = tmp_path / "script.json"
    path.write_text(
        json.dumps(
            [
                {"at": 1, "key": "W", "pressed": True},
                {"at": 1, "key": "O", "pressed": True},
                {"at": 3, "key": "W", "pressed": False},
                {"at": 3, "key": "O", "pressed": False},
            ]
        ),
        encoding="utf-8",
    )
    script = load_scripted_events(path)
    identity = {"kind": "scripted_file", "sha256": "abc123", "path": str(path)}
    clock = Clock()
    terminal = runtime(clock, script, identity)
    messages = []
    for _ in range(4):
        clock.advance(20_000_000)
        messages.append(terminal.sample_input([]))
    assert [event["key"] for event in messages[1]["key_events"]] == ["W", "O"]
    assert [event["origin"] for event in messages[1]["key_events"]] == [
        "scripted_file",
        "scripted_file",
    ]
    assert messages[1]["input_adapter"] == "participant_scripted_keyboard_terminal"
    assert messages[1]["input_origin"]["sha256"] == "abc123"
    assert messages[1]["input_origin"]["kind"] == "scripted_file"
    assert messages[2]["poses"]["left_arm"]["position"][0] == pytest.approx(0.002)
    assert messages[2]["poses"]["right_arm"]["position"][2] == pytest.approx(0.002)
    assert [event["pressed"] for event in messages[3]["key_events"]] == [False, False]
    assert messages[3]["input_origin"]["sha256"] == "abc123"
    inline = runtime(clock, script)
    inline.sample_input([])
    assert {
        edge["origin"] for edge in inline.sample_input([("I", True)])["key_events"]
    } == {"scripted_inline", "human_window"}


def test_presentation_payload_validation_compares_requested_size_and_rgb_hash():
    rgb = production_rgb(7)
    frame = {
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "payload_sha256": rgb_sha256(rgb),
    }
    assert presentation_payload_error(frame, rgb) is None
    assert (
        presentation_payload_error({**frame, "width": rgb.shape[1] + 1}, rgb)
        == "payload_size_mismatch"
    )
    assert (
        presentation_payload_error(
            {**frame, "payload_sha256": rgb_sha256(production_rgb(8))}, rgb
        )
        == "payload_hash_mismatch"
    )
    assert (
        presentation_payload_error({**frame, "payload_sha256": None}, rgb)
        == "payload_hash_mismatch"
    )


def test_presentation_ack_echoes_frame_identity_and_terminal_display_clock():
    clock = Clock()
    terminal = runtime(clock)
    frame = {
        "message_type": "presentation_frame",
        "schema_version": 1,
        "dataflow_id": "flow",
        "session_id": "session",
        "episode_id": "shared",
        "participant": "A",
        "destination": "participant-a",
        "camera": "head_left",
        "frame_id": "shared/0/head_left",
        "delivery_id": "shared/0/head_left/delivery/participant-a-test",
        "command_time_ns": 0,
    }
    proof = {
        "method": "glfw_framebuffer_rgb_readback_before_swap",
        "matches_payload": True,
        "sha256": "abc",
    }
    assert terminal.presentation_ack(frame, proof, 123) is None
    terminal.restart("session")
    for field, value in (("session_id", "old"), ("participant", "B")):
        assert terminal.presentation_ack({**frame, field: value}, proof, 123) is None
    ack = terminal.presentation_ack(frame, proof, display_time_ns=123)
    assert ack["message_type"] == "presentation_ack"
    assert ack["session_id"] == "session"
    assert ack["frame_id"] == frame["frame_id"]
    assert ack["delivery_id"] == frame["delivery_id"]
    assert ack["destination"] == "participant-a"
    assert ack["display_time_ns"] == 123
    assert ack["display_clock_id"] == "local_monotonic_ns"
    assert ack["probe"] == proof
    assert (
        terminal.presentation_ack({**frame, "destination": "participant-b"}, proof, 123)
        is None
    )
    assert (
        terminal.presentation_ack({**frame, "dataflow_id": "other"}, proof, 123) is None
    )
