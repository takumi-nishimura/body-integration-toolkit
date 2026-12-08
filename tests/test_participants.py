from pathlib import Path

import pytest

from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.scenario import Experiment
from tests.participant_cases import (
    production_framebuffer_proof,
    production_rgb,
    rgb_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/participant_dual.yaml"


def input_message(
    participant="A",
    *,
    sequence=0,
    epoch=7,
    x=0.0,
    keys=(),
    dataflow_id="flow",
    session_id="session",
):
    return {
        "message_type": "participant_input",
        "schema_version": 1,
        "dataflow_id": dataflow_id,
        "session_id": session_id,
        "participant": participant,
        "source_epoch": epoch,
        "sequence": sequence,
        "client_time_ns": 1_000_000 + sequence * 20_000_000,
        "client_clock_id": "local_monotonic_ns",
        "poses": {
            arm: {
                "position": [x, 0.0, 0.0],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
            for arm in ("left_arm", "right_arm")
        },
        "key_events": [
            {"key": key, "pressed": pressed, "client_time_ns": 1_000_000}
            for key, pressed in keys
        ],
    }


def test_input_assembler_uses_latest_terminal_poses_for_both_arms():
    from body_integration_toolkit.participants import ParticipantInputAssembler

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A", "B"), dataflow_id="flow"
    )
    result = assembler.ingest(
        input_message(sequence=0, x=0.01), receive_host_ns=15_000_000
    )
    assert result == {
        "accepted": True,
        "reason": "",
        "participant": "A",
        "epoch_changed": False,
        "sequence_gap": 0,
    }
    samples = assembler.frame_samples(20_000_000, ("A", "B"), tick_host_ns=20_000_000)
    assert set(samples) == {"left_arm", "right_arm"}
    for arm in ("left_arm", "right_arm"):
        assert set(samples[arm]) == {"A"}
        sample = samples[arm]["A"]
        assert sample["operator_id"] == "A"
        assert sample["source_epoch"] == 7
        assert sample["sequence"] == 0
        assert sample["session_time_ns"] == 15_000_000
        assert sample["available_time_ns"] == 15_000_000
        assert sample["pose"]["position"] == (0.01, 0.0, 0.0)

    # A repeated or older sequence is late transport data, not a new input measurement.
    assert not assembler.ingest(input_message(sequence=0), receive_host_ns=16_000_000)[
        "accepted"
    ]
    assert (
        assembler.ingest(input_message(sequence=0), receive_host_ns=16_000_000)[
            "reason"
        ]
        == "stale_sequence"
    )
    assert (
        assembler.ingest(input_message(sequence=2, x=0.02), receive_host_ns=35_000_000)[
            "sequence_gap"
        ]
        == 1
    )
    samples = assembler.frame_samples(40_000_000, ("A", "B"), tick_host_ns=40_000_000)
    assert samples["left_arm"]["A"]["sequence"] == 2
    assert samples["left_arm"]["A"]["session_time_ns"] == 35_000_000


def test_input_assembler_rejects_foreign_or_malformed_streams_without_crashing():
    from body_integration_toolkit.participants import ParticipantInputAssembler

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow"
    )
    foreign = assembler.ingest(input_message(dataflow_id="other"), receive_host_ns=1)
    assert foreign["reason"] == "foreign_dataflow"
    unknown = assembler.ingest(input_message(participant="C"), receive_host_ns=1)
    assert unknown["reason"] == "unknown_participant"
    malformed = input_message()
    del malformed["poses"]["right_arm"]
    assert assembler.ingest(malformed, receive_host_ns=1)["reason"] == "missing_pose"
    assert assembler.frame_samples(0, ("A",), tick_host_ns=0) == {
        "left_arm": {},
        "right_arm": {},
    }


def test_input_assembler_tracks_disconnects_and_consumes_key_events_once():
    from body_integration_toolkit.participants import ParticipantInputAssembler

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow"
    )
    assembler.ingest(
        input_message(keys=[("W", True), ("ENTER", True)]), receive_host_ns=1
    )
    events = assembler.consume_key_events()
    assert [event["key"] for event in events["A"]] == ["W", "ENTER"]
    assert assembler.consume_key_events()["A"] == []
    assert assembler.mark_disconnected("A", "input_closed")
    assert not assembler.mark_disconnected("A", "input_closed")
    assert assembler.frame_metadata(("A",))["A"]["connected"] is False


def ack_message(frame, **overrides):
    rgb = frame.get("rgb")
    probe = production_framebuffer_proof(rgb) if rgb is not None else frame["probe"]
    message = {
        "message_type": "presentation_ack",
        "schema_version": 1,
        "dataflow_id": "flow",
        "session_id": "session",
        "frame_id": frame["frame_id"],
        "delivery_id": frame["delivery_id"],
        "destination": frame["destination"],
        "participant": frame["participant"],
        "camera": frame["camera"],
        "command_time_ns": frame["command_time_ns"],
        "display_time_ns": 99_000_000,
        "display_clock_id": "local_monotonic_ns",
        "source_epoch": 3,
        "sequence": frame.get("ack_sequence", 4),
        "probe": probe,
    }
    message.update(overrides)
    return message


def presentation_frame(
    frame_id="shared/0/head_left",
    tick=0,
    *,
    delivery_id="delivery/shared/0/participant-a",
    destination="participant-a",
    participant="A",
    rgb=None,
):
    rgb = production_rgb(3) if rgb is None else rgb
    proof = production_framebuffer_proof(rgb)
    return {
        "frame_id": frame_id,
        "delivery_id": delivery_id,
        "capture_id": f"shared/{tick}",
        "camera": "head_left",
        "path": "images/shared/000000/head_left.png",
        "participant": participant,
        "episode_id": "shared",
        "destination": destination,
        "command_time_ns": 0,
        "episode_order": 0,
        "tick": tick,
        "payload_sha256": proof["payload_sha256"],
        "payload_width": proof["payload_width"],
        "payload_height": proof["payload_height"],
        "probe": proof,
        "rgb": rgb,
    }


def test_presentation_tracker_accepts_only_the_matching_current_frame_ack():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    frame = presentation_frame()
    tracker.register(frame, host_send_ns=10, now_host_ns=10)
    result = tracker.handle_ack(ack_message(frame), receive_host_ns=20)
    assert result["status"] == "accepted"
    assert result["data"]["frame_id"] == frame["frame_id"]
    assert result["data"]["display_clock_id"] == "local_monotonic_ns"
    duplicate = tracker.handle_ack(ack_message(frame), receive_host_ns=21)
    assert duplicate["status"] == "dropped"
    assert duplicate["reason"] == "duplicate_ack"


def test_presentation_tracker_drops_foreign_session_destination_and_expired_frames():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    frame = presentation_frame()
    tracker.register(frame, host_send_ns=10, now_host_ns=10)
    assert (
        tracker.handle_ack(ack_message(frame, session_id="old"), receive_host_ns=20)[
            "reason"
        ]
        == "session_mismatch"
    )
    assert (
        tracker.handle_ack(
            ack_message(frame, destination="participant-b"), receive_host_ns=20
        )["reason"]
        == "destination_mismatch"
    )
    assert (
        tracker.handle_ack(ack_message(frame), receive_host_ns=20)["status"]
        == "accepted"
    )

    later = presentation_frame(
        "shared/1/head_left",
        tick=1,
        delivery_id="delivery/shared/1/participant-a",
    )
    later["command_time_ns"] = 20_000_000
    tracker.register(later, host_send_ns=30, now_host_ns=30)
    assert [item["delivery_id"] for item in tracker.expire(131_000_001)] == [
        later["delivery_id"]
    ]
    expired = tracker.handle_ack(ack_message(later), receive_host_ns=132_000_000)
    assert expired["status"] == "dropped"
    assert expired["reason"] == "stale_frame"


def test_presentation_tracker_rejects_unproven_or_inconsistent_ack():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    frame = presentation_frame()
    tracker.register(frame, host_send_ns=10, now_host_ns=10)
    unproven = ack_message(frame)
    unproven["probe"]["matches_payload"] = False
    assert (
        tracker.handle_ack(unproven, receive_host_ns=20)["reason"]
        == "render_probe_mismatch"
    )
    assert (
        tracker.handle_ack(ack_message(frame, command_time_ns=1), receive_host_ns=20)[
            "reason"
        ]
        == "command_time_mismatch"
    )
    assert (
        tracker.handle_ack(
            ack_message(frame, frame_id="shared/9/head_left"), receive_host_ns=20
        )["reason"]
        == "frame_mismatch"
    )


def test_same_camera_deliveries_are_independent_in_either_ack_order():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    rgb = production_rgb(5)
    frame_a = presentation_frame(rgb=rgb)
    frame_b = presentation_frame(
        delivery_id="delivery/shared/0/participant-b",
        destination="participant-b",
        participant="B",
        rgb=rgb,
    )
    assert frame_a["frame_id"] == frame_b["frame_id"]
    assert frame_a["capture_id"] == frame_b["capture_id"]
    assert frame_a["payload_sha256"] == frame_b["payload_sha256"]
    assert frame_a["delivery_id"] != frame_b["delivery_id"]
    tracker.register(frame_a, host_send_ns=10, now_host_ns=10)
    tracker.register(frame_b, host_send_ns=11, now_host_ns=11)

    assert (
        tracker.handle_ack(ack_message(frame_b, ack_sequence=4), receive_host_ns=20)[
            "status"
        ]
        == "accepted"
    )
    assert (
        tracker.handle_ack(ack_message(frame_a, ack_sequence=4), receive_host_ns=21)[
            "status"
        ]
        == "accepted"
    )
    assert tracker.missing() == []
    duplicate = tracker.handle_ack(
        ack_message(frame_a, ack_sequence=4), receive_host_ns=22
    )
    assert duplicate["status"] == "dropped"
    assert duplicate["reason"] == "duplicate_ack"


def test_display_proof_is_bound_to_requested_rgb_size_and_completed_swap():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    frame = presentation_frame()
    tracker.register(frame, host_send_ns=10, now_host_ns=10)
    other_camera_proof = production_framebuffer_proof(production_rgb(99))
    changed_readback = dict(frame["probe"], sha256="0" * 64, expected_sha256="0" * 64)
    assert (
        tracker.handle_ack(
            ack_message(frame, probe=changed_readback), receive_host_ns=20
        )["reason"]
        == "render_probe_mismatch"
    )
    assert (
        tracker.handle_ack(
            ack_message(frame, probe=other_camera_proof), receive_host_ns=20
        )["reason"]
        == "render_probe_mismatch"
    )
    bare_true = dict(frame["probe"])
    bare_true = {"matches_payload": True}
    assert (
        tracker.handle_ack(ack_message(frame, probe=bare_true), receive_host_ns=20)[
            "reason"
        ]
        == "render_probe_mismatch"
    )
    wrong_size = production_framebuffer_proof(
        frame["rgb"], payload_width=frame["payload_width"] + 1
    )
    assert (
        tracker.handle_ack(ack_message(frame, probe=wrong_size), receive_host_ns=20)[
            "reason"
        ]
        == "render_probe_mismatch"
    )
    no_swap = production_framebuffer_proof(frame["rgb"], swap_completed=False)
    assert (
        tracker.handle_ack(ack_message(frame, probe=no_swap), receive_host_ns=20)[
            "reason"
        ]
        == "render_probe_mismatch"
    )
    assert (
        tracker.handle_ack(ack_message(frame), receive_host_ns=20)["status"]
        == "accepted"
    )


def test_ack_missing_fields_and_reversed_sequence_are_dropped_without_exceptions():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    first = presentation_frame()
    second = presentation_frame(
        "shared/1/head_left",
        tick=1,
        delivery_id="delivery/shared/1/participant-a",
    )
    tracker.register(first, host_send_ns=10, now_host_ns=10)
    tracker.register(second, host_send_ns=11, now_host_ns=11)

    missing = ack_message(first)
    del missing["source_epoch"]
    assert (
        tracker.handle_ack(missing, receive_host_ns=20)["reason"]
        == "invalid_ack_sequence"
    )
    assert (
        tracker.handle_ack(ack_message(first, ack_sequence=8), receive_host_ns=21)[
            "status"
        ]
        == "accepted"
    )
    reversed_ack = tracker.handle_ack(
        ack_message(second, ack_sequence=7), receive_host_ns=22
    )
    assert reversed_ack["reason"] == "stale_ack_sequence"
    assert [item["delivery_id"] for item in tracker.missing()] == [
        second["delivery_id"]
    ]


def test_scaled_readback_is_compared_with_resampled_source_pixels():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100
    )
    frame = presentation_frame()
    tracker.register(frame, host_send_ns=10, now_host_ns=10)
    resized_hash = rgb_sha256(frame["rgb"][1::2, 1::2])
    probe = dict(frame["probe"], width=336, height=188, scaling="nearest")
    assert (
        tracker.handle_ack(ack_message(frame, probe=probe), receive_host_ns=20)[
            "reason"
        ]
        == "render_probe_mismatch"
    )
    probe.update(sha256=resized_hash, expected_sha256=resized_hash)
    assert (
        tracker.handle_ack(ack_message(frame, probe=probe), receive_host_ns=20)[
            "status"
        ]
        == "accepted"
    )


@pytest.mark.parametrize(
    "row",
    [
        None,
        "unexpected",
        {"schema_version": 1, "json": "null"},
        {"schema_version": 1, "json": "[]"},
    ],
)
def test_participant_wire_rejects_non_object_envelopes_and_payloads(row):
    pa = pytest.importorskip("pyarrow")
    from body_integration_toolkit.transport import decode_arrow_packet

    with pytest.raises((ValueError, TypeError)):
        decode_arrow_packet(pa.array([row]))


def test_expire_returns_the_evidence_needed_for_missing_annotations():
    from body_integration_toolkit.participants import PresentationTracker

    tracker = PresentationTracker(
        session_id="session", dataflow_id="flow", ack_timeout_ns=100_000_000
    )
    frame = presentation_frame()
    tracker.register(frame, host_send_ns=10, now_host_ns=10)
    assert (
        tracker.handle_ack(ack_message(frame), receive_host_ns=110_000_000)["reason"]
        == "stale_frame"
    )
    expired = tracker.expire(111_000_000)
    assert [item["delivery_id"] for item in expired] == [frame["delivery_id"]]
    assert expired[0]["missing_reason"] == "ack_timeout"
    assert tracker.expire(111_000_001) == []
    assert tracker.missing() == []
    assert (
        tracker.handle_ack(ack_message(frame), receive_host_ns=112_000_000)["reason"]
        == "stale_frame"
    )


def test_input_session_and_canonical_port_owner_are_enforced():
    from body_integration_toolkit.participants import (
        ParticipantInputAssembler,
        participant_for_port,
    )

    assert participant_for_port("input_a", "input_", ("A", "B")) == "A"
    assert participant_for_port("ack_b", "ack_", ("A", "B")) == "B"
    assert participant_for_port("input_c", "input_", ("A", "B")) is None
    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"),
        ("A",),
        dataflow_id="flow",
        session_id="session",
    )
    missing = input_message(session_id=None)
    assert assembler.ingest(missing, receive_host_ns=1)["reason"] == "session_mismatch"
    old = input_message(session_id="old")
    assert assembler.ingest(old, receive_host_ns=1)["reason"] == "session_mismatch"
    assert assembler.ingest(input_message(), receive_host_ns=1)["accepted"]


def test_pose_contract_is_used_for_terminal_stream_validation():
    from body_integration_toolkit.participants import ParticipantInputAssembler

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow"
    )
    message = input_message()
    message["poses"]["left_arm"]["quaternion_xyzw"] = [0, 0, 0, 0]
    assert assembler.ingest(message, receive_host_ns=1)["reason"] == "invalid_pose"
    assert Pose(**input_message()["poses"]["left_arm"]) == Pose()


def test_participant_provenance_uses_live_clocks_without_claiming_a_terminal_model():
    from body_integration_toolkit.provenance import make_manifest

    ex = Experiment.load(CONFIG)
    manifest = make_manifest(
        ex,
        "mock",
        "dora",
        dict(ex.control_parameters),
        ex.episodes,
        ROOT / "models/xarm7",
        None,
        None,
    )
    streams = manifest["input_streams"]
    assert {s["source_id"] for s in streams} == {"keyboard/A", "keyboard/B"}
    assert {s["motion_clock_id"] for s in streams} == {"local_monotonic_ns"}
    assert {s["trajectory_generator"] for s in streams} == {"keyboard_pose_input"}
    assert manifest["clock_id"] == "simulation_tick"
    assert manifest["trajectory_generator"] == "keyboard_pose_input"


def test_local_keyboard_runner_rejects_distributed_participant_configuration():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators.direct_session import run_keyboard

    with pytest.raises(ValueError, match="keyboard"):
        run_keyboard(Experiment.load(CONFIG), Path("unused"))


def test_input_assembler_stamps_true_arrival_instead_of_consumption_tick():
    from body_integration_toolkit.participants import ParticipantInputAssembler

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow"
    )
    assert assembler.frame_samples(0, ("A",), tick_host_ns=100_000_000) == {
        "left_arm": {},
        "right_arm": {},
    }
    assembler.ingest(input_message(sequence=0, x=0.01), receive_host_ns=110_000_000)
    assembler.ingest(input_message(sequence=1, x=0.02), receive_host_ns=115_000_000)

    samples = assembler.frame_samples(20_000_000, ("A",), tick_host_ns=120_000_000)

    sample = samples["left_arm"]["A"]
    assert sample["sequence"] == 1
    assert sample["session_time_ns"] == 15_000_000
    assert sample["available_time_ns"] == 15_000_000
    assert sample["receive_time_ns"] == 115_000_000
    assert sample["receive_clock_id"] == "local_monotonic_ns"
    assert sample["available_clock_id"] == "simulation_tick"
    assert sample["clock_mapping_ref"]
    mapping = sample["arrival_time_mapping"]
    assert mapping["kind"] == "piecewise_control_tick_interpolation"
    assert mapping["anchor_start_host_ns"] == 100_000_000
    assert mapping["anchor_end_host_ns"] == 120_000_000
    assert mapping["interpolation"] == "between_ticks"

    retained = assembler.frame_samples(40_000_000, ("A",), tick_host_ns=140_000_000)
    assert retained["left_arm"]["A"]["session_time_ns"] == 15_000_000
    assert retained["left_arm"]["A"]["available_time_ns"] == 15_000_000


def test_input_assembler_preserves_the_receiver_time_observation_as_evidence():
    from body_integration_toolkit.participants import (
        RECEIVE_TIME_OBSERVATION_DRAIN_BATCH,
        ParticipantInputAssembler,
    )

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow"
    )
    assert assembler.ingest(
        input_message(keys=[("W", True)]),
        receive_host_ns=115_000_000,
        receive_time_observation=RECEIVE_TIME_OBSERVATION_DRAIN_BATCH,
    )["accepted"]

    samples = assembler.frame_samples(20_000_000, ("A",), tick_host_ns=120_000_000)

    sample = samples["left_arm"]["A"]
    assert sample["receive_time_observation"] == RECEIVE_TIME_OBSERVATION_DRAIN_BATCH
    metadata = assembler.frame_metadata(("A",))["A"]
    assert metadata["receive_time_observation"] == RECEIVE_TIME_OBSERVATION_DRAIN_BATCH
    edge = assembler.consume_key_events()["A"][0]
    assert edge["receive_time_observation"] == RECEIVE_TIME_OBSERVATION_DRAIN_BATCH


def test_arrival_age_makes_staleness_honest_across_a_tick_boundary():
    from body_integration_toolkit.contracts import Pose
    from body_integration_toolkit.controllers.weighted_fusion import (
        WeightedFusion,
        Sample,
    )
    from body_integration_toolkit.participants import ParticipantInputAssembler

    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow"
    )
    assembler.frame_samples(0, ("A",), tick_host_ns=100_000_000)
    assembler.ingest(input_message(sequence=0, x=0.01), receive_host_ns=119_000_000)
    stamped = assembler.frame_samples(20_000_000, ("A",), tick_host_ns=120_000_000)[
        "left_arm"
    ]["A"]
    assert stamped["session_time_ns"] == 19_000_000

    controller = WeightedFusion(
        mode="previous_target",
        max_age_ns=20_000_000,
        max_interval_ns=100_000_000,
        max_rotation_rad=1.0,
        max_step_m=1.0,
    )
    sample = Sample(
        stamped["operator_id"],
        stamped["source_epoch"],
        stamped["sequence"],
        stamped["session_time_ns"],
        stamped["available_time_ns"],
        Pose(**stamped["pose"]),
    )
    first = controller.propose(
        20_000_000, {"A": sample}, {"A": 1.0}, Pose(), decision_ns=20_000_000
    )
    assert first.status == "CANDIDATE"
    assert first.inputs["A"].end.age_ns == 1_000_000
    assert first.command_id is not None
    assert controller.acknowledge(first.command_id, first.limited_target)

    later = controller.propose(
        40_000_000, {"A": sample}, {"A": 1.0}, Pose(), decision_ns=40_000_000
    )
    assert later.status == "HOLD"
    assert later.inputs["A"].end.reason == "stale_input"
    assert later.inputs["A"].end.age_ns == 21_000_000


def test_future_arrival_remains_causing_unavailable_input():
    from body_integration_toolkit.contracts import Pose
    from body_integration_toolkit.controllers.weighted_fusion import (
        WeightedFusion,
        Sample,
    )

    controller = WeightedFusion(
        mode="previous_target",
        max_age_ns=20_000_000,
        max_interval_ns=100_000_000,
        max_rotation_rad=1.0,
        max_step_m=1.0,
    )
    future = Sample("A", 0, 0, 21_000_000, 21_000_000, Pose((0.01, 0, 0)))
    decision = controller.propose(
        20_000_000, {"A": future}, {"A": 1.0}, Pose(), decision_ns=20_000_000
    )

    assert decision.status == "HOLD"
    assert decision.inputs["A"].end.reason == "missing_input"
