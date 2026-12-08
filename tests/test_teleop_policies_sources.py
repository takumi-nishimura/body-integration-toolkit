"""Contract tests for the one-stage teleoperator, policy and source inputs."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from typing import cast

from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.policies import (
    LeRobotParticipantPolicy,
    LeRobotPolicyConfig,
    PolicyRuntimeUnavailable,
    policy_action_to_sample,
    policy_producer,
)
from body_integration_toolkit.scenario import Experiment, packets
from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.sources import (
    PARTICIPANT_POSE_MESSAGE,
    MocapFrame,
    MotiveStreamConfig,
    MotiveStreamSource,
    ReplaySource,
    RigidBodyState,
    ScriptedSource,
    TickContext,
    decode_mocap_frame,
    encode_mocap_frame,
    validate_participant_pose,
)
from body_integration_toolkit.teleoperators import (
    KeyboardTeleoperator,
    MocapTargetMapping,
    MocapTeleoperator,
    XrControllerConfig,
    XrRuntimeUnavailable,
    keyboard_teleoperator_producer,
    xr_snapshot_to_sample,
)
from body_integration_toolkit.workflow.replay import (
    CanonicalReplayPlan,
)

ROOT = Path(__file__).resolve().parents[1]
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
MINIMAL = ROOT / "configs/experiments/minimal.yaml"
DATAFLOW = "teleop-policy-source-test"
PERIOD_NS = 20_000_000
ARM_IDS = ("left_arm", "right_arm")


class ManualClock:
    def __init__(self, start: int) -> None:
        self.now = start

    def __call__(self) -> int:
        return self.now

    def advance(self, delta_ns: int) -> None:
        self.now += delta_ns


class StepClock:
    def __init__(self, start: int, step: int) -> None:
        self.now = start
        self.step = step

    def __call__(self) -> int:
        value = self.now
        self.now += self.step
        return value


def episode_start(sequence: int = 0, episode_id: str = "episode") -> dict:
    return {
        "message_type": "trial_control",
        "schema_version": 1,
        "dataflow_id": DATAFLOW,
        "producer": "experiment",
        "control_sequence": sequence,
        "control_kind": "episode_start",
        "episode_id": episode_id,
    }


def tick_control(
    participant: str = "A",
    *,
    tick: int = 0,
    sequence: int = 1,
    time_ns: int | None = None,
    events: list[dict] | None = None,
) -> dict:
    logical = tick * PERIOD_NS if time_ns is None else time_ns
    return {
        "message_type": "trial_control",
        "schema_version": 1,
        "dataflow_id": DATAFLOW,
        "producer": "experiment",
        "control_sequence": sequence,
        "control_kind": "tick",
        "episode_id": "episode",
        "tick": tick,
        "time_ns": logical,
        "decision_ns": logical,
        "period_ns": PERIOD_NS,
        "events": events or [],
        "active_targets": list(ARM_IDS),
        "participants": [participant],
    }


def tick_context(participant: str = "A", *, tick: int = 0) -> TickContext:
    return TickContext.from_control(
        tick_control(participant, tick=tick), tick_host_ns=1_000_000
    )


def rigid_body(
    rigid_body_id: int, name: str, x: float, *, tracked: bool = True
) -> RigidBodyState:
    return RigidBodyState(
        rigid_body_id=rigid_body_id,
        name=name,
        pose=Pose((x, 0.0, 0.0)) if tracked else None,
        tracking_valid=tracked,
    )


def mocap_frame(
    *,
    epoch: int = 7,
    sequence: int = 2,
    motive_frame_number: int = 102,
    receive_time_ns: int = 500,
    bodies: tuple[RigidBodyState, ...],
) -> MocapFrame:
    return MocapFrame(
        stream_id="motive_main",
        source_epoch=epoch,
        sequence=sequence,
        motive_frame_number=motive_frame_number,
        receive_time_ns=receive_time_ns,
        rigid_bodies=bodies,
    )


def participant_mocap(
    participant: str, left_id: int, right_id: int
) -> MocapTeleoperator:
    return MocapTeleoperator(
        participant,
        {
            "left_arm": MocapTargetMapping(
                "left_arm", rigid_body=f"{participant}_left", rigid_body_id=left_id
            ),
            "right_arm": MocapTargetMapping(
                "right_arm", rigid_body=f"{participant}_right", rigid_body_id=right_id
            ),
        },
        stream_id="motive_main",
    )


def test_mocap_teleoperators_filter_participant_targets_from_one_shared_frame():
    frame = mocap_frame(
        bodies=(
            rigid_body(101, "A_left", 0.11),
            rigid_body(102, "A_right", 0.12),
            rigid_body(201, "B_left", 0.21),
            rigid_body(202, "B_right", 0.22),
        )
    )
    teleop_a = participant_mocap("A", 101, 102)
    teleop_b = participant_mocap("B", 201, 202)

    assert teleop_a.ingest_frame(frame, available_time_ns=600)
    assert teleop_b.ingest_frame(frame, available_time_ns=650)
    sample_a = teleop_a.read(tick_context("A"))
    sample_b = teleop_b.read(tick_context("B"))

    assert sample_a is not None and sample_b is not None
    assert sample_a.poses["left_arm"] == Pose((0.11, 0.0, 0.0))
    assert sample_a.poses["right_arm"] == Pose((0.12, 0.0, 0.0))
    assert sample_b.poses["left_arm"] == Pose((0.21, 0.0, 0.0))
    assert sample_b.poses["right_arm"] == Pose((0.22, 0.0, 0.0))
    for sample in (sample_a, sample_b):
        assert sample.source_epoch == 7
        assert sample.sequence == 2
        assert sample.source_time_ns == 500
        assert sample.input_metadata["mocap_frame"]["motive_frame_number"] == 102


def test_mocap_teleoperator_marks_loss_and_missing_bodies_without_reuse():
    teleop = participant_mocap("A", 101, 102)
    frame = mocap_frame(bodies=(rigid_body(101, "A_left", 0.0, tracked=False),))

    teleop.ingest_frame(frame, available_time_ns=600)
    sample = teleop.read(tick_context("A"))

    assert sample is not None
    assert sample.poses == {"left_arm": None, "right_arm": None}
    assert sample.sample_metadata["left_arm"]["validity"] == "tracking_lost"
    assert sample.sample_metadata["right_arm"]["validity"] == "rigid_body_missing"


def test_mocap_participants_share_restart_epoch_at_the_same_frame():
    teleop_a = participant_mocap("A", 101, 102)
    teleop_b = participant_mocap("B", 201, 202)
    bodies = (
        rigid_body(101, "A_left", 0.11),
        rigid_body(102, "A_right", 0.12),
        rigid_body(201, "B_left", 0.21),
        rigid_body(202, "B_right", 0.22),
    )
    restarted = mocap_frame(
        epoch=8, sequence=0, motive_frame_number=3, receive_time_ns=900, bodies=bodies
    )

    assert teleop_a.ingest_frame(restarted, available_time_ns=1000)
    assert teleop_b.ingest_frame(restarted, available_time_ns=1000)
    sample_a = teleop_a.read(tick_context("A"))
    sample_b = teleop_b.read(tick_context("B"))

    assert sample_a is not None and sample_b is not None
    assert (sample_a.source_epoch, sample_a.sequence) == (8, 0)
    assert (sample_b.source_epoch, sample_b.sequence) == (8, 0)
    assert sample_a.input_metadata["mocap_frame"]["motive_frame_number"] == 3
    assert sample_b.input_metadata["mocap_frame"]["motive_frame_number"] == 3


def test_mocap_frame_roundtrip_and_validation():
    frame = mocap_frame(bodies=(rigid_body(101, "A_left", 0.11),))
    encoded = encode_mocap_frame(frame, dataflow_id=DATAFLOW)

    assert decode_mocap_frame(encoded, dataflow_id=DATAFLOW) == frame
    with pytest.raises(ValueError, match="unique"):
        MocapFrame(
            stream_id="motive_main",
            source_epoch=0,
            sequence=0,
            motive_frame_number=0,
            receive_time_ns=0,
            rigid_bodies=(
                rigid_body(101, "A_left", 0.0),
                rigid_body(101, "duplicate", 0.0),
            ),
        )


def test_motive_stream_source_confirms_restart_once_and_preserves_arrival_time():
    class Receiver:
        def start(self):
            pass

        def latest_frame(self):
            return None

        def close(self):
            pass

    source = MotiveStreamSource(
        MotiveStreamConfig("motive_main", restart_confirmation_frames=3),
        receiver_factory=lambda _config: Receiver(),
        initial_epoch=10,
    )
    source.connect()

    def raw(frame_number: int) -> dict:
        return {
            "frame_number": frame_number,
            "rigid_bodies": [],
            "received_monotonic_ns": 5_000 + frame_number,
        }

    first = source.ingest(raw(100))
    assert first is not None and first.source_epoch == 10
    assert source.ingest(raw(1)) is None
    assert source.ingest(raw(2)) is None
    restarted = source.ingest(raw(3))
    followup = source.ingest(raw(4))

    assert restarted is not None
    assert (restarted.source_epoch, restarted.sequence) == (11, 0)
    assert restarted.receive_time_ns == 5_003
    assert restarted.quality["epoch_changes"] == 1
    assert followup is not None
    assert (followup.source_epoch, followup.sequence) == (11, 1)


def test_mocap_target_mapping_requires_a_selector_and_rejects_bad_ids():
    with pytest.raises(ValueError, match="rigid_body or rigid_body_id"):
        MocapTargetMapping("left_arm")
    with pytest.raises(ValueError, match="nonnegative integer"):
        MocapTargetMapping("left_arm", rigid_body_id=-1)
    with pytest.raises(ValueError, match="Unknown mocap target"):
        MocapTargetMapping.from_mapping("left_arm", {"rigid_body": "A", "extra": 1})


def test_keyboard_teleoperator_is_one_stage_and_matches_bridge_samples():
    clock = ManualClock(1_000_000)
    teleop = KeyboardTeleoperator(
        "A",
        ARM_IDS,
        dataflow_id=DATAFLOW,
        period_ns=PERIOD_NS,
        scripted_events=({"at": 0, "key": "W", "pressed": True},),
        source_epoch=3,
        clock=clock,
    )
    ex = Experiment.load(DUAL)
    producer = keyboard_teleoperator_producer(
        teleop,
        ARM_IDS,
        dataflow_id=DATAFLOW,
        session_clock_id=ex.session_clock_id,
    )
    control = tick_control("A", time_ns=PERIOD_NS)

    assert producer.handle_control(episode_start()) is None
    direct = producer.handle_control(control, tick_host_ns=clock.now)

    assert direct is not None
    validate_participant_pose(direct, DATAFLOW)
    assert direct["message_type"] == PARTICIPANT_POSE_MESSAGE
    assert direct["participant_id"] == "A"
    assert direct["input_kind"] == "teleoperator"
    assert direct["source_epoch"] == 3
    assert direct["key_events"][0]["key"] == "W"
    assert "bridge" not in direct


def test_keyboard_scripted_motion_integrates_after_the_recorded_edge():
    clock = ManualClock(1_000_000)
    teleop = KeyboardTeleoperator(
        "A",
        ARM_IDS,
        dataflow_id=DATAFLOW,
        period_ns=PERIOD_NS,
        scripted_events=({"at": 0, "key": "W", "pressed": True},),
        source_epoch=3,
        clock=clock,
    )
    first = teleop.poll_input()
    assert first is not None
    assert first.poses["left_arm"] == Pose()

    clock.advance(PERIOD_NS)
    second = teleop.poll_input()

    assert second is not None
    assert second.sequence == first.sequence + 1
    assert second.poses["left_arm"] is not None
    assert second.poses["left_arm"].position[0] == pytest.approx(0.002)
    assert second.key_events == ()


def test_xr_snapshot_conversion_preserves_poses_missingness_and_hand_targets():
    config = XrControllerConfig(participant_id="A")
    snapshot = {
        "source_epoch": 2,
        "sequence": 9,
        "receive_time_ns": 500,
        "hands": {
            "left": {
                "pose": {
                    "position": [0.1, 0.2, 0.3],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "tracking_valid": True,
                "trigger": 0.1,
                "grip": 0.4,
            },
            "right": {
                "pose": None,
                "tracking_valid": False,
                "trigger": 0.0,
                "grip": 0.0,
            },
        },
    }

    sample = xr_snapshot_to_sample(config, snapshot, available_time_ns=650)

    assert sample.source_epoch == 2
    assert sample.sequence == 9
    assert sample.source_time_ns == 500
    assert sample.available_time_ns == 650
    assert sample.poses["left_arm"] == Pose((0.1, 0.2, 0.3))
    assert sample.poses["right_arm"] is None
    assert sample.hand_targets["left_arm"]["opening_fraction"] == pytest.approx(0.6)
    assert sample.sample_metadata["right_arm"]["validity"] == "tracking_lost"


def test_xr_teleoperator_without_runtime_fails_explicitly():
    from body_integration_toolkit.teleoperators import XrControllerTeleoperator

    teleop = XrControllerTeleoperator(XrControllerConfig(participant_id="A"))
    with pytest.raises(XrRuntimeUnavailable, match="OpenXR"):
        teleop.connect()


class MockLeRobotPolicy:
    def __init__(self, action) -> None:
        self.action = action
        self.calls = 0

    def select_action(self, observation):
        self.calls += 1
        return self.action


def lerobot_config() -> LeRobotPolicyConfig:
    return LeRobotPolicyConfig(
        participant_id="A",
        checkpoint="mock-checkpoint",
        arm_ids=ARM_IDS,
    )


def test_lerobot_action_separates_observation_and_inference_completion_times():
    clock = StepClock(1_000_000, 1_000)
    policy = MockLeRobotPolicy(
        {"poses": {"left_arm": Pose((0.1, 0.0, 0.0)), "right_arm": None}}
    )
    participant = LeRobotParticipantPolicy(lerobot_config(), policy=policy, clock=clock)

    participant.observe(camera_frame={"camera_id": "head_center"}, body_state=None)
    action = participant.predict(tick_context("A"))

    assert action is not None
    assert action.source_time_ns == 1_000_000
    assert action.available_time_ns == 1_002_000
    assert action.available_time_ns > action.source_time_ns
    sample = policy_action_to_sample(action)
    assert sample.source_time_ns == action.source_time_ns
    assert sample.available_time_ns == action.available_time_ns
    assert sample.poses["left_arm"] == Pose((0.1, 0.0, 0.0))
    assert sample.poses["right_arm"] is None


def test_lerobot_missing_observation_produces_explicit_participant_absence():
    participant = LeRobotParticipantPolicy(
        lerobot_config(),
        policy=MockLeRobotPolicy({}),
        clock=StepClock(1_000_000, 1_000),
    )
    producer = policy_producer(
        participant,
        ARM_IDS,
        dataflow_id=DATAFLOW,
        session_clock_id="session_clock",
    )

    producer.handle_control(episode_start())
    message = producer.handle_control(tick_control("A"), tick_host_ns=1_000_000)

    assert message is not None
    validate_participant_pose(message, DATAFLOW)
    assert message["input_adapter"] == "no_input_observed"
    assert message["source_epoch"] is None
    assert message["source_time_ns"] is None
    assert message["poses"] == {"left_arm": None, "right_arm": None}
    assert message["samples"]["left_arm"]["validity"] == "no_input_observed"


def test_lerobot_pending_async_inference_is_distinct_from_missing_observation():
    clock = StepClock(1_000_000, 1_000)
    policy = MockLeRobotPolicy(None)
    participant = LeRobotParticipantPolicy(lerobot_config(), policy=policy, clock=clock)

    assert participant.predict(tick_context("A")) is None
    participant.observe(camera_frame={"camera_id": "head_center"})
    action = participant.predict(tick_context("A"))

    assert action is not None
    assert action.poses == {"left_arm": None, "right_arm": None}
    assert action.input_metadata["inference"]["status"] == "inference_pending"
    assert action.available_time_ns > action.source_time_ns


def test_lerobot_action_chunks_keep_original_observation_and_inference_times():
    clock = StepClock(1_000_000, 1_000)
    policy = MockLeRobotPolicy(
        [
            {"poses": {"left_arm": Pose((0.1, 0.0, 0.0)), "right_arm": None}},
            {"poses": {"left_arm": Pose((0.2, 0.0, 0.0)), "right_arm": None}},
        ]
    )
    participant = LeRobotParticipantPolicy(lerobot_config(), policy=policy, clock=clock)
    participant.observe(camera_frame={"camera_id": "head_center"})

    first = participant.predict(tick_context("A", tick=0))
    second = participant.predict(tick_context("A", tick=1))

    assert first is not None and second is not None
    assert policy.calls == 1
    assert first.source_time_ns == second.source_time_ns
    assert first.available_time_ns == second.available_time_ns
    assert first.sequence != second.sequence
    assert first.input_metadata["inference"]["chunk_index"] == 0
    assert second.input_metadata["inference"]["chunk_index"] == 1
    assert second.poses["left_arm"] == Pose((0.2, 0.0, 0.0))


def test_lerobot_runtime_import_is_lazy_and_unavailable_runtime_is_explicit():
    policy = LeRobotParticipantPolicy(lerobot_config())
    with pytest.raises(PolicyRuntimeUnavailable, match="lerobot"):
        policy.connect()


def test_scripted_source_matches_experiment_packets_and_labels_source_kind():
    ex = Experiment.load(DUAL)
    control = tick_control("A", tick=2, time_ns=2 * PERIOD_NS)
    source = ScriptedSource.from_experiment(ex, "A", dataflow_id=DATAFLOW)

    assert source.handle_control(episode_start()) is None
    message = source.handle_control(control)

    assert message is not None
    validate_participant_pose(message, DATAFLOW)
    assert message["message_type"] == PARTICIPANT_POSE_MESSAGE
    assert message["input_kind"] == "source"
    assert message["participant_id"] == "A"
    direct_episode = ex.select("equal")[0]
    direct_tick = next(
        item for item in packets(ex, [direct_episode]) if item.get("tick") == 2
    )
    expected = {arm: direct_tick["samples"][arm]["A"]["pose"] for arm in ex.arm_ids}
    assert message["poses"] == expected
    assert message["sequence"] == 2


def test_scripted_source_tracking_loss_marks_only_the_affected_arm_missing():
    ex = Experiment.load(DUAL)
    events = [
        {"operator": "A", "kind": "tracking_lost", "targets": ["left_arm"], "tick": 1}
    ]
    source = ScriptedSource.from_experiment(ex, "A", dataflow_id=DATAFLOW)
    source.handle_control(episode_start())
    message = source.handle_control(tick_control("A", tick=1, events=events))

    assert message is not None
    assert message["poses"]["left_arm"] is None
    assert message["poses"]["right_arm"] is not None


def test_replay_source_preserves_recorded_canonical_times_and_samples(tmp_path):
    ex = Experiment.load(MINIMAL)
    ex.config["ticks_per_episode"] = 3
    ex.validate()
    episodes = ex.select("solo")
    session = tmp_path / "source-session"
    run_session(ex, episodes, packets(ex, episodes), session, backend="mock")
    plan = CanonicalReplayPlan.load(session)
    controls = plan.control_messages(ex, dataflow_id=DATAFLOW)
    tick = next(control for control in controls if control["control_kind"] == "tick")

    source = ReplaySource(plan, ex, "A", dataflow_id=DATAFLOW)
    replayed = source.handle_control(tick)

    assert replayed is not None
    validate_participant_pose(replayed, DATAFLOW)
    assert replayed["message_type"] == PARTICIPANT_POSE_MESSAGE
    assert replayed["input_kind"] == "source"
    assert replayed["participant_id"] == "A"
    assert replayed["poses"]["left_arm"] is not None
    assert replayed["source_epoch"] == 0
    assert replayed["sequence"] == tick["tick"]
    assert replayed["source_time_ns"] == tick["time_ns"]
    assert replayed["available_time_ns"] == tick["time_ns"]
    assert replayed["input_origin"]["kind"] == "sealed_session"


@pytest.mark.parametrize(
    "module_name",
    [
        "nodes.mocap_source",
        "nodes.teleop.keyboard",
        "nodes.teleop.mocap",
        "nodes.teleop.xr_controller",
        "nodes.policies.lerobot",
        "nodes.sources.scripted",
        "nodes.sources.replay",
    ],
)
def test_new_dora_nodes_import_without_starting(module_name):
    module = importlib.import_module(module_name)
    assert callable(module.main)


def test_mocap_node_stamps_tick_and_frame_times_before_decoding(monkeypatch):
    """Observation stamps must exclude decode work, as in the legacy bridge."""
    from body_integration_toolkit.teleoperators import node_runtime

    clock_now = 10_000

    def read_clock():
        return clock_now

    control_payload = {
        "message_type": "trial_control",
        "schema_version": 1,
        "dataflow_id": "flow",
        "control_kind": "tick",
    }
    events = iter(
        [
            {"type": "INPUT", "id": "trial_control", "value": control_payload},
            {"type": "STOP"},
        ]
    )

    class FakeNode:
        def dataflow_id(self):
            return "flow"

        def next(self):
            return next(events)

        def send_output(self, _port, _payload):
            pass

    control_stamps = []

    class FakeProducer:
        def handle_control(self, control, *, tick_host_ns=None):
            control_stamps.append(tick_host_ns)
            return None

    class FakeTeleop:
        def connect(self):
            pass

    def delayed_decode(value, **_kwargs):
        nonlocal clock_now
        clock_now += 700
        return value

    monkeypatch.setattr(node_runtime, "monotonic_ns", read_clock)
    monkeypatch.setattr(node_runtime, "decode_arrow_packet", delayed_decode)
    monkeypatch.setattr(node_runtime, "mocap_spec", lambda _ex, _p: {})
    monkeypatch.setattr(
        node_runtime.MocapTeleoperator, "from_mapping", lambda *_a: FakeTeleop()
    )
    monkeypatch.setattr(
        node_runtime, "mocap_teleoperator_producer", lambda *a, **k: FakeProducer()
    )
    monkeypatch.setattr(
        node_runtime.ExperimentSampleMetadata, "optional", lambda *_a: None
    )

    class FakeExperiment:
        session_clock_id = "control_tick"

    node_runtime.run_mocap_node(FakeNode(), cast(Experiment, FakeExperiment()), "A")

    assert control_stamps == [10_000]
