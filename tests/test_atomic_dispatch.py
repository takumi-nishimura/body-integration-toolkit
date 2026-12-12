"""Regression tests for all-candidates-before-write arm dispatch."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.contracts import ArmCommand, Pose, SendResult
from body_integration_toolkit.runtime import (
    ControlEpisode,
    backend_lifecycle,
    raise_if_control_fault,
)
from body_integration_toolkit.scenario import Experiment, frames

ROOT = Path(__file__).resolve().parents[1]
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"


def one_tick_experiment() -> tuple[Experiment, dict]:
    ex = Experiment.load(DUAL)
    episode = copy.deepcopy(ex.episodes[0])
    episode.update(
        id="atomic_dispatch", active_targets=list(ex.arm_ids), weights={"A": 1}
    )
    episode.pop("weight_changes", None)
    episode.pop("events", None)
    ex.config["ticks_per_episode"] = 3
    ex.config["episodes"] = [episode]
    ex.validate()
    return ex, episode


def test_control_collects_every_arm_candidate_before_arm_or_hand_writes():
    events: list[tuple[str, str]] = []

    class OrderingMock(MockBackend):
        def send(self, target_id: str, target: Pose) -> SendResult:
            events.append(("arm_write", target_id))
            return super().send(target_id, target)

        def send_hand(self, target_id: str, command):
            events.append(("hand_write", target_id))
            return super().send_hand(target_id, command)

    ex, episode = one_tick_experiment()
    body = OrderingMock(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    trial = ControlEpisode(
        ex,
        dict(ex.control_parameters),
        clock_id=ex.session_clock_id,
        clock_epoch=0,
        decision_observer=lambda _frame, arm, _decision: events.append(
            ("decision", arm)
        ),
    )
    frame = next(frames(ex, episode))
    with backend_lifecycle(body) as active:
        active.enable()
        record = trial.step(frame, active)

    assert record["control_fault"] is None
    decisions = [index for index, event in enumerate(events) if event[0] == "decision"]
    arm_writes = [
        index for index, event in enumerate(events) if event[0] == "arm_write"
    ]
    hand_writes = [
        index for index, event in enumerate(events) if event[0] == "hand_write"
    ]
    assert len(decisions) == len(arm_writes) == len(hand_writes) == 2
    assert max(decisions) < min(arm_writes)
    assert max(arm_writes) < min(hand_writes)


class ContractBatchInspector:
    """Conditional test double for the batch-inspector boundary, not geometry."""

    def __init__(self, rejected: dict[str, str] | None = None) -> None:
        self.rejected = rejected or {}
        self.calls: list[tuple[set[str], Any]] = []

    def __call__(self, mirror, targets, safety_config):
        self.calls.append((set(targets), safety_config))
        arms = {}
        for arm_id in targets:
            reason = self.rejected.get(arm_id, "")
            joints = ()
            if not reason:
                joints = tuple(
                    float(value) for value in mirror.data.qpos[mirror.arms[arm_id].qpos]
                )
            arms[arm_id] = {
                "joint_positions": joints,
                "reason": reason,
                "evidence": {"contract_target": arm_id},
            }
        clear = not any(item["reason"] for item in arms.values())
        return {
            "status": "clear" if clear else "rejected",
            "reason": "" if clear else "contract_batch_rejection",
            "evidence": {
                "contract_double": True,
                "inspected_targets": sorted(targets),
                "safety_config": safety_config,
            },
            "arms": arms,
        }


def _current_tcp_commands(backend, offset_m: float = 0.01) -> tuple[ArmCommand, ...]:
    commands = []
    for index, (arm_id, state) in enumerate(sorted(backend.observe().items()), start=1):
        x, y, z = state.pose.position
        target = Pose((x + offset_m, y, z), state.pose.quaternion_xyzw)
        commands.append(ArmCommand(arm_id, target, index))
    return tuple(commands)


@pytest.mark.parametrize(
    ("backend_kind", "exit_code"), [("mock", 17), ("mujoco", None)]
)
@pytest.mark.parametrize("boundary", ["direct", "arrow"])
def test_batch_write_preserves_system_exit_and_skips_later_arm(
    monkeypatch, backend_kind, exit_code, boundary
):
    ex, episode = one_tick_experiment()
    clock_id = ex.session_clock_id
    attempts = []

    def interrupted_write(*args):
        attempts.append(args[0])
        raise SystemExit(exit_code)

    if backend_kind == "mock":
        backend = MockBackend(ex.body.arms, clock_id=clock_id, clock_epoch=0)
        monkeypatch.setattr(backend, "send", interrupted_write)
    else:
        pytest.importorskip("mujoco")
        from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
        from tests.xarm_fixtures import XARM7_ASSETS

        backend = MujocoBackend(
            ex.body.arms,
            XARM7_ASSETS,
            batch_inspector=ContractBatchInspector(),
            batch_safety_config={"gripper_motion_model": "full_travel_envelope"},
            clock_id=clock_id,
            clock_epoch=0,
        )
        monkeypatch.setattr(backend, "_write_arm_batch", interrupted_write)

    trial = ControlEpisode(
        ex, dict(ex.control_parameters), clock_id=clock_id, clock_epoch=0
    )
    with backend_lifecycle(backend):
        backend.enable()
        record = trial.step(next(frames(ex, episode)), backend)
        if boundary == "arrow":
            pytest.importorskip("pyarrow")
            from body_integration_toolkit.transport import (
                arrow_packet,
                decode_arrow_packet,
            )

            record = decode_arrow_packet(
                arrow_packet({"message_type": "session_record", **record})
            )
        with pytest.raises(SystemExit) as error:
            raise_if_control_fault(record)

    assert error.value.code == exit_code
    left = record["targets"]["left_arm"]["command_result"]
    right = record["targets"]["right_arm"]["command_result"]
    assert left["outcome"] == "unknown" and left["attempted"]
    assert left["exception"]["system_exit_code"] == exit_code
    assert right["outcome"] == "not_sent" and not right["attempted"]
    assert len(attempts) == 1


def test_mujoco_batch_rejection_mutates_no_ctrl_or_marker():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from tests.xarm_fixtures import XARM7_ASSETS, dual_xarm7_arms

    inspector = ContractBatchInspector({"right_arm": "contract_collision"})
    sim = MujocoBackend(
        dual_xarm7_arms(),
        XARM7_ASSETS,
        batch_inspector=inspector,
        batch_safety_config={
            "contract": "test",
            "gripper_motion_model": "full_travel_envelope",
        },
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    commands = _current_tcp_commands(sim)
    ctrl = sim.data.ctrl.copy()
    mocap_pos = sim.data.mocap_pos.copy()
    mocap_quat = sim.data.mocap_quat.copy()

    batch = sim.send_batch(commands)

    assert not batch.write_authorized
    assert len(inspector.calls) == 1
    assert inspector.calls[0] == (
        {"left_arm", "right_arm"},
        {"contract": "test", "gripper_motion_model": "full_travel_envelope"},
    )
    assert [result.outcome for result in batch.results] == ["rejected", "rejected"]
    assert all(result.send_result is not None for result in batch.results)
    for result in batch.results:
        assert result.send_result is not None
        assert result.send_result.accepted_target is None
    np.testing.assert_array_equal(sim.data.ctrl, ctrl)
    np.testing.assert_array_equal(sim.data.mocap_pos, mocap_pos)
    np.testing.assert_array_equal(sim.data.mocap_quat, mocap_quat)
    sim.close()


def test_mujoco_clear_batch_inspects_once_then_writes_both_arms():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from tests.xarm_fixtures import XARM7_ASSETS, dual_xarm7_arms

    inspector = ContractBatchInspector()
    sim = MujocoBackend(
        dual_xarm7_arms(),
        XARM7_ASSETS,
        batch_inspector=inspector,
        batch_safety_config={
            "contract": "test",
            "gripper_motion_model": "full_travel_envelope",
        },
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    commands = _current_tcp_commands(sim)
    before_pos = sim.data.mocap_pos.copy()

    batch = sim.send_batch(commands)

    assert batch.write_authorized
    assert len(inspector.calls) == 1
    assert [result.outcome for result in batch.results] == ["accepted", "accepted"]
    assert all(result.send_result is not None for result in batch.results)
    for result in batch.results:
        assert result.send_result is not None
        assert len(result.send_result.sent_values) == 7
    for command in commands:
        arm = sim._arms[command.target_id]
        np.testing.assert_allclose(
            sim.data.mocap_pos[arm.marker], command.target.position
        )
        assert not np.allclose(sim.data.mocap_pos[arm.marker], before_pos[arm.marker])
    sim.close()


def test_mock_batch_preserves_partial_write_receipts_and_stops_after_unknown_write():
    class FailingMock(MockBackend):
        def send(self, target_id: str, target: Pose) -> SendResult:
            if target_id == "left_arm":
                raise RuntimeError("first write lost")
            return super().send(target_id, target)

    ex, _episode = one_tick_experiment()
    body = FailingMock(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    body.connect()
    body.prepare()
    body.enable()
    states = body.observe()
    commands = tuple(
        ArmCommand(arm, states[arm].pose, index)
        for index, arm in enumerate(("left_arm", "right_arm"), start=1)
    )

    batch = body.send_batch(commands)

    by_arm = {result.target_id: result for result in batch.results}
    assert by_arm["left_arm"].outcome == "unknown"
    assert by_arm["left_arm"].exception is not None
    assert by_arm["left_arm"].exception["type"] == "RuntimeError"
    assert by_arm["right_arm"].outcome == "not_sent"
    assert by_arm["right_arm"].reason == "batch_aborted_after_unknown_write"
    assert by_arm["right_arm"].send_result is not None
    assert by_arm["right_arm"].send_result.accepted_target is None
    body.close()


def test_runtime_batch_rejection_blocks_every_arm_and_hand_write():
    class RejectingBatchMock(MockBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.arm_writes = []
            self.hand_writes = []

        def send(self, target_id, target):
            self.arm_writes.append(target_id)
            return super().send(target_id, target)

        def send_hand(self, target_id, command):
            self.hand_writes.append(target_id)
            return super().send_hand(target_id, command)

        def send_batch(self, commands):
            from body_integration_toolkit.backends.batch import rejected_arm_result

            return BatchSendResult(
                tuple(
                    rejected_arm_result(command, "batch_test_collision")
                    for command in commands
                ),
                False,
                "batch_test_collision",
            )

    from body_integration_toolkit.contracts import BatchSendResult

    ex, episode = one_tick_experiment()
    body = RejectingBatchMock(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    trial = ControlEpisode(
        ex, dict(ex.control_parameters), clock_id=ex.session_clock_id, clock_epoch=0
    )
    frame = next(frames(ex, episode))
    with backend_lifecycle(body) as active:
        active.enable()
        record = trial.step(frame, active)

    assert body.arm_writes == []
    assert body.hand_writes == []
    assert record["control_fault"] is None
    for target in record["targets"].values():
        assert target["command_result"]["outcome"] == "rejected"
        assert target["command_result"]["attempted"] is False
        assert target["command_result"]["reason"] == "batch_test_collision"
    for hand in record["hands"].values():
        assert hand["command_result"]["outcome"] == "not_sent"
        assert hand["command_result"]["attempted"] is False
        assert hand["command_result"]["reason"] == "batch_test_collision"


def test_send_batch_rpc_roundtrip_validates_correlation_and_preserves_receipts():
    from body_integration_toolkit.workflow.backend_client import RemoteBodyBackend
    from body_integration_toolkit.workflow.body_server import WorkflowBodyServer

    ex, _episode = one_tick_experiment()
    local = MockBackend(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    server = WorkflowBodyServer(local)
    remote = RemoteBodyBackend(
        lambda request: server.handle(request).response,
        request_enricher=lambda request: {
            **request,
            "episode_id": "atomic_dispatch",
            "tick": 0,
        },
    )
    remote.connect()
    remote.prepare()
    remote.enable()
    states = remote.observe()
    commands = []
    for index, arm in enumerate(("left_arm", "right_arm"), start=1):

        class Decision:
            command_id = index

        remote.note_decision(arm, Decision())
        commands.append(ArmCommand(arm, states[arm].pose, index))

    batch = remote.send_batch(commands)

    assert batch.write_authorized
    assert [result.outcome for result in batch.results] == ["accepted", "accepted"]
    assert all(result.send_result is not None for result in batch.results)
    operations = remote.operation_report()
    assert operations[-1]["operation"] == "send_batch"
    assert operations[-1]["ok"] is True

    remote.disconnect()
    duplicate = server.handle(
        {
            "operation": "send_batch",
            "request_id": 7,
            "episode_id": "atomic_dispatch",
            "tick": 0,
            "commands": [
                {
                    "target_id": command.target_id,
                    "target": {
                        "position": command.target.position,
                        "quaternion_xyzw": command.target.quaternion_xyzw,
                    },
                    "command_id": command.command_id,
                }
                for command in commands
            ],
        }
    )
    assert duplicate.response["ok"] is False
    assert "duplicate logical body operation" in duplicate.response["error"]["message"]


def test_xarm_batch_preparation_fails_closed_when_the_inspector_is_missing():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from body_integration_toolkit.backends.xarm_batch import prepare_xarm_batch
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
    )

    safety = dual_xarm7_safety()
    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=safety,
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    command = _current_tcp_commands(sim)[0]
    ctrl = sim.data.ctrl.copy()

    preparation = prepare_xarm_batch((command,), sim._safety_mirror, None, safety)

    assert not preparation.write_authorized
    assert preparation.rejections[0].outcome == "rejected"
    assert preparation.rejections[0].reason == "batch_geometry_unavailable"
    assert preparation.rejections[0].attempted is False
    np.testing.assert_array_equal(sim.data.ctrl, ctrl)
    sim.close()


def test_hand_only_bounded_default_inspects_stationary_arms_once_with_full_envelope():
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from body_integration_toolkit.backends.xarm_certification import inspect_xarm_batch
    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
    )

    safety = dual_xarm7_safety()
    calls = []

    def counting_inspector(mirror, targets, safety_config):
        calls.append((dict(targets), safety_config))
        return inspect_xarm_batch(mirror, targets, safety_config)

    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_inspector=counting_inspector,
        batch_safety_config=safety,
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    before = sim.observe()
    arm_ctrl = {
        arm_id: sim.data.ctrl[binding.actuators].copy()
        for arm_id, binding in sim._arms.items()
    }

    result = sim.send_hand("left_arm", trigger_input(0.45))

    assert result.accepted_command is not None
    assert len(calls) == 1
    targets, passed_safety = calls[0]
    assert passed_safety == replace(safety, gripper_motion_model="full_travel_envelope")
    assert set(targets) == {"left_arm", "right_arm"}
    for arm_id, target in targets.items():
        assert target == before[arm_id].pose
    for arm_id, ctrl in arm_ctrl.items():
        np.testing.assert_array_equal(sim.data.ctrl[sim._arms[arm_id].actuators], ctrl)
    sim.close()


def test_fixed_hand_snapshot_rejects_new_motion_and_in_flight_hand():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import XARM7_ASSETS, XARM7_GRIPPER, dual_xarm7_arms

    inspector = ContractBatchInspector()
    safety = {"gripper_motion_model": "fixed_at_snapshot"}
    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_inspector=inspector,
        batch_safety_config=safety,
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    moving = sim.send_hand("left_arm", trigger_input(0.2))
    assert moving.accepted_command is None
    assert moving.reason == "batch_hand_motion_forbidden"

    sim._batch_safety_config = {"gripper_motion_model": "full_travel_envelope"}
    accepted = sim.send_hand("left_arm", trigger_input(0.2))
    assert accepted.accepted_command is not None
    sim._batch_safety_config = safety
    command = _current_tcp_commands(sim)[0]
    batch = sim.send_batch((command,))
    assert not batch.write_authorized
    assert batch.results[0].reason == "batch_hand_in_flight"
    sim.close()


def test_unmodeled_hand_geometry_rejects_before_writes():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from tests.xarm_fixtures import XARM7_ASSETS, XARM7_GRIPPER, dual_xarm7_arms

    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_inspector=ContractBatchInspector(),
        batch_safety_config={"gripper_motion_model": "unmodeled"},
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    ctrl = sim.data.ctrl.copy()
    batch = sim.send_batch(_current_tcp_commands(sim))
    assert not batch.write_authorized
    assert all(
        result.reason == "batch_hand_geometry_unmodeled" for result in batch.results
    )
    np.testing.assert_array_equal(sim.data.ctrl, ctrl)
    sim.close()


@pytest.mark.parametrize(("intent", "expected"), [("hold", False), ("close", True)])
def test_control_passes_one_tick_hand_motion_hint_before_arm_batch(intent, expected):
    hints = []

    class HintMock(MockBackend):
        def set_batch_hand_motion_hint(self, moving: bool) -> None:
            hints.append(moving)

    ex, episode = one_tick_experiment()
    body = HintMock(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    trial = ControlEpisode(
        ex, dict(ex.control_parameters), clock_id=ex.session_clock_id, clock_epoch=0
    )
    frame = next(frames(ex, episode))
    for arm_samples in frame["samples"].values():
        arm_samples["A"]["gripper"] = {
            "opening_fraction": 1.0,
            "unit": "fraction_of_xarm_gripper_driver_travel",
            "convention": "1_open_0_closed",
            "intent": intent,
        }
    with backend_lifecycle(body) as active:
        active.enable()
        record = trial.step(frame, active)

    assert record["control_fault"] is None
    assert hints == [expected]


def test_stationary_hand_hint_switches_full_envelope_to_fixed_snapshot_once():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from tests.xarm_fixtures import XARM7_ASSETS, XARM7_GRIPPER, dual_xarm7_arms

    inspector = ContractBatchInspector()
    safety = {"gripper_motion_model": "full_travel_envelope"}
    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_inspector=inspector,
        batch_safety_config=safety,
    )
    sim.connect()
    sim.prepare()
    sim.enable()

    sim.set_batch_hand_motion_hint(False)
    first = sim.send_batch(_current_tcp_commands(sim))
    second = sim.send_batch(_current_tcp_commands(sim))

    assert first.write_authorized and second.write_authorized
    assert inspector.calls[0][1]["gripper_motion_model"] == "fixed_at_snapshot"
    assert inspector.calls[1][1]["gripper_motion_model"] == "full_travel_envelope"
    sim.close()


@pytest.mark.parametrize("moving_hint", [True, False])
def test_hand_motion_hint_never_weakens_unknown_or_in_flight_hand(moving_hint):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from tests.xarm_fixtures import XARM7_ASSETS, XARM7_GRIPPER, dual_xarm7_arms

    inspector = ContractBatchInspector()
    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_inspector=inspector,
        batch_safety_config={"gripper_motion_model": "full_travel_envelope"},
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    if moving_hint:
        sim.set_batch_hand_motion_hint(True)
    else:
        sim._hand_stationary_samples["left_arm"] = 0
        sim.set_batch_hand_motion_hint(False)

    batch = sim.send_batch(_current_tcp_commands(sim))

    assert batch.write_authorized
    assert inspector.calls[0][1]["gripper_motion_model"] == "full_travel_envelope"
    sim.close()


def test_bounded_gripper_requires_physics_history_and_full_replacement_before_opening():
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        bounded_window_ns=5_000_000_000,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:

        def submit(hint, commands):
            sim.set_batch_hand_motion_hint(hint)
            batch = sim.send_batch(commands)
            assert batch.write_authorized, batch.reason
            return batch.evidence["batch_inspection"]["batch"]["collision_model"][
                "gripper_motion_model"
            ]

        commands = _current_tcp_commands(sim)
        for _ in range(3):
            sim.advance(0)
        assert submit(False, commands) == "full_travel_envelope"
        sim.advance(65_000_000_000)
        commands = _current_tcp_commands(sim)
        assert submit(False, commands) == "bounded_at_snapshot"
        assert sim.send_hand("left_arm", trigger_input(0.2)).accepted_command is None
        assert submit(True, commands[:1]) == "full_travel_envelope"
        assert sim.send_hand("left_arm", trigger_input(0.2)).accepted_command is None
        assert submit(True, commands) == "full_travel_envelope"
        assert (
            sim.send_hand("left_arm", trigger_input(0.2)).accepted_command is not None
        )
        assert submit(False, commands) == "full_travel_envelope"


def _bounded_batch_for(sim, hint=False, offset_m=0.0):
    if hint is not None:
        sim.set_batch_hand_motion_hint(hint)
    batch = sim.send_batch(_current_tcp_commands(sim, offset_m))
    assert batch.write_authorized, batch.reason
    return batch


def _bounded_model_for(sim, hint=False, offset_m=0.0):
    batch = _bounded_batch_for(sim, hint, offset_m)
    return batch.evidence["batch_inspection"]["batch"]["collision_model"][
        "gripper_motion_model"
    ]


def _bounded_fallback_evidence_for(sim, hint=False, offset_m=0.0):
    batch = _bounded_batch_for(sim, hint, offset_m)
    return batch, batch.evidence["batch_inspection"]["bounded_fallback"]


def _state_machine_preparation(sim, commands, outcome):
    from body_integration_toolkit.backends.batch import rejected_arm_result
    from body_integration_toolkit.backends.xarm_batch import XArmBatchPreparation

    authorized, reason, *rest = outcome
    evidence = {"implementation": "bounded_state_machine_test"}
    if len(rest) > 1:
        evidence.update(rest[1])
    if authorized:
        joints = (
            rest[0]
            if rest
            else {
                command.target_id: tuple(
                    float(value)
                    for value in sim.data.qpos[sim._arms[command.target_id].qpos]
                )
                for command in commands
            }
        )
        return XArmBatchPreparation(True, "", evidence, joints, ())
    return XArmBatchPreparation(
        False,
        reason,
        evidence,
        {},
        tuple(rejected_arm_result(command, reason) for command in commands),
    )


def _patch_state_machine_preparations(monkeypatch, sim, outcomes):
    from body_integration_toolkit.backends.sim import mujoco as backend_mujoco
    from body_integration_toolkit.backends.xarm_batch import gripper_motion_model

    calls = []

    def fake_prepare(items, mirror, inspector, safety_config):
        model = gripper_motion_model(safety_config)
        calls.append(model)
        return _state_machine_preparation(sim, tuple(items), outcomes[model])

    monkeypatch.setattr(backend_mujoco, "prepare_xarm_batch", fake_prepare)
    return calls


def _state_machine_safety():
    from dataclasses import replace

    from tests.xarm_fixtures import dual_xarm7_safety

    return replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        settle_time_ns=0,
    )


def test_bounded_full_retry_classification_is_positive_operational_allowlist():
    from body_integration_toolkit.backends.sim.mujoco import (
        _BOUNDED_FULL_RETRY_REASONS,
    )

    assert _BOUNDED_FULL_RETRY_REASONS == frozenset(
        {
            "path_clearance_violation",
            "sweep_uncertainty_unresolved",
            "configuration_check_budget_exhausted",
            "tcp_outside_workspace_bounds",
            "ik_no_convergence",
        }
    )


def test_bounded_full_retry_per_arm_classification_is_explicit_operational_allowlist():
    from body_integration_toolkit.backends.sim.mujoco import (
        _BOUNDED_FULL_RETRY_PER_ARM_REASONS,
    )

    assert _BOUNDED_FULL_RETRY_PER_ARM_REASONS == frozenset(
        {
            "path_clearance_violation",
            "sweep_uncertainty_unresolved",
            "configuration_check_budget_exhausted",
            "tcp_outside_workspace_bounds",
            "ik_no_convergence",
            "batch_rejected_by_other_arm",
            "batch_not_evaluated_after_bounds_reject",
        }
    )


def test_bounds_companion_reason_allows_full_envelope_retry(monkeypatch):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.batch import rejected_arm_result
    from body_integration_toolkit.backends.sim import mujoco as backend_mujoco
    from body_integration_toolkit.backends.xarm_batch import (
        XArmBatchPreparation,
        gripper_motion_model,
    )
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        calls = []

        def fake_prepare(items, mirror, inspector, safety_config):
            model = gripper_motion_model(safety_config)
            calls.append(model)
            if model == "bounded_at_snapshot":
                arm_reasons = {
                    "left_arm": "tcp_outside_workspace_bounds",
                    "right_arm": "batch_not_evaluated_after_bounds_reject",
                }
                return XArmBatchPreparation(
                    False,
                    "tcp_outside_workspace_bounds",
                    {"implementation": "bounds_companion_test"},
                    {},
                    tuple(
                        rejected_arm_result(command, arm_reasons[command.target_id])
                        for command in items
                    ),
                )
            return _state_machine_preparation(sim, tuple(items), (True, ""))

        monkeypatch.setattr(backend_mujoco, "prepare_xarm_batch", fake_prepare)
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert batch.write_authorized
        assert calls == ["bounded_at_snapshot", "full_travel_envelope"]
        assert [result.outcome for result in batch.results] == [
            "accepted",
            "accepted",
        ]


def test_bounded_attempt_evidence_preserves_scaling_space_and_escape_conditions():
    from types import SimpleNamespace

    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend

    preparation = SimpleNamespace(
        write_authorized=True,
        reason="",
        evidence={
            "motion_scaling": {
                "certificate": "escape_non_worsening",
                "fraction": 0.25,
                "original_reason": "path_clearance_violation",
                "fraction_space": "joint_linear",
                "search": "bisection_joint_interpolation",
                "iterations": 5,
                "escape_margin_m": 0.019,
            },
            "escape_acceptance": {
                "kind": "non_worsening",
                "comparison": "aggregate_minimum",
                "static_certified_clearance_m": 0.01905,
                "tolerance_m": 0.00005,
                "escape_margin_m": 0.019,
                "path_certified_clearance_m": 0.01901,
                "standard_reason": "path_clearance_violation",
            },
        },
    )

    assert MujocoBackend._bounded_attempt_evidence(preparation) == {
        "attempted": True,
        "write_authorized": True,
        "certificate": "escape_non_worsening",
        "fraction": 0.25,
        "original_reason": "path_clearance_violation",
        "fraction_space": "joint_linear",
        "search": "bisection_joint_interpolation",
        "iterations": 5,
        "escape_margin_m": 0.019,
        "escape_acceptance": {
            "kind": "non_worsening",
            "comparison": "aggregate_minimum",
            "static_certified_clearance_m": 0.01905,
            "tolerance_m": 0.00005,
            "escape_margin_m": 0.019,
            "path_certified_clearance_m": 0.01901,
            "standard_reason": "path_clearance_violation",
        },
    }


def test_bounded_write_rollout_validates_exact_joints_matching_unscaled_candidate(
    monkeypatch,
):
    pytest.importorskip("mujoco")
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        unscaled, unscaled_diagnostic = sim._window_candidate_diagnostic(commands)
        assert unscaled is not None
        assert unscaled_diagnostic.valid
        calls = _patch_state_machine_preparations(
            monkeypatch,
            sim,
            {
                "bounded_at_snapshot": (True, "", unscaled),
                "full_travel_envelope": (True, ""),
            },
        )
        window_calls = []
        rollout_calls = []
        events = []
        original_window = sim._window_candidate_diagnostic
        original_rollout = sim._rollout_diagnostic
        original_write = sim._write_arm_batch

        def window_spy(items):
            window_calls.append(items)
            return original_window(items)

        def rollout_spy(goals):
            events.append("rollout")
            rollout_calls.append(goals)
            return original_rollout(goals)

        def write_spy(arm, target, ctrl):
            events.append("write")
            return original_write(arm, target, ctrl)

        monkeypatch.setattr(sim, "_window_candidate_diagnostic", window_spy)
        monkeypatch.setattr(sim, "_rollout_diagnostic", rollout_spy)
        monkeypatch.setattr(sim, "_write_arm_batch", write_spy)
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert batch.write_authorized
        assert calls == ["bounded_at_snapshot"]
        assert window_calls == []
        assert rollout_calls == [unscaled]
        assert events == ["rollout", "write", "write"]
        evidence = batch.evidence["batch_inspection"]["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "bounded_at_snapshot"
        assert evidence["certified_window_candidate"] == {
            "attempted": True,
            "failed": False,
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": False,
            "trigger": None,
            "write_authorized": False,
        }
        json.dumps(evidence, allow_nan=False)


def test_certified_rollout_failure_preserves_bounded_scaling_evidence(monkeypatch):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import _BoundedRolloutDiagnostic
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    scaling = {
        "certificate": "margin_certified",
        "fraction": 0.25,
        "original_reason": "ik_no_convergence",
    }
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        joints = {
            command.target_id: tuple(
                float(value)
                for value in sim.data.qpos[sim._arms[command.target_id].qpos]
            )
            for command in commands
        }
        calls = _patch_state_machine_preparations(
            monkeypatch,
            sim,
            {
                "bounded_at_snapshot": (
                    True,
                    "",
                    joints,
                    {"motion_scaling": scaling},
                ),
                "full_travel_envelope": (True, ""),
            },
        )
        rollout_calls = []

        def failed_rollout(goals):
            rollout_calls.append(goals)
            return _BoundedRolloutDiagnostic(
                False,
                "arrival_rollout",
                "target_speed_lower_bound_exceeds_window",
            )

        monkeypatch.setattr(sim, "_rollout_diagnostic", failed_rollout)
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert batch.write_authorized
        assert calls == ["bounded_at_snapshot", "full_travel_envelope"]
        assert rollout_calls == [joints]
        prediction = batch.evidence["batch_inspection"]
        assert "motion_scaling" not in prediction
        evidence = prediction["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": True,
            "certificate": "margin_certified",
            "fraction": 0.25,
            "original_reason": "ik_no_convergence",
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": True,
            "failed": True,
            "stage": "arrival_rollout",
            "reason": "target_speed_lower_bound_exceeds_window",
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "certified_rollout_failed",
            "write_authorized": True,
        }
        json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize(
    "bounded_reason",
    [
        "batch_geometry_unavailable",
        "certification_snapshot_invalid",
        "distance_query_budget_exhausted",
        "certification_hash_mismatch",
        "custom_inspector_reason",
    ],
)
def test_envelope_independent_bounded_rejection_fails_closed_without_full_retry(
    monkeypatch, bounded_reason
):
    pytest.importorskip("mujoco")
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        calls = _patch_state_machine_preparations(
            monkeypatch,
            sim,
            {
                "bounded_at_snapshot": (False, bounded_reason),
                "full_travel_envelope": (True, ""),
            },
        )
        ctrl = sim.data.ctrl.copy()
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert not batch.write_authorized
        assert batch.reason == bounded_reason
        assert calls == ["bounded_at_snapshot"]
        np.testing.assert_array_equal(sim.data.ctrl, ctrl)
        evidence = batch.evidence["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "bounded_at_snapshot"
        assert evidence["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": False,
            "reason": bounded_reason,
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": False,
            "failed": False,
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": False,
            "trigger": "bounded_preparation_rejected",
            "write_authorized": False,
            "skipped_reason": "non_retriable_rejection",
        }
        json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize(
    "bounded_reason",
    [
        "path_clearance_violation",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
        "tcp_outside_workspace_bounds",
        "ik_no_convergence",
    ],
)
def test_retriable_bounded_rejection_retries_full_envelope_once(
    monkeypatch, bounded_reason
):
    pytest.importorskip("mujoco")
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        calls = _patch_state_machine_preparations(
            monkeypatch,
            sim,
            {
                "bounded_at_snapshot": (False, bounded_reason),
                "full_travel_envelope": (True, ""),
            },
        )
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert batch.write_authorized
        assert calls == ["bounded_at_snapshot", "full_travel_envelope"]
        evidence = batch.evidence["batch_inspection"]["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": False,
            "reason": bounded_reason,
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": False,
            "failed": False,
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "bounded_preparation_rejected",
            "write_authorized": True,
        }
        json.dumps(evidence, allow_nan=False)


def test_mixed_per_arm_proof_integrity_rejection_blocks_full_envelope_retry(
    monkeypatch,
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.batch import rejected_arm_result
    from body_integration_toolkit.backends.sim import mujoco as backend_mujoco
    from body_integration_toolkit.backends.xarm_batch import (
        XArmBatchPreparation,
        gripper_motion_model,
    )
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        calls = []

        def fake_prepare(items, mirror, inspector, safety_config):
            model = gripper_motion_model(safety_config)
            calls.append(model)
            if model == "bounded_at_snapshot":
                arm_reasons = {
                    "left_arm": "certification_hash_mismatch",
                    "right_arm": "batch_rejected_by_other_arm",
                }
                return XArmBatchPreparation(
                    False,
                    "path_clearance_violation",
                    {"implementation": "mixed_per_arm_reason_test"},
                    {},
                    tuple(
                        rejected_arm_result(command, arm_reasons[command.target_id])
                        for command in items
                    ),
                )
            return _state_machine_preparation(sim, tuple(items), (True, ""))

        monkeypatch.setattr(backend_mujoco, "prepare_xarm_batch", fake_prepare)
        ctrl = sim.data.ctrl.copy()
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert not batch.write_authorized
        assert batch.reason == "path_clearance_violation"
        assert calls == ["bounded_at_snapshot"]
        np.testing.assert_array_equal(sim.data.ctrl, ctrl)
        evidence = batch.evidence["bounded_fallback"]
        assert evidence["full_envelope_fallback"] == {
            "attempted": False,
            "trigger": "bounded_preparation_rejected",
            "write_authorized": False,
            "skipped_reason": "non_retriable_rejection",
        }
        json.dumps(evidence, allow_nan=False)


def test_full_envelope_retry_is_not_repeated_when_full_preparation_rejects(
    monkeypatch,
):
    pytest.importorskip("mujoco")
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        calls = _patch_state_machine_preparations(
            monkeypatch,
            sim,
            {
                "bounded_at_snapshot": (False, "path_clearance_violation"),
                "full_travel_envelope": (False, "sweep_uncertainty_unresolved"),
            },
        )
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert not batch.write_authorized
        assert batch.reason == "sweep_uncertainty_unresolved"
        assert calls == ["bounded_at_snapshot", "full_travel_envelope"]
        evidence = batch.evidence["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "bounded_preparation_rejected",
            "write_authorized": False,
            "reason": "sweep_uncertainty_unresolved",
        }
        json.dumps(evidence, allow_nan=False)


def test_entry_gate_failure_selects_full_before_bounded_preparation(monkeypatch):
    pytest.importorskip("mujoco")
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_state_machine_safety(),
    ) as sim:
        commands = _current_tcp_commands(sim, 0.0)
        calls = _patch_state_machine_preparations(
            monkeypatch,
            sim,
            {
                "bounded_at_snapshot": (True, ""),
                "full_travel_envelope": (True, ""),
            },
        )

        batch = sim.send_batch(commands)

        assert batch.write_authorized
        assert calls == ["full_travel_envelope"]
        evidence = batch.evidence["batch_inspection"]["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["bounded_attempt"] == {
            "attempted": False,
            "write_authorized": False,
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "entry_gate",
            "write_authorized": True,
        }
        json.dumps(evidence, allow_nan=False)


def test_bounded_fallback_evidence_explains_entry_gate_branches():
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    full, bounded = "full_travel_envelope", "bounded_at_snapshot"
    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model=bounded,
        settle_time_ns=3_000_000_000,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)

        batch, evidence = _bounded_fallback_evidence_for(sim)
        assert batch.write_authorized
        assert evidence["selected_gripper_motion_model"] == bounded
        assert evidence["hand_motion_hint"] is False
        assert evidence["deferred_hands"] == []
        assert evidence["time_since_last_hand_change_ns"] >= safety.settle_time_ns
        assert evidence["settle_time_ns"] == safety.settle_time_ns
        assert evidence["ncon"] == 0
        assert evidence["finger_speed_gate"]["within_limit"] is True
        assert evidence["finger_speed_gate"]["max_ratio"] <= 1.0
        assert evidence["entry_gate"] == {
            "selected_full_travel_envelope": False,
            "failed_conditions": [],
        }
        assert evidence["schema_version"] == 2
        assert "unscaled_window_candidate" not in evidence
        assert "post_certification_rollout" not in evidence
        assert "bounded_certification_rescue" not in evidence
        assert evidence["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": True,
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": True,
            "failed": False,
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": False,
            "trigger": None,
            "write_authorized": False,
        }
        json.dumps(evidence, allow_nan=False)

        speed_dof = sim._hands["left_arm"].dofs[0]
        sim.data.qvel[speed_dof] = 1.0
        batch, evidence = _bounded_fallback_evidence_for(sim)
        assert batch.write_authorized
        assert evidence["selected_gripper_motion_model"] == full
        assert evidence["entry_gate"]["failed_conditions"] == [
            "finger_speed_within_limit"
        ]
        finger = evidence["finger_speed_gate"]
        assert finger["within_limit"] is False
        assert finger["max_ratio"] > 1.0
        assert finger["measured_at_max_ratio_m_s"] > finger["limit_at_max_ratio_m_s"]
        assert evidence["bounded_attempt"] == {
            "attempted": False,
            "write_authorized": False,
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": False,
            "failed": False,
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "entry_gate",
            "write_authorized": True,
        }
        sim.data.qvel[speed_dof] = 0.0

        batch, evidence = _bounded_fallback_evidence_for(sim, hint=None)
        assert batch.write_authorized
        assert evidence["selected_gripper_motion_model"] == full
        assert evidence["hand_motion_hint"] is None
        assert evidence["entry_gate"]["failed_conditions"] == ["hand_motion_hint_false"]

        command = trigger_input(0.5)
        assert sim.send_hand("right_arm", command).accepted_command == command
        sim.advance(2_998_000_000)
        batch, evidence = _bounded_fallback_evidence_for(sim)
        assert batch.write_authorized
        assert evidence["selected_gripper_motion_model"] == full
        assert evidence["time_since_last_hand_change_ns"] == 2_998_000_000
        assert evidence["entry_gate"]["failed_conditions"] == ["hand_settled"]

        sim.advance(2_000_000)
        sim.data.ncon = 1
        batch, evidence = _bounded_fallback_evidence_for(sim)
        assert batch.write_authorized
        assert evidence["selected_gripper_motion_model"] == full
        assert evidence["ncon"] == 1
        assert evidence["entry_gate"]["failed_conditions"] == ["no_contacts"]


def test_bounded_fallback_evidence_records_deferred_hand_gate():
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        bounded_window_ns=5_000_000_000,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)
        assert _bounded_model_for(sim, offset_m=0.01) == "bounded_at_snapshot"
        response = sim.send_hand("left_arm", trigger_input(0.25))
        assert response.reason == "bounded_arm_command_deferred"

        batch, evidence = _bounded_fallback_evidence_for(sim)

        assert batch.write_authorized
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["deferred_hands"] == ["left_arm"]
        assert evidence["entry_gate"]["failed_conditions"] == ["no_deferred_hands"]
        json.dumps(evidence, allow_nan=False)


def test_close_range_slow_rollout_records_certified_rollout_fallback_evidence():
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        bounded_window_ns=100_000_000,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)
        batch, evidence = _bounded_fallback_evidence_for(sim, offset_m=0.01)

        assert batch.write_authorized
        assert [result.outcome for result in batch.results] == [
            "accepted",
            "accepted",
        ]
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["entry_gate"] == {
            "selected_full_travel_envelope": False,
            "failed_conditions": [],
        }
        assert evidence["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": True,
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": True,
            "failed": True,
            "stage": "arrival_rollout",
            "reason": "no_stable_arrival_within_window",
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "certified_rollout_failed",
            "write_authorized": True,
        }
        json.dumps(evidence, allow_nan=False)


def test_certified_rollout_failure_records_full_fallback_evidence():
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
    )

    class ShiftingInspector:
        def __init__(self):
            self.models = []

        def __call__(self, mirror, targets, safety_config):
            self.models.append(safety_config.gripper_motion_model)
            arms = {}
            for arm_id in targets:
                joints = [
                    float(value) for value in mirror.data.qpos[mirror.arms[arm_id].qpos]
                ]
                joints[0] += 0.5
                arms[arm_id] = {
                    "joint_positions": tuple(joints),
                    "reason": "",
                    "evidence": {"post_certification_shift": True},
                }
            return {
                "status": "clear",
                "reason": "",
                "evidence": {"post_certification_shift": True},
                "arms": arms,
            }

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        bounded_window_ns=100_000_000,
    )
    inspector = ShiftingInspector()
    sim = MujocoBackend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_inspector=inspector,
        batch_safety_config=safety,
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    try:
        sim.advance(65_000_000_000)
        sim.set_batch_hand_motion_hint(False)
        batch = sim.send_batch(_current_tcp_commands(sim, 0.0))

        assert batch.write_authorized
        assert [result.outcome for result in batch.results] == [
            "accepted",
            "accepted",
        ]
        assert inspector.models == ["bounded_at_snapshot", "full_travel_envelope"]
        evidence = batch.evidence["batch_inspection"]["bounded_fallback"]
        assert evidence["selected_gripper_motion_model"] == "full_travel_envelope"
        assert evidence["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": True,
        }
        assert evidence["certified_window_candidate"] == {
            "attempted": True,
            "failed": True,
            "stage": "arrival_rollout",
            "reason": "target_speed_lower_bound_exceeds_window",
        }
        assert evidence["full_envelope_fallback"] == {
            "attempted": True,
            "trigger": "certified_rollout_failed",
            "write_authorized": True,
        }
        json.dumps(evidence, allow_nan=False)
    finally:
        sim.close()


def test_bounded_entry_uses_last_changed_target_and_surface_speed_budget():
    from dataclasses import replace

    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    full, bounded = "full_travel_envelope", "bounded_at_snapshot"
    safety = replace(
        dual_xarm7_safety(), gripper_motion_model=bounded, settle_time_ns=3_000_000_000
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)
        assert sim.send_hand("left_arm", trigger_input(1 - 1e-10)).accepted_command
        sim.advance(2_998_000_000)
        assert _bounded_model_for(sim) == full
        sim.advance(2_000_000)
        assert _bounded_model_for(sim) == bounded
        assert _bounded_model_for(sim, None) == full
        assert _bounded_model_for(sim, True) == full
        command = trigger_input(0.5)
        assert sim.send_hand("right_arm", command).accepted_command == command
        assert _bounded_model_for(sim) == full
        sim.advance(3_000_000_000)
        # Once the transient is both outside the settling gate and inside the
        # validated practical displacement allowance, bounded mode may engage;
        # only the active open/close transient itself remains full-envelope.
        assert _bounded_model_for(sim) == bounded
        sim.advance(45_000_000_000)
        assert sim.send_hand("right_arm", command).accepted_command == command
        assert _bounded_model_for(sim) == bounded
        # The inspector reads live model selection even with finger speeds at rest.
        sim.data.ncon = 1
        assert sim._arm_batch_safety_config(False).gripper_motion_model == full


def test_short_bounded_flight_defers_hand_until_retry_and_long_flight_rejects(
    monkeypatch,
):
    from dataclasses import replace

    from body_integration_toolkit.bodies.hand import trigger_input
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        bounded_window_ns=5_000_000_000,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)
        assert _bounded_model_for(sim, offset_m=0.01) == "bounded_at_snapshot"
        command = trigger_input(0.25)
        hand = sim._hands["left_arm"]
        ctrl = sim.data.ctrl[hand.actuator]
        monkeypatch.setattr(sim, "_bounded_arm_remaining_ns", lambda: None)
        response = sim.send_hand("left_arm", command)
        assert response.reason == "bounded_arm_command_in_flight"
        monkeypatch.undo()
        response = sim.send_hand("left_arm", command)
        assert response.reason == "bounded_arm_command_deferred"
        now = round(sim.data.time * 1e9)
        delay = response.retry_at_physics_ns - now
        assert 0 < delay <= 250_000_000
        assert response.accepted_command is None and response.actuator_values == ()
        assert (
            sim._arm_batch_safety_config(False).gripper_motion_model
            == "full_travel_envelope"
        )
        sim.advance(delay - 2_000_000)
        early = sim.send_hand("left_arm", command)
        assert early.reason == "bounded_arm_command_deferred"
        assert sim.data.ctrl[hand.actuator] == ctrl
        sim.advance(2_000_000)
        applied = sim.send_hand("left_arm", command)
        assert applied.accepted_command == command
        assert sim.data.ctrl[hand.actuator] != ctrl
        assert _bounded_model_for(sim) == "full_travel_envelope"


def test_control_retries_deferred_hand_without_recording_a_write():
    from body_integration_toolkit.bodies.hand import HandSendResult

    class DeferringMock(MockBackend):
        def send_hand(self, target_id, command):
            if target_id == "left_arm" and not getattr(self, "already_deferred", False):
                self.already_deferred = True
                return HandSendResult(
                    None,
                    "opening_fraction",
                    (),
                    "mock",
                    (),
                    "bounded_arm_command_deferred",
                    10_000_000,
                )
            return super().send_hand(target_id, command)

    ex, episode = one_tick_experiment()
    body = DeferringMock(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    trial = ControlEpisode(
        ex, dict(ex.control_parameters), clock_id=ex.session_clock_id, clock_epoch=0
    )
    samples = iter(frames(ex, episode))
    first = next(samples)
    first["samples"]["left_arm"]["A"]["gripper"] = {
        "opening_fraction": 0.5,
        "intent": "close",
    }
    with backend_lifecycle(body) as active:
        active.enable()
        delayed = trial.step(first, active)["hands"]["left_arm"]["command_result"]
        applied = trial.step(next(samples), active)["hands"]["left_arm"][
            "command_result"
        ]
    assert delayed["outcome"] == "deferred" and delayed["sent_time_ns"] is None
    assert delayed["retry_at_physics_ns"] == 10_000_000
    assert applied["outcome"] == "accepted" and tuple(applied["sent_values"]) == (0.5,)


def test_configured_surface_speed_can_tighten_the_per_geom_budget():
    from dataclasses import replace

    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        max_finger_surface_speed_m_s=1e-7,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)
        assert _bounded_model_for(sim) == "bounded_at_snapshot"
        sim.data.qvel[sim._hands["left_arm"].dofs[0]] = 0.0001
        assert _bounded_model_for(sim) == "full_travel_envelope"


def test_slow_sweep_falls_back_despite_small_joint_speed_lower_bound():
    from dataclasses import replace

    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    safety = replace(
        dual_xarm7_safety(),
        gripper_motion_model="bounded_at_snapshot",
        bounded_window_ns=100_000_000,
    )
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), XARM7_ASSETS, batch_safety_config=safety
    ) as sim:
        sim.advance(65_000_000_000)
        assert _bounded_model_for(sim) == "bounded_at_snapshot"
        assert _bounded_model_for(sim, offset_m=0.01) == "full_travel_envelope"
        assert not sim._bounded_arm_writes


def test_scaled_execution_does_not_wind_up_the_integrator_reference():
    """Pushing into the wall must not drift the previous-target reference.

    The controller integrates each new target from the last accepted pose. If
    the echo were the unreachable command rather than the executed scaled pose,
    the reference would wind up deep inside the wall and even full-reverse input
    could not produce motion for many ticks.
    """
    from tests.xarm_fixtures import (
        XARM7_ASSETS,
        XARM7_GRIPPER,
        dual_xarm7_arms,
        dual_xarm7_safety,
        prepared_mujoco_backend,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=dual_xarm7_safety(),
    ) as sim:
        sim.advance(2_000_000_000)
        ref = None
        for _ in range(15):
            if ref is None:
                ref = sim.observe()["left_arm"].pose
            x, y, z = ref.position
            target = Pose((x, y - 0.02, z), ref.quaternion_xyzw)
            batch = sim.send_batch((ArmCommand("left_arm", target, 1),))
            result = batch.results[0]
            sent = result.send_result
            if sent is not None and sent.accepted_target is not None:
                ref = sent.accepted_target
            sim.advance(20_000_000)
        assert ref is not None
        wall_y = sim.observe()["left_arm"].pose.position[1]
        # The reference converges at the wall instead of sinking 30 cm into it.
        assert abs(ref.position[1] - wall_y) < 0.02
        outcomes = []
        positions = []
        for _ in range(5):
            x, y, z = ref.position
            target = Pose((x, y + 0.02, z), ref.quaternion_xyzw)
            batch = sim.send_batch((ArmCommand("left_arm", target, 1),))
            result = batch.results[0]
            outcomes.append(result.outcome)
            sent = result.send_result
            if sent is not None and sent.accepted_target is not None:
                ref = sent.accepted_target
            sim.advance(20_000_000)
            positions.append(sim.observe()["left_arm"].pose.position[1])
        # Reverse input produces immediate reverse motion.
        assert outcomes[0] == "accepted"
        assert positions[-1] - wall_y > 0.01
