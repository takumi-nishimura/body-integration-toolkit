"""Regression tests for the bounded-certification rollout horizon."""

from __future__ import annotations

import json

import pytest

from body_integration_toolkit.contracts import ArmCommand
from tests.test_xarm_tick7574_regression import (
    _TICK7574_LEFT_ARM_QPOS,
    _TICK7574_LEFT_TARGET,
    _TICK7574_RIGHT_ARM_QPOS,
    _TICK7574_RIGHT_TARGET,
)
from tests.xarm_fixtures import (
    XARM7_ASSETS,
    XARM7_GRIPPER,
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
)

mujoco = pytest.importorskip("mujoco")


def _install_tick7574_state(sim):
    sim.advance(65_000_000_000)
    sim.data.qpos[sim._arms["left_arm"].qpos] = _TICK7574_LEFT_ARM_QPOS
    sim.data.qpos[sim._arms["right_arm"].qpos] = _TICK7574_RIGHT_ARM_QPOS
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    for binding in sim._arms.values():
        ctrl = sim._hold_controls(binding, sim.data)
        assert ctrl is not None
        sim.data.ctrl[binding.actuators] = ctrl
    return (
        ArmCommand("left_arm", _TICK7574_LEFT_TARGET, 1),
        ArmCommand("right_arm", _TICK7574_RIGHT_TARGET, 2),
    )


def _predict_controlled_arrival(sim, goals, horizon_ns: int):
    controls = sim._controls_for_joints(goals)
    assert controls is not None
    mujoco.mj_copyData(sim._ik, sim.model, sim.data)
    for name, ctrl in controls.items():
        sim._ik.ctrl[sim._arms[name].actuators] = ctrl
    return sim._predict_arm_arrival(goals, horizon_ns, check_fingers=True)


def test_tick7574_stays_bounded_within_the_operational_rollout_window(monkeypatch):
    from body_integration_toolkit.backends.sim import mujoco as backend_mujoco

    preparations = []
    original_prepare = backend_mujoco.prepare_xarm_batch

    def preparation_spy(*args):
        preparation = original_prepare(*args)
        preparations.append(preparation)
        return preparation

    monkeypatch.setattr(backend_mujoco, "prepare_xarm_batch", preparation_spy)

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=dual_xarm7_safety(),
    ) as sim:
        window_calls = []
        rollout_calls = []
        control_calls = []
        original_window = sim._window_candidate_diagnostic
        original_rollout = sim._rollout_diagnostic
        original_controls = sim._controls_for_joints

        def window_spy(items):
            window_calls.append(items)
            return original_window(items)

        def rollout_spy(goals):
            rollout_calls.append(goals)
            return original_rollout(goals)

        def controls_spy(goals):
            control_calls.append(goals)
            return original_controls(goals)

        monkeypatch.setattr(sim, "_window_candidate_diagnostic", window_spy)
        monkeypatch.setattr(sim, "_rollout_diagnostic", rollout_spy)
        monkeypatch.setattr(sim, "_controls_for_joints", controls_spy)
        commands = _install_tick7574_state(sim)
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(commands)

        assert [result.outcome for result in batch.results] == [
            "accepted",
            "accepted",
        ]
        prediction = batch.evidence["batch_inspection"]
        collision_model = prediction["batch"]["collision_model"]
        assert collision_model["gripper_motion_model"] == "bounded_at_snapshot"
        assert "motion_scaling" not in prediction
        assert len(preparations) == 1
        preparation = preparations[0]
        assert preparation.write_authorized
        assert window_calls == []
        assert rollout_calls == [preparation.joints]
        assert control_calls
        assert all(call == preparation.joints for call in control_calls)
        fallback = prediction["bounded_fallback"]
        assert fallback["schema_version"] == 2
        assert fallback["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": True,
        }
        assert fallback["certified_window_candidate"] == {
            "attempted": True,
            "failed": False,
        }
        assert fallback["full_envelope_fallback"] == {
            "attempted": False,
            "trigger": None,
            "write_authorized": False,
        }
        json.dumps(fallback, allow_nan=False)


def test_certified_arrival_must_hold_longer_than_the_minimum_stable_suffix():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=dual_xarm7_safety(),
    ) as sim:
        commands = _install_tick7574_state(sim)
        goals, diagnostic = sim._window_candidate_diagnostic(commands)
        assert goals is not None
        assert diagnostic.valid

        short = _predict_controlled_arrival(sim, goals, 120_000_000)
        certified = _predict_controlled_arrival(sim, goals, 130_000_000)
        operational = _predict_controlled_arrival(sim, goals, 250_000_000)

        assert short.arrival_ns is None
        assert short.failure_reason == "insufficient_stable_hold_within_window"
        assert certified.arrival_ns == 108_000_000
        assert operational.arrival_ns == 108_000_000
