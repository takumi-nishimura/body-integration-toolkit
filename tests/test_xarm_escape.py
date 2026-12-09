"""Regression tests for non-worsening escape certification in a trapped dual xArm."""

from __future__ import annotations

import pytest

from dataclasses import replace
from typing import cast

from body_integration_toolkit.backends.xarm_model import (
    XArmMirrorModel,
    inspect_xarm_batch,
)
from body_integration_toolkit.bodies.hand import xarm_ctrl_for_opening
from body_integration_toolkit.contracts import ArmCommand, Pose
from tests.xarm_fixtures import (
    XARM7_ASSETS,
    XARM7_GRIPPER,
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
)

mujoco = pytest.importorskip("mujoco")


def _escape_safety():
    """Use the most conservative gripper envelope for the measured trapped fixture."""
    return replace(dual_xarm7_safety(), gripper_motion_model="full_travel_envelope")


# Measured trapped configuration from the keyboard failure run. The gripper
# values are a mechanically settled four-bar configuration; writing only the
# two driver joints would leave the coupled fingers in an inconsistent pose.
_TRAPPED_LEFT_ARM_QPOS = (
    0.29999974866316736,
    0.6999975792974535,
    3.387903801132411e-09,
    1.2000032035643367,
    5.576122421751242e-07,
    1.199999141212318,
    -7.858711778044593e-12,
)
_TRAPPED_RIGHT_ARM_QPOS = (
    -0.29996505209783536,
    0.9287962386144785,
    1.272233911723259e-05,
    1.2940850297898892,
    1.1605659959058712e-05,
    1.0667282328153649,
    -1.1466541194355105e-05,
)
_TRAPPED_LEFT_GRIPPER_QPOS = (
    0.6342625028114005,
    0.6331185447363458,
    0.6345494646771581,
    0.6343044033656323,
    0.6328352561368862,
    0.6346870045677033,
)
_TRAPPED_RIGHT_GRIPPER_QPOS = (
    0.0022944960933573228,
    0.0021449503939427587,
    0.00241522836730666,
    0.002263615679316737,
    0.0022755034820208376,
    0.002369510672177816,
)


def _gripper_qpos_indices(sim, arm_id: str) -> list[int]:
    indices = []
    for joint in range(sim.model.njnt):
        name = sim.model.joint(joint).name
        if name.startswith(f"{arm_id}/gripper/") and name.endswith("joint"):
            indices.append(int(sim.model.jnt_qposadr[joint]))
    assert len(indices) == 6
    return indices


def _install_trapped_gripper_geometry(sim) -> None:
    for arm_id, values in (
        ("left_arm", _TRAPPED_LEFT_GRIPPER_QPOS),
        ("right_arm", _TRAPPED_RIGHT_GRIPPER_QPOS),
    ):
        sim.data.qpos[_gripper_qpos_indices(sim, arm_id)] = values


def _hold_current_state(sim) -> None:
    """Hold the fault-injected state instead of pulling it back to the initial pose."""
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    for arm_id, binding in sim._arms.items():
        ctrl = sim._hold_controls(binding, sim.data)
        assert ctrl is not None
        sim.data.ctrl[binding.actuators] = ctrl
    hand_states = sim.observe_hands()
    for arm_id, hand in sim._hands.items():
        opening = hand_states[arm_id].opening_fraction
        sim.data.ctrl[hand.actuator] = xarm_ctrl_for_opening(opening)
        sim._hand_targets[arm_id] = tuple(
            float(value) for value in sim.data.qpos[hand.qpos]
        )
        sim._hand_stationary_samples[arm_id] = 3


def _install_trapped_arm_geometry(sim) -> None:
    sim.data.qpos[sim._arms["left_arm"].qpos] = _TRAPPED_LEFT_ARM_QPOS
    sim.data.qpos[sim._arms["right_arm"].qpos] = _TRAPPED_RIGHT_ARM_QPOS
    _hold_current_state(sim)


def _tcp_target(pose: Pose, dy: float) -> Pose:
    x, y, z = pose.position
    return Pose((x, y + dy, z), pose.quaternion_xyzw)


def _send_tcp(sim, arm_id: str, dy: float):
    pose = sim.observe()[arm_id].pose
    batch = sim.send_batch((ArmCommand(arm_id, _tcp_target(pose, dy), 1),))
    assert len(batch.results) == 1
    return batch.results[0]


def _prediction(result) -> dict:
    assert result.send_result is not None
    evidence = result.send_result.evidence
    return evidence.get("batch_inspection") or evidence.get("collision_guard", {}).get(
        "prediction", {}
    )


@pytest.fixture
def trapped_sim():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_escape_safety(),
    ) as sim:
        _install_trapped_gripper_geometry(sim)
        _install_trapped_arm_geometry(sim)
        yield sim


def test_zero_motion_in_violation_is_accepted_as_non_worsening(trapped_sim):
    result = _send_tcp(trapped_sim, "left_arm", 0.0)

    assert result.outcome == "accepted"
    prediction = _prediction(result)
    escape = prediction["escape_acceptance"]
    safety = _escape_safety()
    assert escape["comparison"] == "aggregate_minimum"
    assert escape["static_certified_clearance_m"] < safety.collision_margin_m
    assert (
        escape["path_certified_clearance_m"]
        >= escape["static_certified_clearance_m"] - escape["tolerance_m"] - 1e-12
    )


def test_trapped_retreat_is_escape_accepted_and_executes(trapped_sim):
    before = trapped_sim.observe()["left_arm"].pose.position[1]

    result = _send_tcp(trapped_sim, "left_arm", 0.02)

    assert result.outcome == "accepted"
    assert result.send_result is not None
    assert result.send_result.accepted_target is not None
    escape = _prediction(result)["escape_acceptance"]
    assert escape["kind"] == "non_worsening"
    trapped_sim.advance(2_000_000_000)
    after = trapped_sim.observe()["left_arm"].pose.position[1]
    assert after > before + 0.005


def test_trapped_deeper_motion_remains_rejected(trapped_sim):
    result = _send_tcp(trapped_sim, "left_arm", -0.004)

    assert result.outcome == "rejected"
    assert result.reason == "path_clearance_violation"
    assert result.send_result is not None
    assert result.send_result.accepted_target is None


def test_margin_certified_motion_is_not_marked_as_escape():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_escape_safety(),
    ) as sim:
        pose = sim.observe()["left_arm"].pose
        x, y, z = pose.position
        target = Pose((x + 0.01, y, z), pose.quaternion_xyzw)
        batch = sim.send_batch((ArmCommand("left_arm", target, 1),))

    result = batch.results[0]
    assert result.outcome == "accepted"
    prediction = _prediction(result)
    assert prediction["acceptance"]["kind"] == "margin_certified"
    assert "escape_acceptance" not in prediction


def test_scripted_wall_entry_then_escape_retreat_recovers_without_rearm():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_escape_safety(),
    ) as sim:
        _install_trapped_gripper_geometry(sim)
        _hold_current_state(sim)

        # Drive inward through the public guarded batch interface until the
        # certifier converges at the gripper wall. This is the reachable part of
        # the failure entry; the final millimetre is injected below because the
        # incident was caused by servo settling outside the kinematic certificate.
        reference = sim.observe()["right_arm"].pose
        for command_id in range(1, 36):
            target = _tcp_target(reference, 0.004)
            batch = sim.send_batch((ArmCommand("right_arm", target, command_id),))
            result = batch.results[0]
            if result.send_result is not None and result.send_result.accepted_target:
                reference = result.send_result.accepted_target
            sim.advance(20_000_000)
        assert reference.position[1] > -0.14

        _install_trapped_arm_geometry(sim)
        currents = {
            arm_id: sim.observe()[arm_id].pose for arm_id in ("left_arm", "right_arm")
        }
        static = inspect_xarm_batch(
            cast(XArmMirrorModel, sim._safety_mirror), currents, _escape_safety()
        )
        assert static.reason == "path_clearance_violation"

        before = sim.observe()["left_arm"].pose.position[1]
        retreat = _send_tcp(sim, "left_arm", 0.02)
        assert retreat.outcome == "accepted"
        assert _prediction(retreat)["escape_acceptance"]["kind"] == "non_worsening"
        sim.advance(2_000_000_000)
        after = sim.observe()["left_arm"].pose.position[1]
        assert after > before + 0.005
