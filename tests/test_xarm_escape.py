"""Regression tests for non-worsening escape certification in a trapped dual xArm."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.backends.xarm_certification import inspect_xarm_batch
from body_integration_toolkit.backends.xarm_ik import solve_xarm_tcp_ik
from body_integration_toolkit.backends.xarm_model import XArmMirrorModel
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


def _joint_path_endpoints(mirror: XArmMirrorModel, targets: dict[str, Pose]):
    initial = {}
    final = {}
    for arm_id, target in targets.items():
        binding = mirror.arms[arm_id]
        initial[arm_id] = mirror.data.qpos[binding.qpos].astype(float).copy()
        assert solve_xarm_tcp_ik(mirror.model, mirror.data, mirror._ik, binding, target)
        final[arm_id] = mirror._ik.qpos[binding.qpos].astype(float).copy()
    return initial, final


def _pose_for_joint_positions(
    mirror: XArmMirrorModel, joint_positions: dict[str, np.ndarray]
) -> dict[str, Pose]:
    data = mujoco.MjData(mirror.model)
    data.qpos[:] = mirror.data.qpos
    for arm_id, values in joint_positions.items():
        data.qpos[mirror.arms[arm_id].qpos] = values
    mujoco.mj_forward(mirror.model, data)
    poses = {}
    for arm_id in joint_positions:
        binding = mirror.arms[arm_id]
        rotation = Rotation.from_matrix(data.site_xmat[binding.tcp].reshape(3, 3))
        px, py, pz = (float(v) for v in data.site_xpos[binding.tcp])
        qx, qy, qz, qw = (float(v) for v in rotation.as_quat())
        poses[arm_id] = Pose((px, py, pz), (qx, qy, qz, qw))
    return poses


def _dual_retreat_setup(sim):
    observed = sim.observe()
    targets = {
        "left_arm": _tcp_target(observed["left_arm"].pose, 0.004),
        "right_arm": _tcp_target(observed["right_arm"].pose, -0.004),
    }
    commands = (
        ArmCommand("left_arm", targets["left_arm"], 1),
        ArmCommand("right_arm", targets["right_arm"], 2),
    )
    return targets, commands


def _accepted_dual_scaling(sim):
    targets, commands = _dual_retreat_setup(sim)
    batch = sim.send_batch(commands)
    assert len(batch.results) == 2
    assert all(result.outcome == "accepted" for result in batch.results)
    scaling = _prediction(batch.results[0])["motion_scaling"]
    return targets, batch, scaling


def _assert_same_pose(actual: Pose, expected: Pose) -> None:
    np.testing.assert_allclose(actual.position, expected.position, rtol=0.0, atol=2e-9)
    alignment = abs(float(np.dot(actual.quaternion_xyzw, expected.quaternion_xyzw)))
    assert alignment == pytest.approx(1.0, abs=1e-9)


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


def test_joint_space_prefix_accepted_target_matches_forward_kinematics(trapped_sim):
    mirror = cast(XArmMirrorModel, trapped_sim._safety_mirror)
    targets, _ = _dual_retreat_setup(trapped_sim)
    initial, final = _joint_path_endpoints(mirror, targets)

    _, batch, scaling = _accepted_dual_scaling(trapped_sim)

    assert scaling["original_reason"] == "path_clearance_violation"
    assert scaling["fraction_space"] == "joint_linear"
    assert scaling["search"] == "bisection_joint_interpolation"
    fraction = float(scaling["fraction"])
    scaled_joints = {
        arm_id: initial[arm_id] + fraction * (final[arm_id] - initial[arm_id])
        for arm_id in targets
    }
    expected = _pose_for_joint_positions(mirror, scaled_joints)
    for result in batch.results:
        assert result.send_result is not None
        assert result.send_result.accepted_target is not None
        _assert_same_pose(
            result.send_result.accepted_target, expected[result.target_id]
        )
        bounds = _escape_safety().tcp_bounds_m[result.target_id]
        assert not bounds.violations(result.send_result.accepted_target.position)


def test_joint_space_prefix_is_clear_in_cold_independent_certifier(trapped_sim):
    from body_integration_toolkit.backends.xarm_certification import (
        XArmBatchCertificationSession,
    )

    mirror = cast(XArmMirrorModel, trapped_sim._safety_mirror)
    targets, _, scaling = _accepted_dual_scaling(trapped_sim)

    session = XArmBatchCertificationSession(mirror, targets, _escape_safety())
    verification = session.inspect_prefix(
        float(scaling["fraction"]),
        clearance_margin_override_m=float(scaling["escape_margin_m"]),
    )

    assert verification.status == "clear"
    assert verification.reason == ""


def test_zero_motion_last_ulp_uncertainty_is_fail_closed(trapped_sim, monkeypatch):
    from body_integration_toolkit.backends import xarm_model
    from body_integration_toolkit.backends.xarm_certification import (
        XArmBatchCertificationSession,
    )
    from body_integration_toolkit.backends.xarm_geometry import prepare_safety_geometry

    mirror = cast(XArmMirrorModel, trapped_sim._safety_mirror)
    targets = {
        arm_id: trapped_sim.observe()[arm_id].pose
        for arm_id in ("left_arm", "right_arm")
    }
    margin = 0.026992487989397733
    envelope = 0.003344831886961429
    distance = 0.030337319876359164
    assert distance > margin + envelope
    assert distance - envelope == margin

    geometry = prepare_safety_geometry(mirror)
    pair_index = next(
        index
        for index, pair in enumerate(geometry.pairs)
        if mirror.model.geom(pair.geom1).name == "left_arm/gripper/left_finger_pad_2"
        and mirror.model.geom(pair.geom2).name == "right_arm/gripper/left_finger_pad_2"
    )
    safety = replace(_escape_safety(), collision_margin_m=margin)
    session = XArmBatchCertificationSession(mirror, targets, safety)
    session._exact_pair_cache[(pair_index, 0.0, 0.0)] = (distance, envelope)

    def far_distance(model, data, geom1, geom2, distmax, fromto):
        fromto[:] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        return 1.0

    monkeypatch.setattr(xarm_model.mj, "mj_geomDistance", far_distance)
    inspection = session.inspect_zero_motion()

    assert inspection.status == "reject"
    assert inspection.reason == "path_clearance_violation"
    collision = cast(dict[str, object], inspection.evidence["collision_pair"])
    assert collision["certified_clearance_m"] == pytest.approx(margin)


def test_joint_prefix_endpoint_workspace_bounds_are_fail_closed(monkeypatch):
    from body_integration_toolkit.backends.xarm_certification import (
        XArmBatchCertificationSession,
    )

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_escape_safety(),
    ) as sim:
        targets = {
            arm_id: sim.observe()[arm_id].pose for arm_id in ("left_arm", "right_arm")
        }
        session = XArmBatchCertificationSession(
            cast(XArmMirrorModel, sim._safety_mirror), targets, _escape_safety()
        )
        outside_poses = dict(targets)
        outside_poses["left_arm"] = Pose(
            (10.0, 0.0, 0.0), targets["left_arm"].quaternion_xyzw
        )
        monkeypatch.setattr(
            session, "tcp_poses_at_fraction", lambda fraction: outside_poses
        )

        inspection = session.inspect_prefix(0.5)

    assert inspection.status == "reject"
    assert inspection.reason == "tcp_outside_workspace_bounds"
    assert inspection.arms["left_arm"].reason == "tcp_outside_workspace_bounds"
    assert inspection.arms["right_arm"].reason == "batch_rejected_by_other_arm"


def test_nested_certification_cache_is_scoped_to_target_and_snapshot(trapped_sim):
    from body_integration_toolkit.backends.xarm_certification import (
        XArmBatchCertificationSession,
    )

    mirror = cast(XArmMirrorModel, trapped_sim._safety_mirror)
    targets, _ = _dual_retreat_setup(trapped_sim)
    first = XArmBatchCertificationSession(mirror, targets, _escape_safety())
    first.inspect_prefix(0.5)
    assert first._exact_pair_cache
    assert first._geom_aabb_cache

    changed_target = dict(targets)
    changed_target["left_arm"] = _tcp_target(targets["left_arm"], 0.001)
    second = XArmBatchCertificationSession(mirror, changed_target, _escape_safety())
    assert second._exact_pair_cache == {}
    assert second._geom_aabb_cache == {}

    binding = mirror.arms["right_arm"]
    changed_qpos = mirror.data.qpos.copy()
    changed_qpos[int(binding.qpos[0])] += 0.001
    original_qpos = mirror.data.qpos.copy()
    try:
        mirror.data.qpos[:] = changed_qpos
        mujoco.mj_forward(mirror.model, mirror.data)
        stale = first.inspect_prefix(0.5)
    finally:
        mirror.data.qpos[:] = original_qpos
        mujoco.mj_forward(mirror.model, mirror.data)

    assert stale.status == "reject"
    assert stale.reason == "certification_snapshot_invalid"


def test_dual_arm_joint_prefix_retreat_fraction_and_workload_improve(trapped_sim):
    _, _, scaling = _accepted_dual_scaling(trapped_sim)

    assert scaling["fraction_space"] == "joint_linear"
    assert float(scaling["fraction"]) >= 0.125
    workload = scaling["certification_workload"]
    assert workload["configuration_checks"] < 418
    assert workload["distance_queries"] < 1740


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


def _single_arm_workspace_safety(maximum_x: float):
    safety = _escape_safety()
    bounds = dict(safety.tcp_bounds_m)
    left = bounds["left_arm"]
    bounds["left_arm"] = replace(
        left, maximum=(maximum_x, left.maximum[1], left.maximum[2])
    )
    return replace(safety, tcp_bounds_m=bounds)


def _install_left_tcp_x(sim, x: float) -> None:
    pose = sim.observe()["left_arm"].pose
    target = Pose((x, pose.position[1], pose.position[2]), pose.quaternion_xyzw)
    binding = sim._arms["left_arm"]
    assert solve_xarm_tcp_ik(sim.model, sim.data, sim._ik, binding, target)
    sim.data.qpos[binding.qpos] = sim._ik.qpos[binding.qpos]
    _hold_current_state(sim)


def test_fault_injected_workspace_penetration_allows_non_worsening_retreat():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_single_arm_workspace_safety(0.60),
    ) as sim:
        _install_left_tcp_x(sim, 0.615)
        start = sim.observe()["left_arm"].pose
        assert start.position[0] > 0.60
        target = Pose(
            (start.position[0] - 0.0005, start.position[1], start.position[2]),
            start.quaternion_xyzw,
        )
        assert target.position[0] > 0.60

        batch = sim.send_batch((ArmCommand("left_arm", target, 1),))

        result = batch.results[0]
        assert result.outcome == "accepted"
        assert result.send_result is not None
        assert result.send_result.accepted_target is not None
        escape = _prediction(result)["arms"]["left_arm"]["tcp_bounds"][
            "workspace_escape"
        ]
        assert escape["kind"] == "non_worsening"
        assert escape["allowed"]
        assert escape["reduction_m"] > 0.0
        sim.advance(250_000_000)
        assert sim.observe()["left_arm"].pose.position[0] < start.position[0]


def test_fault_injected_workspace_penetration_still_rejects_deeper_motion():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_single_arm_workspace_safety(0.60),
    ) as sim:
        _install_left_tcp_x(sim, 0.615)
        start = sim.observe()["left_arm"].pose
        deeper = Pose(
            (start.position[0] + 0.0005, start.position[1], start.position[2]),
            start.quaternion_xyzw,
        )

        batch = sim.send_batch((ArmCommand("left_arm", deeper, 1),))

        result = batch.results[0]
        assert result.outcome == "rejected"
        assert result.reason == "tcp_outside_workspace_bounds"
        assert result.send_result is not None
        assert result.send_result.accepted_target is None
        escape = _prediction(result)["arms"]["left_arm"]["tcp_bounds"][
            "workspace_escape"
        ]
        assert not escape["allowed"]


def test_workspace_escape_rejects_transiently_worsening_joint_path():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_single_arm_workspace_safety(0.60),
    ) as sim:
        _install_left_tcp_x(sim, 0.615)
        start = sim.observe()["left_arm"].pose
        target = Pose(
            (
                start.position[0] - 0.0002,
                start.position[1] + 0.08000000002231167,
                start.position[2] + 0.07999999998643625,
            ),
            start.quaternion_xyzw,
        )

        batch = sim.send_batch((ArmCommand("left_arm", target, 1),))

        result = batch.results[0]
        assert result.outcome == "rejected"
        assert result.reason == "tcp_outside_workspace_bounds"
        escape = _prediction(result)["arms"]["left_arm"]["tcp_bounds"][
            "workspace_escape"
        ]
        assert not escape["allowed"]
        assert escape["path"]["status"] == "violation"
        assert escape["path"]["configuration_checks"] == 3
        assert escape["path"]["interval_evaluations"] == 2


def test_workspace_escape_to_inside_target_is_truncated_before_transient_worsening():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_single_arm_workspace_safety(0.60),
    ) as sim:
        _install_left_tcp_x(sim, 0.615)
        start = sim.observe()["left_arm"].pose
        target = Pose(
            (0.599, start.position[1] + 0.08, start.position[2] + 0.08),
            start.quaternion_xyzw,
        )
        assert target.position[0] < 0.60

        batch = sim.send_batch((ArmCommand("left_arm", target, 1),))

        result = batch.results[0]
        assert result.outcome == "accepted"
        prediction = _prediction(result)
        scaling = prediction["motion_scaling"]
        assert scaling["original_reason"] == "tcp_outside_workspace_bounds"
        assert 0.0 < float(scaling["fraction"]) < 1.0
        assert result.send_result is not None
        assert result.send_result.accepted_target is not None
        assert result.send_result.accepted_target.position != target.position
        escape = prediction["arms"]["left_arm"]["tcp_bounds"]["workspace_escape"]
        assert escape["allowed"]
        assert escape["path"]["status"] == "clear"


def test_non_worsening_lateral_workspace_escape_remains_accepted():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_single_arm_workspace_safety(0.60),
    ) as sim:
        _install_left_tcp_x(sim, 0.615)
        start = sim.observe()["left_arm"].pose
        target = Pose(
            (0.595, start.position[1] + 0.04, start.position[2] + 0.04),
            start.quaternion_xyzw,
        )

        batch = sim.send_batch((ArmCommand("left_arm", target, 1),))

        result = batch.results[0]
        assert result.outcome == "accepted"
        escape = _prediction(result)["arms"]["left_arm"]["tcp_bounds"][
            "workspace_escape"
        ]
        assert escape["allowed"]
        assert escape["path"]["status"] == "clear"
        assert escape["path"]["configuration_checks"] == 13
        assert escape["path"]["interval_evaluations"] == 23
        batch_evidence = _prediction(result)["batch"]
        assert batch_evidence["session_workspace_path_endpoint_fk_evaluations"] == 13
        assert batch_evidence["session_workspace_path_interval_evaluations"] == 23


def test_workspace_path_uncertainty_is_fail_closed(monkeypatch):
    from body_integration_toolkit.backends import xarm_workspace
    from body_integration_toolkit.backends.xarm_certification import (
        XArmBatchCertificationSession,
    )

    monkeypatch.setattr(xarm_workspace, "_WORKSPACE_PATH_ACCELERATION_MARGIN", 1e12)
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_single_arm_workspace_safety(0.60),
    ) as sim:
        _install_left_tcp_x(sim, 0.615)
        start = sim.observe()["left_arm"].pose
        target = Pose(
            (start.position[0] - 0.0005, start.position[1], start.position[2]),
            start.quaternion_xyzw,
        )
        session = XArmBatchCertificationSession(
            cast(XArmMirrorModel, sim._safety_mirror),
            {"left_arm": target},
            _single_arm_workspace_safety(0.60),
        )

        inspection = session.inspect_prefix(1.0)

    assert inspection.status == "reject"
    assert inspection.reason == "tcp_outside_workspace_bounds"
    tcp_evidence = cast(dict, inspection.arms["left_arm"].evidence["tcp_bounds"])
    escape = cast(dict, tcp_evidence["workspace_escape"])
    assert not escape["allowed"]
    assert escape["path"]["status"] == "uncertain"
    assert escape["path"]["max_depth_reached"] == 8
