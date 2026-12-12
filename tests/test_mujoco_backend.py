import os
from contextlib import nullcontext
from dataclasses import replace
from importlib import import_module
from time import sleep
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.body_safety import (
    RETRIABLE_REJECTION_REASONS,
    AxisAlignedBounds,
)
from body_integration_toolkit.contracts import Arm, ArmCommand, Pose
from tests.xarm_fixtures import (
    XARM7_ASSETS as ASSETS,
)
from tests.xarm_fixtures import (
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
    xarm7_test_safety,
)

mujoco = pytest.importorskip("mujoco")
MujocoBackend = import_module(
    "body_integration_toolkit.backends.sim.mujoco"
).MujocoBackend


ARMS = dual_xarm7_arms()


@pytest.fixture
def backend():
    with prepared_mujoco_backend(
        ARMS, ASSETS, batch_safety_config=dual_xarm7_safety()
    ) as sim:
        yield sim


def test_shoulder_mounts_and_tcp_match_independent_upstream_fk(backend):
    states = backend.observe()
    assert backend.model.njnt == backend.model.nu == 14
    assert set(states) == {"left_arm", "right_arm"}
    assert backend.data.ncon == 0
    np.testing.assert_allclose(backend.model.opt.gravity, (0, 0, -9.81))
    upright = mujoco.MjModel.from_xml_path(str(ASSETS / "xarm7_nohand.xml"))
    reference = mujoco.MjData(upright)
    for arm, side in zip(ARMS, (1, -1), strict=True):
        mount = backend.data.body(f"{arm.id}/link_base")
        for link in ["link_base", *(f"link{i}" for i in range(1, 8))]:
            geom = backend.model.geom(f"{arm.id}/{link}_collision")
            assert geom.bodyid.item() == backend.model.body(f"{arm.id}/{link}").id
            assert geom.contype.item() and geom.conaffinity.item()
        np.testing.assert_allclose(mount.xpos, arm.mount.position, atol=1e-12)
        np.testing.assert_allclose(
            mount.xmat.reshape(3, 3)[:, 2], [0, side, 0], atol=1e-12
        )
        # Remove the upstream standalone scene offset before applying the shoulder transform.
        reference.qpos[:] = arm.initial_joints
        mujoco.mj_forward(upright, reference)
        site = reference.site("attachment_site")
        local = site.xpos - reference.body("link_base").xpos
        rotation = Rotation.from_quat(arm.mount.quaternion_xyzw)
        expected_pos = rotation.apply(local) + arm.mount.position
        expected_rot = rotation.as_matrix() @ site.xmat.reshape(3, 3)
        actual = states[arm.id]
        assert actual.joint_positions == arm.initial_joints
        np.testing.assert_allclose(actual.pose.position, expected_pos, atol=1e-12)
        np.testing.assert_allclose(
            Rotation.from_quat(actual.pose.quaternion_xyzw).as_matrix(),
            expected_rot,
            atol=1e-12,
        )
        assert actual.pose.position[0] > 0.4


@pytest.mark.parametrize("active, stationary", [(0, 1), (1, 0)])
def test_torso_forward_and_rotation_move_only_the_commanded_arm(
    backend, active, stationary
):
    arm, other = ARMS[active].id, ARMS[stationary].id
    before = backend.observe()
    start = before[arm].pose
    turn = Rotation.from_matrix(
        Rotation.from_euler("z", 4, degrees=True).as_matrix()
        @ Rotation.from_quat(start.quaternion_xyzw).as_matrix()
    )
    x, y, z = start.position
    target = Pose((x + 0.025, y, z), tuple(turn.as_quat()))
    idle_ids = [backend.model.actuator(f"{other}/act{i}").id for i in range(1, 8)]
    active_ids = [backend.model.actuator(f"{arm}/act{i}").id for i in range(1, 8)]
    idle_ctrl = backend.data.ctrl[idle_ids].copy()

    result = backend.send(arm, target)
    assert result.accepted_target == target
    assert result.command_space == "joint_position_rad"
    assert len(result.sent_values) == 7
    np.testing.assert_array_equal(result.sent_values, backend.data.ctrl[active_ids])
    np.testing.assert_array_equal(idle_ctrl, backend.data.ctrl[idle_ids])
    assert backend.observe() == before
    backend.advance(60_000_000)
    midway = backend.observe()[arm].pose.position[0]
    assert start.position[0] < midway < target.position[0]
    backend.advance(940_000_000)
    states = backend.observe()
    np.testing.assert_allclose(states[arm].pose.position, target.position, atol=0.002)
    actual = Rotation.from_quat(states[arm].pose.quaternion_xyzw)
    angular_error = Rotation.from_matrix(turn.as_matrix() @ actual.as_matrix().T)
    assert angular_error.magnitude() < 0.01
    assert (
        np.linalg.norm(
            np.subtract(states[arm].joint_positions, before[arm].joint_positions)
        )
        > 0.02
    )
    np.testing.assert_allclose(
        states[other].joint_positions, before[other].joint_positions, atol=1e-10
    )
    assert backend.data.ncon == 0


@pytest.mark.parametrize(
    "target_kind, reason",
    [
        ("outside_tcp_bounds", "tcp_outside_workspace_bounds"),
        ("ik_no_convergence", "ik_no_convergence"),
    ],
)
def test_target_boundary_preserves_marker_and_measured_state(
    backend, target_kind, reason
):
    start = backend.observe()["left_arm"].pose
    x, y, z = start.position
    valid = Pose((x + 0.01, y, z), start.quaternion_xyzw)
    assert backend.send("left_arm", valid).accepted_target == valid
    marker = backend.data.mocap_pos.copy()
    measured = backend.observe()
    if target_kind == "outside_tcp_bounds":
        impossible = Pose((x + 4.0, y, z), start.quaternion_xyzw)
    else:
        impossible = Pose((0.5, 0.0, 0.75), start.quaternion_xyzw)
    result = backend.send("left_arm", impossible)

    # Workspace and fixed-orientation reach limits are operational boundaries:
    # the largest independently certified prefix is executed instead of
    # rejecting the command outright.
    assert result.accepted_target is not None
    assert result.sent_values != ()
    assert result.reason == ""
    scaling = result.evidence["batch_inspection"]["motion_scaling"]
    assert scaling["original_reason"] == reason
    assert 0.0 < scaling["fraction"] < 1.0
    assert scaling["search"] == "bisection_tcp_interpolation"
    expected_position = np.asarray(start.position) + scaling["fraction"] * (
        np.asarray(impossible.position) - np.asarray(start.position)
    )
    np.testing.assert_allclose(
        result.accepted_target.position, expected_position, rtol=0, atol=1e-12
    )
    if target_kind == "outside_tcp_bounds":
        assert scaling["original_evidence"] == {
            "stage": "cheap_tcp_bounds",
            "violating_arms": ["left_arm"],
            "collision_model": "not_evaluated_after_cheap_reject",
        }
    expected_marker = marker.copy()
    expected_marker[0] = result.accepted_target.position
    np.testing.assert_array_equal(backend.data.mocap_pos, expected_marker)
    assert backend.observe() == measured


def test_workspace_boundary_scales_the_synchronized_batch_with_one_fraction(backend):
    before = backend.observe()
    left_start = before["left_arm"].pose
    right_start = before["right_arm"].pose
    left_target = Pose(
        (
            left_start.position[0] + 4.0,
            left_start.position[1],
            left_start.position[2],
        ),
        left_start.quaternion_xyzw,
    )
    right_target = Pose(
        (
            right_start.position[0] + 0.01,
            right_start.position[1],
            right_start.position[2],
        ),
        right_start.quaternion_xyzw,
    )

    batch = backend.send_batch(
        (
            ArmCommand("left_arm", left_target, 1),
            ArmCommand("right_arm", right_target, 2),
        )
    )

    assert batch.write_authorized
    assert batch.reason == ""
    scaling = batch.evidence["batch_inspection"]["motion_scaling"]
    assert scaling["original_reason"] == "tcp_outside_workspace_bounds"
    assert 0.0 < scaling["fraction"] < 1.0
    results = batch.by_target()
    for arm, start, target in (
        ("left_arm", left_start, left_target),
        ("right_arm", right_start, right_target),
    ):
        result = results[arm]
        assert result.outcome == "accepted"
        assert result.reason == ""
        assert result.send_result is not None
        accepted = result.send_result.accepted_target
        assert accepted is not None
        expected = np.asarray(start.position) + scaling["fraction"] * (
            np.asarray(target.position) - np.asarray(start.position)
        )
        np.testing.assert_allclose(accepted.position, expected, rtol=0, atol=1e-12)
    right_accepted = results["right_arm"].send_result.accepted_target
    assert right_accepted is not None
    # One certificate covers the synchronized relative motion. The nonviolating
    # arm therefore uses the same certified fraction instead of receiving an
    # uncertified full-motion exception.
    assert right_accepted != right_target


def test_workspace_boundary_at_bound_has_no_nonzero_certifiable_prefix(backend):
    start = backend.observe()["left_arm"].pose
    boundary_x = start.position[0]
    safety = dual_xarm7_safety()
    bounds = dict(safety.tcp_bounds_m)
    left_bounds = bounds["left_arm"]
    bounds["left_arm"] = AxisAlignedBounds(
        left_bounds.minimum,
        (boundary_x, left_bounds.maximum[1], left_bounds.maximum[2]),
    )
    bounded_safety = replace(safety, tcp_bounds_m=bounds)

    with prepared_mujoco_backend(
        ARMS, ASSETS, batch_safety_config=bounded_safety
    ) as bounded_backend:
        bounded_start = bounded_backend.observe()["left_arm"].pose
        assert bounded_start.position[0] == boundary_x
        ctrl = bounded_backend.data.ctrl.copy()
        marker = bounded_backend.data.mocap_pos.copy()
        target = Pose(
            (boundary_x + 0.01, bounded_start.position[1], bounded_start.position[2]),
            bounded_start.quaternion_xyzw,
        )

        result = bounded_backend.send("left_arm", target)

    assert result.accepted_target is None
    assert result.sent_values == ()
    assert result.reason == "tcp_outside_workspace_bounds"
    assert result.reason in RETRIABLE_REJECTION_REASONS
    prediction = result.evidence["collision_guard"]["prediction"]
    scaling = prediction["motion_scaling"]
    assert scaling["original_reason"] == "tcp_outside_workspace_bounds"
    assert scaling["fraction"] == 0.0
    assert scaling["search"] == "bisection_tcp_interpolation"
    assert scaling["original_evidence"]["stage"] == "cheap_tcp_bounds"
    np.testing.assert_array_equal(bounded_backend.data.ctrl, ctrl)
    np.testing.assert_array_equal(bounded_backend.data.mocap_pos, marker)


def test_substep_remainder_is_carried_between_control_ticks(backend):
    backend.advance(1_100_000)
    assert backend.data.time == 0
    backend.advance(900_000)
    assert backend.data.time == pytest.approx(0.002, abs=1e-12)
    for _ in range(3):
        backend.advance(1_500_000)
    assert backend.data.time == pytest.approx(0.006, abs=1e-12)


def test_initial_joint_range_checked_against_the_robot():
    first = ARMS[0]
    invalid = (*first.initial_joints[:3], -0.2, *first.initial_joints[4:])
    with pytest.raises(ValueError, match="left_arm"):
        MujocoBackend([Arm(first.id, first.mount, invalid)], ASSETS)


def test_reachable_endpoint_below_floor_executes_largest_certifiable_prefix():
    first = ARMS[0]
    low_mount = Pose((0, 0.23, 0.25), first.mount.quaternion_xyzw)
    sim = MujocoBackend(
        [Arm("solo", low_mount, first.initial_joints)],
        ASSETS,
        batch_safety_config=xarm7_test_safety("solo"),
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    start = sim.observe()["solo"].pose
    x, y, z = start.position
    assert sim.data.ncon == 0
    result = sim.send("solo", Pose((x, y, z - 0.12), start.quaternion_xyzw))
    # The full motion hits the floor, but instead of freezing the arm executes
    # the largest certifiable prefix of the commanded motion.
    assert result.accepted_target is not None
    assert result.reason == ""
    prediction = result.evidence["batch_inspection"]
    assert prediction["batch_status"] == "clear"
    scaling = prediction["motion_scaling"]
    assert scaling["original_reason"] == "path_clearance_violation"
    assert 0.0 < scaling["fraction"] < 1.0
    # The accepted echo is the executed scaled pose, not the unreachable
    # command: integrator-style controllers close their reference on it.
    echo = result.accepted_target
    assert echo is not None
    assert abs(echo.position[2] - (z - 0.12 * scaling["fraction"])) < 0.02
    assert echo.position[2] > z - 0.12
    pair = scaling["original_evidence"]["collision_pair"]
    assert pair["kind"] == "arm_environment"
    assert pair["arm1"] == "solo"
    assert pair["geom2"] == "floor"
    assert pair["distance_m"] < 0.0
    sim.advance(4_000_000_000)
    end = sim.observe()["solo"].pose
    # The executed fraction of the 12 cm descent is respected and the arm never
    # reaches the penetrating endpoint.
    descended = z - end.position[2]
    assert 0.0 < descended < 0.12
    assert abs(descended - 0.12 * scaling["fraction"]) < 0.02
    assert sim.data.ncon == 0
    sim.close()


def test_passive_viewer_shows_physics_and_target_without_changing_live_simulation(
    backend, monkeypatch
):
    from mujoco import viewer

    handle = Mock()
    handle.is_running.return_value = True
    handle.lock.return_value = nullcontext()
    handle.cam.lookat = np.zeros(3)

    def launch(model, data, **kwargs):
        handle.m, handle.d = model, data
        handle.user_scn = mujoco.MjvScene(model, maxgeom=32)
        return handle

    monkeypatch.setattr(viewer, "launch_passive", launch)
    assert not backend.sync_viewer()
    assert backend.open_viewer() and backend.viewer_is_open
    labels = handle.user_scn.geoms[: handle.user_scn.ngeom]
    assert [g.label for g in labels] == [a.id for a in ARMS]
    assert handle.m is not backend.model and handle.d is not backend.data
    control = MujocoBackend(ARMS, ASSETS, batch_safety_config=dual_xarm7_safety())
    control.connect()
    control.prepare()
    control.enable()
    start = backend.observe()["right_arm"].pose
    x, y, z = start.position
    target = Pose((x + 0.02, y, z), start.quaternion_xyzw)
    for sim in (backend, control):
        assert sim.send("right_arm", target).accepted_target == target
        sim.advance(20_000_000)
    status = "trial 3, frame 1\nright A=0.25 B=0.75"
    assert backend.sync_viewer(status_text=status)
    handle.set_texts.assert_called_once_with(
        (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, status, "")
    )
    np.testing.assert_allclose(
        handle.d.site("right_arm/target_site").xpos, target.position
    )
    measured = handle.d.site("right_arm/attachment_site").xpos
    np.testing.assert_allclose(measured, backend.observe()["right_arm"].pose.position)
    assert np.linalg.norm(measured - target.position) > 0.01
    # Emulate a GUI perturbation of the display's data and model.
    handle.d.ctrl[:] = 0
    handle.m.opt.gravity[:] = 0
    for sim in (backend, control):
        sim.advance(40_000_000)
    assert control.observe() == backend.observe()
    handle.is_running.return_value = False
    assert not backend.sync_viewer() and not backend.viewer_is_open
    backend.close()
    handle.close.assert_called_once()
    control.close()


@pytest.mark.skipif(
    os.environ.get("XARM7_VIEWER_TEST") != "1", reason="opt-in native viewer"
)
def test_native_viewer(backend):
    assert backend.open_viewer()
    for name in ("left_arm", "right_arm"):
        pose = backend.observe()[name].pose
        x, y, z = pose.position
        target = Pose((x + 0.10, y, z), pose.quaternion_xyzw)
        assert backend.send(name, target).accepted_target == target
        for frame in range(50):
            backend.advance(20_000_000)
            assert backend.sync_viewer(
                status_text=f"{name} +100 mm\nframe {frame + 1}/50"
            )
            sleep(0.02)
        assert backend.observe()[name].pose.position[0] > x + 0.09
