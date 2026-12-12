"""Batch safety geometry tests for the shared xArm MuJoCo mirror."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.body_safety import AxisAlignedBounds, XArmSafetyConfig
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.geometry import multiply
from body_integration_toolkit.scenario import Experiment

mujoco = pytest.importorskip("mujoco")
xarm_certification = import_module(
    "body_integration_toolkit.backends.xarm_certification"
)
xarm_geometry = import_module("body_integration_toolkit.backends.xarm_geometry")
xarm_ik = import_module("body_integration_toolkit.backends.xarm_ik")
xarm_model = import_module("body_integration_toolkit.backends.xarm_model")
xarm_workspace = import_module("body_integration_toolkit.backends.xarm_workspace")
XArmMirrorModel = xarm_model.XArmMirrorModel
inspect_xarm_batch = xarm_certification.inspect_xarm_batch

ROOT = Path(__file__).resolve().parents[1]


def _dual_body():
    return load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")


@pytest.fixture(scope="module")
def dual_mirror():
    body = _dual_body()
    return XArmMirrorModel(
        body.arms,
        ROOT / "models",
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
    )


def _shifted(pose: Pose, dy: float) -> Pose:
    x, y, z = pose.position
    return Pose((x, y + dy, z), pose.quaternion_xyzw)


def _fixed_snapshot_config(body):
    return replace(
        body.safety,
        gripper_motion_model="fixed_at_snapshot",
        max_configuration_checks=1024,
    )


def _wide_config(*, margin: float) -> XArmSafetyConfig:
    bounds = {
        arm: AxisAlignedBounds((-0.2, -0.6, 0.5), (0.8, 0.6, 1.5))
        for arm in ("left_arm", "right_arm")
    }
    return XArmSafetyConfig(
        bounds,
        collision_margin_m=margin,
        max_configuration_checks=1024,
        gripper_motion_model="fixed_at_snapshot",
    )


def test_shipped_dual_body_has_complete_bounded_safety_defaults():
    body = _dual_body()

    assert body.safety is not None
    assert set(body.safety.tcp_bounds_m) == {"left_arm", "right_arm"}
    assert body.safety.gripper_motion_model == "bounded_at_snapshot"
    assert body.safety.collision_margin_m > 0.0
    assert body.safety.max_sweep_substeps >= body.safety.initial_sweep_substeps


def test_nominal_dual_demo_motion_is_clear_with_shipped_gripper_model(dual_mirror):
    body = _dual_body()
    current = dual_mirror.tcp_pose("left_arm")
    target = Pose(
        (
            current.position[0] + 0.01,
            current.position[1],
            current.position[2] + 0.01,
        ),
        current.quaternion_xyzw,
    )

    result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, body.safety)

    assert result.status == "clear"
    assert result.reason == ""
    assert list(result.arms) == ["left_arm"]
    assert len(result.arms["left_arm"].joint_positions) == 7
    assert result.arms["left_arm"].reason == ""
    json.dumps(result.evidence, allow_nan=False)
    json.dumps(result.arms["left_arm"].evidence, allow_nan=False)


def test_cheap_tcp_bounds_reject_happens_before_geometry(dual_mirror):
    body = _dual_body()
    current = dual_mirror.tcp_pose("left_arm")
    target = Pose(
        (2.0, current.position[1], current.position[2]), current.quaternion_xyzw
    )

    result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, body.safety)

    assert result.status == "reject"
    assert result.reason == "tcp_outside_workspace_bounds"
    assert result.evidence["stage"] == "cheap_tcp_bounds"
    assert result.arms["left_arm"].reason == "tcp_outside_workspace_bounds"
    assert result.arms["left_arm"].joint_positions == ()


def test_simultaneous_arm_motion_collision_rejects_both_candidates(dual_mirror):
    body = _dual_body()
    safety = _fixed_snapshot_config(body)
    left = dual_mirror.tcp_pose("left_arm")
    right = dual_mirror.tcp_pose("right_arm")
    targets = {
        "left_arm": _shifted(left, -0.10),
        "right_arm": _shifted(right, 0.10),
    }

    result = inspect_xarm_batch(dual_mirror, targets, safety)

    assert result.status == "reject"
    assert result.reason == "path_clearance_violation"
    pair = cast(dict[str, Any], result.evidence["collision_pair"])
    assert pair["kind"] == "arm_arm"
    assert pair["distance_m"] < 0.0
    assert result.arms["left_arm"].reason == "path_clearance_violation"
    assert result.arms["right_arm"].reason == "path_clearance_violation"
    assert len(result.arms["left_arm"].joint_positions) == 7
    assert len(result.arms["right_arm"].joint_positions) == 7


def test_single_moving_arm_is_checked_against_stationary_arm(dual_mirror):
    body = _dual_body()
    safety = _fixed_snapshot_config(body)
    left = dual_mirror.tcp_pose("left_arm")

    result = inspect_xarm_batch(
        dual_mirror, {"left_arm": _shifted(left, -0.16)}, safety
    )

    assert result.status == "reject"
    assert result.reason == "path_clearance_violation"
    pair = cast(dict[str, Any], result.evidence["collision_pair"])
    assert pair["kind"] == "arm_arm"


def test_intermediate_link_frame_collision_participates(dual_mirror):
    safety = _wide_config(margin=0.02)
    current = dual_mirror.tcp_pose("left_arm")
    target = Pose((0.0, 0.05, 1.1), current.quaternion_xyzw)

    result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, safety)

    assert result.status == "reject"
    assert result.reason == "path_clearance_violation"
    pair = cast(dict[str, Any], result.evidence["collision_pair"])
    assert pair["kind"] == "arm_environment"
    assert "link5_collision" in pair["geom1"] or "link6_collision" in pair["geom1"]
    assert pair["geom2"].startswith("frame/")


def test_frame_collision_between_clear_endpoints_is_not_approved(dual_mirror):
    # With a 5 mm test margin both endpoints are positive, while the midpoint of
    # the linear joint interpolation penetrates the upper frame corner.
    safety = _wide_config(margin=0.005)
    target = Pose(
        (0.0857, 0.2, 1.2),
        (0.716, -0.417, -0.494, 0.264),
    )

    result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, safety)

    assert result.status == "reject"
    assert result.reason == "path_clearance_violation"
    pair = cast(dict[str, Any], result.evidence["collision_pair"])
    assert pair["kind"] == "arm_environment"
    assert pair["geom2"].startswith("frame/")
    assert pair["distance_m"] < 0.0
    assert 0.0 < pair["cell_center_parameters"]["left_arm"] < 1.0


def test_shipped_dual_demo_peak_targets_remain_clear_with_shipped_gripper_model(
    dual_mirror,
):
    body = _dual_body()
    experiment = Experiment.load(
        ROOT / "configs" / "experiments" / "dual_xarm7_demo.yaml"
    )

    for episode in experiment.episodes:
        targets = {}
        for arm in experiment.arm_ids:
            if arm not in episode.get("active_targets", experiment.arm_ids):
                continue
            weights = episode.get("target_weights", {}).get(arm, episode["weights"])
            movement = sum(
                weight * np.asarray(experiment.input_profiles[who]["translation_m"])
                for who, weight in weights.items()
            )
            rotvec = sum(
                weight
                * np.asarray(experiment.input_profiles[who]["rotation_vector_rad"])
                for who, weight in weights.items()
            )
            current = dual_mirror.tcp_pose(arm)
            rotation = multiply(
                Rotation.from_rotvec(rotvec),
                Rotation.from_quat(current.quaternion_xyzw),
            )
            targets[arm] = Pose(
                tuple(np.asarray(current.position) + movement),
                tuple(rotation.as_quat()),
            )

        result = inspect_xarm_batch(dual_mirror, targets, body.safety)

        assert result.status == "clear", episode["id"]
        assert (
            result.evidence["minimum_certified_clearance_m"]
            > body.safety.collision_margin_m
        )


def test_full_travel_envelope_is_more_conservative_than_bounded_and_fixed_snapshot(
    dual_mirror,
):
    body = _dual_body()
    left = dual_mirror.tcp_pose("left_arm")
    target = _shifted(left, -0.12)
    fixed = _fixed_snapshot_config(body)

    fixed_result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, fixed)
    full = replace(fixed, gripper_motion_model="full_travel_envelope")
    envelope_result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, full)

    assert fixed_result.status == "clear"
    bounded = replace(fixed, gripper_motion_model="bounded_at_snapshot")
    bounded_result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, bounded)
    assert bounded_result.status == "clear"
    geometry = dual_mirror._safety_geometry
    pad2 = dual_mirror.model.geom("left_arm/gripper/left_finger_pad_2").id
    pad1 = dual_mirror.model.geom("right_arm/gripper/right_finger_pad_1").id
    pair_index = next(
        i
        for i, pair in enumerate(geometry.pairs)
        if {pair.geom1, pair.geom2} == {pad1, pad2}
    )
    # Two interacting moving gripper geoms each carry the validated 0.75 mm
    # operational allowance, so their pair budget is 1.5 mm.
    assert geometry.pair_settled_bounds[pair_index] == pytest.approx(2 * 7.5e-4)
    assert envelope_result.status == "reject"
    pair = cast(dict[str, Any], envelope_result.evidence["collision_pair"])
    assert pair["kind"] == "arm_arm"
    assert pair["gripper_envelope_m"] > 0.0


def test_unmodeled_gripper_motion_fails_closed(dual_mirror):
    body = _dual_body()
    safety = replace(body.safety, gripper_motion_model="unmodeled")
    current = dual_mirror.tcp_pose("left_arm")

    result = inspect_xarm_batch(dual_mirror, {"left_arm": current}, safety)

    assert result.status == "reject"
    assert result.reason == "unmodeled_gripper_motion"
    assert result.evidence["fail_closed"] is True


def test_nominal_motion_remains_clear_across_stock_gripper_openings(dual_mirror):
    body = _dual_body()
    current = dual_mirror.tcp_pose("left_arm")
    target = Pose(
        (
            current.position[0] + 0.01,
            current.position[1],
            current.position[2] + 0.01,
        ),
        current.quaternion_xyzw,
    )
    joint_names = [
        f"{arm}/gripper/{side}_{kind}"
        for arm in ("left_arm", "right_arm")
        for side in ("left", "right")
        for kind in ("driver_joint", "finger_joint", "inner_knuckle_joint")
    ]
    qpos = dual_mirror.model.jnt_qposadr[
        [dual_mirror.model.joint(name).id for name in joint_names]
    ]
    original = dual_mirror.data.qpos[qpos].copy()
    try:
        for opening in (0.0, 0.425, 0.85):
            dual_mirror.data.qpos[qpos] = opening
            mujoco.mj_forward(dual_mirror.model, dual_mirror.data)
            result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, body.safety)
            assert result.status == "clear"
    finally:
        dual_mirror.data.qpos[qpos] = original
        mujoco.mj_forward(dual_mirror.model, dual_mirror.data)


def test_rotational_displacement_coefficients_bound_sampled_link_motion(dual_mirror):
    geometry = xarm_geometry._SafetyModelGeometry(
        dual_mirror.model, dual_mirror.data, dual_mirror.arms, dual_mirror.grippers
    )
    scratch_initial = mujoco.MjData(dual_mirror.model)
    scratch_moved = mujoco.MjData(dual_mirror.model)
    delta = np.array([0.03, -0.05, 0.04, -0.02, 0.05, -0.04, 0.03])

    for arm_id, binding in dual_mirror.arms.items():
        scratch_initial.qpos[:] = dual_mirror.data.qpos
        scratch_moved.qpos[:] = dual_mirror.data.qpos
        scratch_moved.qpos[binding.qpos] += delta
        mujoco.mj_kinematics(dual_mirror.model, scratch_initial)
        mujoco.mj_kinematics(dual_mirror.model, scratch_moved)
        bounds = geometry.coefficients[arm_id] @ np.abs(delta)
        for geom in np.flatnonzero(bounds > 0.0):
            points = xarm_geometry._geom_local_points(dual_mirror.model, int(geom))
            initial_rotation = scratch_initial.geom_xmat[geom].reshape(3, 3)
            moved_rotation = scratch_moved.geom_xmat[geom].reshape(3, 3)
            initial = scratch_initial.geom_xpos[geom] + points @ initial_rotation.T
            moved = scratch_moved.geom_xpos[geom] + points @ moved_rotation.T
            actual = float(np.max(np.linalg.norm(moved - initial, axis=1)))
            assert actual <= bounds[geom] + 1e-9


def test_full_travel_envelope_contains_an_unsampled_opening(dual_mirror):
    geometry = xarm_geometry._SafetyModelGeometry(
        dual_mirror.model, dual_mirror.data, dual_mirror.arms, dual_mirror.grippers
    )
    joint_names = (
        "left_driver_joint",
        "left_finger_joint",
        "left_inner_knuckle_joint",
        "right_driver_joint",
        "right_finger_joint",
        "right_inner_knuckle_joint",
    )
    joints = [
        dual_mirror.model.joint(f"left_arm/gripper/{name}").id for name in joint_names
    ]
    qpos = dual_mirror.model.jnt_qposadr[joints]
    root = dual_mirror.model.body("left_arm/gripper/xarm_gripper_base_link").id
    scratch = mujoco.MjData(dual_mirror.model)

    def base_local_points(geom: int, opening: float) -> np.ndarray:
        scratch.qpos[:] = dual_mirror.data.qpos
        scratch.qpos[qpos] = opening
        mujoco.mj_kinematics(dual_mirror.model, scratch)
        rotation = scratch.geom_xmat[geom].reshape(3, 3)
        points = xarm_geometry._geom_local_points(dual_mirror.model, geom)
        world = scratch.geom_xpos[geom] + points @ rotation.T
        base_rotation = scratch.xmat[root].reshape(3, 3)
        return (world - scratch.xpos[root]) @ base_rotation

    direction = np.array([0.2, 0.7, -0.6])
    direction = direction / np.linalg.norm(direction)
    gripper_bodies = dual_mirror.grippers["left_arm"].bodies
    tested = 0
    for geom, envelope in geometry.envelopes.items():
        if int(dual_mirror.model.geom_bodyid[geom]) not in gripper_bodies:
            continue
        reference = base_local_points(geom, 0.425)
        unsampled = base_local_points(geom, 0.481371)
        actual = float(np.max(np.abs((unsampled - reference) @ direction)))
        assert actual <= envelope.width(direction) + 1e-9
        tested += 1
    assert tested > 0


def test_configuration_budget_exhaustion_fails_closed(dual_mirror):
    body = _dual_body()
    safety = replace(body.safety, max_configuration_checks=1)
    current = dual_mirror.tcp_pose("left_arm")
    target = Pose(
        (current.position[0] + 0.01, current.position[1], current.position[2]),
        current.quaternion_xyzw,
    )

    result = inspect_xarm_batch(dual_mirror, {"left_arm": target}, safety)

    assert result.status == "reject"
    assert result.reason == "configuration_check_budget_exhausted"
    assert result.evidence["fail_closed"] is True


def test_distance_query_budget_exhaustion_fails_closed(dual_mirror):
    body = _dual_body()
    safety = replace(
        _fixed_snapshot_config(body),
        max_distance_queries=1,
    )
    left = dual_mirror.tcp_pose("left_arm")

    result = inspect_xarm_batch(
        dual_mirror, {"left_arm": _shifted(left, -0.12)}, safety
    )

    assert result.status == "reject"
    assert result.reason == "distance_query_budget_exhausted"
    assert result.evidence["fail_closed"] is True


def test_sweep_substep_counts_must_be_powers_of_two():
    body = _dual_body()

    with pytest.raises(ValueError, match="power of two"):
        replace(body.safety, max_sweep_substeps=3)


def test_stationary_batch_is_certified_once_without_empty_grid_duplication(dual_mirror):
    body = _dual_body()
    current = dual_mirror.tcp_pose("left_arm")

    result = inspect_xarm_batch(dual_mirror, {"left_arm": current}, body.safety)

    assert result.status == "clear"
    assert result.evidence["configuration_checks"] == 1
    trajectory = cast(dict[str, Any], result.evidence["joint_trajectory_model"])
    assert trajectory["substeps_evaluated"] == 1


def test_gripper_envelope_hull_matches_full_trajectory_and_bounds_unit_sphere(
    dual_mirror,
):
    geometry = xarm_geometry._SafetyModelGeometry(
        dual_mirror.model, dual_mirror.data, dual_mirror.arms, dual_mirror.grippers
    )
    rng = np.random.default_rng(12345)
    directions = rng.normal(size=(128, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.vstack((np.eye(3), directions))

    assert geometry.envelopes
    for geom_id, envelope in geometry.envelopes.items():
        assert envelope.hull_vectors is not None
        for direction in directions:
            projections = envelope.trajectories @ direction
            brute_force = (
                float(np.max(np.max(projections, axis=0) - np.min(projections, axis=0)))
                + envelope.slack_m
            )
            hull_width = envelope.width(direction)
            assert abs(hull_width - brute_force) <= 1e-12
            assert hull_width <= envelope.scalar_bound_m + 1e-12
        # Verify vectorized batch width matches per-geom envelope_width.
        pair_matches = np.flatnonzero(geometry.pair_geom1 == geom_id)
        if len(pair_matches):
            sample_pairs = pair_matches[:4]
            sample_dirs = directions[: len(sample_pairs)]
            batched = geometry.pair_envelope_widths(
                dual_mirror.data, sample_pairs, sample_dirs
            )
            for idx, pair_index in enumerate(sample_pairs):
                pair = geometry.pairs[int(pair_index)]
                expected = geometry.envelope_width(
                    dual_mirror.model, dual_mirror.data, pair.geom1, sample_dirs[idx]
                ) + geometry.envelope_width(
                    dual_mirror.model, dual_mirror.data, pair.geom2, sample_dirs[idx]
                )
                assert abs(float(batched[idx]) - expected) <= 1e-12


def test_world_aabbs_fast_formula_matches_eight_corner_projection(dual_mirror):
    model = dual_mirror.model
    data = dual_mirror.data
    fast_min, fast_max = xarm_geometry._world_aabbs(model, data)

    centers = model.geom_aabb[:, :3]
    halves = model.geom_aabb[:, 3:]
    signs = np.array(np.meshgrid(*((-1.0, 1.0),) * 3)).T.reshape(-1, 3)
    local = centers[:, None, :] + signs[None, :, :] * halves[:, None, :]
    rotations = data.geom_xmat.reshape(model.ngeom, 3, 3)
    world = data.geom_xpos[:, None, :] + local @ rotations.transpose(0, 2, 1)
    expected_min = np.min(world, axis=1)
    expected_max = np.max(world, axis=1)

    assert np.allclose(fast_min, expected_min, rtol=0.0, atol=1e-12)
    assert np.allclose(fast_max, expected_max, rtol=0.0, atol=1e-12)


def test_scalar_broadphase_and_initial_grid_bound_close_proximity_queries(
    dual_mirror,
):
    body = _dual_body()
    original_qpos = dual_mirror.data.qpos.copy()
    try:
        # Place right arm in close proximity to left arm (still clear with
        # full_travel_envelope), then step right arm slightly.
        left_pose = dual_mirror.tcp_pose("left_arm")
        right_pose = dual_mirror.tcp_pose("right_arm")
        close_right = Pose(
            (
                right_pose.position[0] + 0.08,
                right_pose.position[1] + 0.10,
                right_pose.position[2],
            ),
            right_pose.quaternion_xyzw,
        )
        solved = xarm_ik.solve_xarm_tcp_ik(
            dual_mirror.model,
            dual_mirror.data,
            dual_mirror._ik,
            dual_mirror.arms["right_arm"],
            close_right,
        )
        assert solved
        right_qpos = dual_mirror.arms["right_arm"].qpos
        dual_mirror.data.qpos[right_qpos] = dual_mirror._ik.qpos[right_qpos]
        mujoco.mj_forward(dual_mirror.model, dual_mirror.data)

        stepped_right = Pose(
            (
                close_right.position[0],
                close_right.position[1] + 0.002,
                close_right.position[2],
            ),
            close_right.quaternion_xyzw,
        )
        full = replace(body.safety, gripper_motion_model="full_travel_envelope")
        result = inspect_xarm_batch(
            dual_mirror,
            {"left_arm": left_pose, "right_arm": stepped_right},
            full,
        )

        assert result.status == "clear"
        assert (
            result.evidence["minimum_certified_clearance_m"]
            > body.safety.collision_margin_m
        )
        # 1 moving arm with initial_sweep_substeps=2 certifies directly on the
        # 2 initial cells without redundant corner or depth-0 scans.
        assert result.evidence["configuration_checks"] == 2
        # Sound broadphase culling uses the direction-independent scalar
        # envelope, so close proximity now needs more exact narrowphase queries.
        assert cast(int, result.evidence["distance_queries"]) <= 64
    finally:
        dual_mirror.data.qpos[:] = original_qpos
        mujoco.mj_forward(dual_mirror.model, dual_mirror.data)


def test_per_batch_exact_cache_avoids_duplicate_environment_distance_queries(
    dual_mirror, monkeypatch
):
    body = _dual_body()
    # A 0.14 m test margin forces arm_environment pairs past broadphase on the
    # 2x2 initial grid while remaining clear, so each arm's cell center is
    # shared across two positions of the other arm.
    safety = replace(
        _fixed_snapshot_config(body),
        collision_margin_m=0.14,
        initial_sweep_substeps=2,
        max_sweep_substeps=8,
    )
    left = dual_mirror.tcp_pose("left_arm")
    right = dual_mirror.tcp_pose("right_arm")
    targets = {
        "left_arm": Pose(
            (left.position[0] + 0.01, left.position[1], left.position[2]),
            left.quaternion_xyzw,
        ),
        "right_arm": Pose(
            (right.position[0] + 0.01, right.position[1], right.position[2]),
            right.quaternion_xyzw,
        ),
    }

    calls: list[tuple[int, int, tuple[float, ...], tuple[float, ...]]] = []
    real_geom_distance = xarm_model.mj.mj_geomDistance

    def recording_geom_distance(model, data, geom1, geom2, distmax, fromto):
        q_left = tuple(
            round(float(v), 12) for v in data.qpos[dual_mirror.arms["left_arm"].qpos]
        )
        q_right = tuple(
            round(float(v), 12) for v in data.qpos[dual_mirror.arms["right_arm"].qpos]
        )
        calls.append((int(geom1), int(geom2), q_left, q_right))
        return real_geom_distance(model, data, geom1, geom2, distmax, fromto)

    monkeypatch.setattr(xarm_model.mj, "mj_geomDistance", recording_geom_distance)
    result = inspect_xarm_batch(dual_mirror, targets, safety)

    assert result.status == "clear"
    assert result.evidence["configuration_checks"] == 4
    assert result.evidence["distance_queries"] == len(calls)
    geometry = dual_mirror._safety_geometry
    assert geometry is not None
    env_keys = [
        (geom1, geom2, q_left if geometry.geom_arms[geom1] == "left_arm" else q_right)
        for geom1, geom2, q_left, q_right in calls
        if geom2 not in geometry.geom_arms
    ]
    assert len(env_keys) > 0
    # Every (arm_geom, static_geom, arm_qpos) query executes at most once across
    # the 2D Cartesian product grid.
    assert len(env_keys) == len(set(env_keys))


def test_parent_to_child_pruning_keeps_subdivision_queries_bounded(dual_mirror):
    body = _dual_body()
    safety = replace(
        _fixed_snapshot_config(body),
        collision_margin_m=0.15,
        initial_sweep_substeps=2,
        max_sweep_substeps=8,
    )
    left = dual_mirror.tcp_pose("left_arm")
    right = dual_mirror.tcp_pose("right_arm")
    targets = {
        "left_arm": Pose(
            (left.position[0] + 0.01, left.position[1], left.position[2]),
            left.quaternion_xyzw,
        ),
        "right_arm": Pose(
            (right.position[0] + 0.01, right.position[1], right.position[2]),
            right.quaternion_xyzw,
        ),
    }

    result = inspect_xarm_batch(dual_mirror, targets, safety)

    assert result.status == "clear"
    trajectory = cast(dict[str, Any], result.evidence["joint_trajectory_model"])
    assert trajectory["substeps_evaluated"] >= 4
    checks = cast(int, result.evidence["configuration_checks"])
    queries = cast(int, result.evidence["distance_queries"])
    assert checks > 4
    assert (
        cast(float, result.evidence["minimum_certified_clearance_m"])
        > safety.collision_margin_m
    )
    # Child cells only re-check pairs that remained uncertain on their parent,
    # keeping average exact queries per check well below a full-pair rescan.
    assert queries <= checks * 2


def test_non_target_corner_collision_is_rejected_even_when_target_is_clear(dual_mirror):
    body = _dual_body()
    safety = _fixed_snapshot_config(body)
    left = dual_mirror.tcp_pose("left_arm")
    right = dual_mirror.tcp_pose("right_arm")
    # Both arms shift -0.16 m in Y: endpoints (0, 0) and (1, 1) stay separated,
    # while desynchronized corner (1, 0) collides left_arm into stationary right_arm.
    targets = {
        "left_arm": _shifted(left, -0.16),
        "right_arm": _shifted(right, -0.16),
    }

    result = inspect_xarm_batch(dual_mirror, targets, safety)

    assert result.status == "reject"
    assert result.reason == "path_clearance_violation"
    pair = cast(dict[str, Any], result.evidence["collision_pair"])
    assert pair["kind"] == "arm_arm"


def test_inspection_invalidates_across_mirror_mutations_and_distinct_configs(
    dual_mirror,
):
    body = _dual_body()
    original_qpos = dual_mirror.data.qpos.copy()
    try:
        left = dual_mirror.tcp_pose("left_arm")
        target = _shifted(left, -0.12)
        fixed = _fixed_snapshot_config(body)

        # Distinct safety configs on identical state produce distinct verdicts.
        clear_fixed = inspect_xarm_batch(dual_mirror, {"left_arm": target}, fixed)
        full = replace(fixed, gripper_motion_model="full_travel_envelope")
        reject_env = inspect_xarm_batch(dual_mirror, {"left_arm": target}, full)
        assert clear_fixed.status == "clear"
        assert reject_env.status == "reject"

        # Mutating mirror.data.qpos into a closer right-arm pose flips the
        # previously clear fixed-snapshot target to reject with no stale reuse.
        right = dual_mirror.tcp_pose("right_arm")
        closer_right = _shifted(right, 0.08)
        assert xarm_ik.solve_xarm_tcp_ik(
            dual_mirror.model,
            dual_mirror.data,
            dual_mirror._ik,
            dual_mirror.arms["right_arm"],
            closer_right,
        )
        right_qpos = dual_mirror.arms["right_arm"].qpos
        dual_mirror.data.qpos[right_qpos] = dual_mirror._ik.qpos[right_qpos]
        mujoco.mj_forward(dual_mirror.model, dual_mirror.data)

        after_mutation = inspect_xarm_batch(dual_mirror, {"left_arm": target}, fixed)
        assert after_mutation.status == "reject"
        assert after_mutation.reason == "path_clearance_violation"
    finally:
        dual_mirror.data.qpos[:] = original_qpos
        mujoco.mj_forward(dual_mirror.model, dual_mirror.data)


def test_planar_support_table_covers_all_gripper_envelopes_and_matches_world_basis(
    dual_mirror,
):
    geometry = xarm_geometry._SafetyModelGeometry(
        dual_mirror.model, dual_mirror.data, dual_mirror.arms, dual_mirror.grippers
    )
    assert geometry._all_envelopes_planar
    rng = np.random.default_rng(2026)
    rand_dirs = rng.normal(size=(64, 3))
    rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
    world_dirs = np.vstack((np.eye(3), -np.eye(3), rand_dirs))

    for envelope in geometry.envelopes.values():
        ps = envelope.planar_support
        assert ps is not None
        xmat_row = dual_mirror.data.xmat[envelope.base_body].tolist()
        wb = ps.world_basis(xmat_row)
        rotation = dual_mirror.data.xmat[envelope.base_body].reshape(3, 3)
        # Include exact polygon edge-normal boundary directions in world frame.
        b0, b1 = ps.basis
        basis_mat = np.array([b0, b1], dtype=float)
        edge_local = (
            np.column_stack((np.cos(ps.normal_angles), np.sin(ps.normal_angles)))
            @ basis_mat
        )
        edge_world = edge_local @ rotation.T
        all_dirs = np.vstack((world_dirs, edge_world))
        for direction in all_dirs:
            local = rotation.T @ direction
            projections = envelope.trajectories @ local
            brute_force = (
                float(np.max(np.max(projections, axis=0) - np.min(projections, axis=0)))
                + envelope.slack_m
            )
            fast = ps.width_world_basis(
                wb, float(direction[0]), float(direction[1]), float(direction[2])
            )
            assert fast >= brute_force - 1e-12
            assert abs(fast - brute_force) <= 1e-12
        assert geometry._envelope_width_for(
            dual_mirror.data, envelope, np.zeros(3, dtype=float)
        ) == pytest.approx(envelope.scalar_bound_m, abs=1e-12)


def test_broadphase_fast_path_matches_fallbacks_under_subdivision(
    dual_mirror, monkeypatch
):
    body = _dual_body()
    # Move both arms inward simultaneously from neutral so adaptive subdivision
    # exercises both large (>16) and small (<=16) active sets.
    left = dual_mirror.tcp_pose("left_arm")
    right = dual_mirror.tcp_pose("right_arm")
    targets = {
        "left_arm": Pose(
            (left.position[0], left.position[1] - 0.04, left.position[2] - 0.01),
            left.quaternion_xyzw,
        ),
        "right_arm": Pose(
            (right.position[0], right.position[1] + 0.04, right.position[2] + 0.01),
            right.quaternion_xyzw,
        ),
    }
    safety = replace(
        body.safety,
        gripper_motion_model="full_travel_envelope",
        initial_sweep_substeps=2,
        max_sweep_substeps=16,
    )

    geometry = xarm_geometry.prepare_safety_geometry(dual_mirror)
    optimized = inspect_xarm_batch(dual_mirror, targets, safety)
    assert optimized.status == "clear"
    assert cast(int, optimized.evidence["configuration_checks"]) > 4
    trajectory = cast(dict[str, Any], optimized.evidence["joint_trajectory_model"])
    assert trajectory["substeps_evaluated"] >= 4

    with monkeypatch.context() as mp:
        mp.setattr(geometry, "arms_kinematically_independent", False)
        uncached = inspect_xarm_batch(dual_mirror, targets, safety)

    nonplanar_env1 = tuple(
        None if env is None else replace(env, planar_support=None)
        for env in geometry.pair_env1
    )
    nonplanar_env2 = tuple(
        None if env is None else replace(env, planar_support=None)
        for env in geometry.pair_env2
    )
    with monkeypatch.context() as mp:
        mp.setattr(geometry, "_all_envelopes_planar", False)
        mp.setattr(geometry, "pair_env1", nonplanar_env1)
        mp.setattr(geometry, "pair_env2", nonplanar_env2)
        nonplanar = inspect_xarm_batch(dual_mirror, targets, safety)

    for baseline in (uncached, nonplanar):
        assert optimized.status == baseline.status
        assert optimized.reason == baseline.reason
        assert (
            optimized.evidence["configuration_checks"]
            == baseline.evidence["configuration_checks"]
        )
        assert (
            optimized.evidence["distance_queries"]
            == baseline.evidence["distance_queries"]
        )
        assert optimized.evidence["minimum_certified_clearance_m"] == pytest.approx(
            baseline.evidence["minimum_certified_clearance_m"], abs=1e-12
        )
        opt_worst = cast(dict[str, Any], optimized.evidence["worst_pair"])
        base_worst = cast(dict[str, Any], baseline.evidence["worst_pair"])
        assert opt_worst["geom1"] == base_worst["geom1"]
        assert opt_worst["geom2"] == base_worst["geom2"]
        assert opt_worst["distance_source"] == base_worst["distance_source"]
        assert (
            opt_worst["cell_center_parameters"] == base_worst["cell_center_parameters"]
        )
        assert opt_worst["certified_clearance_m"] == pytest.approx(
            base_worst["certified_clearance_m"], abs=1e-12
        )


def test_workspace_escape_requires_componentwise_non_worsening_and_strict_reduction():
    bounds = AxisAlignedBounds((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    current = (1.10, 0.5, 0.5)

    inward, inward_evidence = xarm_workspace._workspace_non_worsening(
        bounds, current, (1.05, 0.5, 0.5)
    )
    assert inward
    assert inward_evidence["reduction_m"] == pytest.approx(0.05)

    inside, inside_evidence = xarm_workspace._workspace_non_worsening(
        bounds, current, (0.95, 0.5, 0.5)
    )
    assert inside
    assert inside_evidence["target_inside_bounds"]
    assert inside_evidence["reduction_m"] == pytest.approx(0.10)

    traded, traded_evidence = xarm_workspace._workspace_non_worsening(
        bounds, current, (1.02, 0.5, -0.01)
    )
    assert not traded
    assert not traded_evidence["componentwise_not_worse"]

    for endpoint in ((1.10, 0.5, 0.5), (1.11, 0.5, 0.5)):
        allowed, _ = xarm_workspace._workspace_non_worsening(bounds, current, endpoint)
        assert not allowed
