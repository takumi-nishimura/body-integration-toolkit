"""Regression tests for collision-certification latency and operational boundaries."""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from body_integration_toolkit.backends import xarm_certification
from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
from body_integration_toolkit.backends.xarm_certification import inspect_xarm_batch
from body_integration_toolkit.backends.xarm_geometry import (
    _signed_aabb_distance_lower_bound,
    _signed_aabb_distance_lower_bounds,
)
from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.bodies.hand import trigger_input
from body_integration_toolkit.contracts import ArmCommand, Pose
from tests.test_xarm_escape import (
    _install_trapped_arm_geometry,
    _install_trapped_gripper_geometry,
)

mujoco = pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def prepared_full_body_backend(*, safety=None, batch_inspector=None):
    """Run the shipped dual body, including frame and neck collision geometry."""
    body = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")
    sim = MujocoBackend(
        body.arms,
        ROOT / "models",
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        batch_inspector=batch_inspector,
        batch_safety_config=body.safety if safety is None else safety,
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    try:
        yield sim
    finally:
        sim.close()


def _batch_model(result) -> str:
    assert result.send_result is not None
    prediction = result.send_result.evidence.get(
        "batch_inspection"
    ) or result.send_result.evidence.get("collision_guard", {}).get("prediction", {})
    return cast(
        str,
        prediction.get("batch", {})
        .get("collision_model", {})
        .get("gripper_motion_model", ""),
    )


def test_signed_aabb_lower_bound_covers_disjoint_nested_and_vectorized_cases():
    box1_min = (0.0, 0.0, 0.0)
    box1_max = (1.0, 1.0, 1.0)
    assert _signed_aabb_distance_lower_bound(
        box1_min, box1_max, (1.03, 0.0, 0.0), (2.0, 1.0, 1.0)
    ) == pytest.approx(0.03)
    assert _signed_aabb_distance_lower_bound(
        box1_min, box1_max, (1.03, 1.04, 0.0), (2.0, 2.0, 1.0)
    ) == pytest.approx(0.05)
    # A nested pair may require 0.8 m of translation before the containing
    # boxes separate, so -0.8 m is a valid signed-distance lower bound.
    assert _signed_aabb_distance_lower_bound(
        box1_min, box1_max, (0.2, 0.2, 0.2), (0.8, 0.8, 0.8)
    ) == pytest.approx(-0.8)

    rng = np.random.default_rng(7)
    minimum = rng.normal(size=(20, 3))
    maximum = minimum + rng.uniform(0.01, 0.5, size=(20, 3))
    geom1 = rng.integers(0, 20, size=100)
    geom2 = rng.integers(0, 20, size=100)
    vector = _signed_aabb_distance_lower_bounds(minimum, maximum, geom1, geom2)
    scalar = [
        _signed_aabb_distance_lower_bound(
            tuple(minimum[a]), tuple(maximum[a]), tuple(minimum[b]), tuple(maximum[b])
        )
        for a, b in zip(geom1, geom2, strict=True)
    ]
    np.testing.assert_allclose(vector, scalar, rtol=0, atol=1e-12)


def test_trapped_idle_tick_cost_and_escape_culling_stay_inside_control_budget():
    calls = []

    def counting_inspector(mirror, targets, safety_config, **kwargs):
        calls.append((dict(targets), safety_config, dict(kwargs)))
        return inspect_xarm_batch(mirror, targets, safety_config, **kwargs)

    with prepared_full_body_backend(batch_inspector=counting_inspector) as sim:
        _install_trapped_gripper_geometry(sim)
        _install_trapped_arm_geometry(sim)
        opening = sim.observe_hands()["left_arm"].opening_fraction

        def idle_tick():
            pose = sim.observe()["left_arm"].pose
            batch = sim.send_batch((ArmCommand("left_arm", pose, 1),))
            hand = sim.send_hand("left_arm", trigger_input(opening))
            assert batch.results[0].outcome == "accepted"
            assert hand.accepted_command is not None
            return batch.results[0]

        # An unchanged opening rewrites the same actuator target. It must not
        # re-certify stationary arms at all.
        idle_tick()
        calls.clear()
        sim.send_hand("left_arm", trigger_input(opening))
        assert calls == []

        result = idle_tick()
        prediction = result.send_result.evidence["batch_inspection"]
        batch_evidence = prediction["batch"]
        assert (
            batch_evidence["distance_queries"]
            < batch_evidence["collision_model"]["pair_count"]
        )

        durations = []
        for _ in range(7):
            started = time.perf_counter_ns()
            idle_tick()
            durations.append((time.perf_counter_ns() - started) / 1e6)
        assert statistics.median(durations) < 5.0
        assert max(durations) < 10.0


def test_bounded_at_snapshot_remains_engaged_during_incremental_motion():
    body = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")
    assert body.safety is not None
    safety = replace(body.safety, gripper_motion_model="bounded_at_snapshot")
    with prepared_full_body_backend(safety=safety) as sim:
        # Let the startup hand transient settle past the configured settling gate.
        sim.advance(2_200_000_000)
        reference = sim.observe()["left_arm"].pose
        models = []
        for tick in range(4):
            x, y, z = reference.position
            target = Pose((x + 0.001, y, z), reference.quaternion_xyzw)
            sim.set_batch_hand_motion_hint(False)
            batch = sim.send_batch((ArmCommand("left_arm", target, tick + 1),))
            result = batch.results[0]
            assert result.outcome == "accepted"
            models.append(_batch_model(result))
            assert result.send_result is not None
            assert result.send_result.accepted_target is not None
            reference = result.send_result.accepted_target
            sim.advance(10_000_000)

    assert models == ["bounded_at_snapshot"] * 4


def test_ik_reach_boundary_executes_certified_prefix_instead_of_latching():
    with prepared_full_body_backend() as sim:
        start = sim.observe()["left_arm"].pose
        # This target is inside the cheap TCP box but outside the convergence
        # basin of the fixed-orientation IK at the full displacement.
        target = Pose((0.50, 0.0, 0.75), start.quaternion_xyzw)

        result = sim.send("left_arm", target)

    assert result.accepted_target is not None
    assert result.reason == ""
    prediction = result.evidence["batch_inspection"]
    scaling = prediction["motion_scaling"]
    assert scaling["original_reason"] == "ik_no_convergence"
    assert scaling["fraction_space"] == "cartesian_tcp"
    assert scaling["search"] == "bisection_tcp_interpolation"
    assert 0.0 < scaling["fraction"] < 1.0


def test_cartesian_prefix_search_reuses_successful_ik_as_seed(monkeypatch):
    with prepared_full_body_backend() as sim:
        start = sim.observe()["left_arm"].pose
        target = Pose((0.50, 0.0, 0.75), start.quaternion_xyzw)
        original_solve = xarm_certification.solve_xarm_tcp_ik
        calls = []

        def solve_spy(model, source, scratch, arm, solve_target, **kwargs):
            converged = original_solve(
                model, source, scratch, arm, solve_target, **kwargs
            )
            calls.append(
                {
                    "seed": kwargs.get("initial_joints"),
                    "joints": tuple(float(v) for v in scratch.qpos[arm.qpos]),
                    "converged": converged,
                }
            )
            return converged

        monkeypatch.setattr(xarm_certification, "solve_xarm_tcp_ik", solve_spy)
        result = sim.send("left_arm", target)

        assert result.reason == ""
        seeded = [call for call in calls if call["seed"] is not None]
        assert seeded
        for index, call in enumerate(calls):
            if call["seed"] is None:
                continue
            seed = tuple(float(v) for v in call["seed"])
            assert any(
                prior["converged"] and prior["joints"] == seed
                for prior in calls[:index]
            )


def test_workspace_boundary_executes_certified_prefix_instead_of_rejecting():
    with prepared_full_body_backend() as sim:
        start = sim.observe()["left_arm"].pose
        x, y, z = start.position
        target = Pose((x + 4.0, y, z), start.quaternion_xyzw)

        result = sim.send("left_arm", target)

    assert result.accepted_target is not None
    assert result.reason == ""
    prediction = result.evidence["batch_inspection"]
    assert prediction["batch_status"] == "clear"
    scaling = prediction["motion_scaling"]
    assert scaling["original_reason"] == "tcp_outside_workspace_bounds"
    assert scaling["original_evidence"] == {
        "stage": "cheap_tcp_bounds",
        "violating_arms": ["left_arm"],
        "collision_model": "not_evaluated_after_cheap_reject",
    }
    assert scaling["search"] == "bisection_tcp_interpolation"
    assert scaling["fraction_space"] == "cartesian_tcp"
    assert 0.0 < scaling["fraction"] < 1.0
    expected_x = x + 4.0 * scaling["fraction"]
    assert result.accepted_target.position[0] == pytest.approx(expected_x)
    body = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")
    assert body.safety is not None
    assert body.safety.tcp_bounds_m["left_arm"].contains(
        result.accepted_target.position
    )


def test_successful_ik_seed_extraction_ignores_malformed_arm_entries():
    from body_integration_toolkit.backends.xarm_batch import _successful_ik_seeds

    assert (
        _successful_ik_seeds(
            {
                "arms": {
                    "bad_type": {"joint_positions": ("bad",) * 7},
                    "bad_length": {"joint_positions": (0.0,) * 6},
                    "bad_finite": {"joint_positions": (0.0, float("nan")) + (0.0,) * 5},
                    "too_large": {"joint_positions": (10**10000,) * 7},
                }
            }
        )
        == {}
    )
    assert _successful_ik_seeds({"arms": []}) == {}


def test_malformed_custom_inspector_joint_positions_fail_closed_in_fraction_search():
    from body_integration_toolkit.backends.xarm_batch import prepare_xarm_batch

    huge = 10**10000

    def malformed_inspector(mirror, targets, safety_config):
        return {
            "status": "rejected",
            "reason": "ik_no_convergence",
            "evidence": {"test": "malformed_joint_positions"},
            "arms": {
                arm_id: {
                    "reason": "ik_no_convergence",
                    "evidence": {},
                    "joint_positions": (huge,) * 7,
                }
                for arm_id in targets
            },
        }

    with prepared_full_body_backend() as sim:
        start = sim.observe()["left_arm"].pose
        commands = (
            ArmCommand("left_arm", Pose((0.50, 0.0, 0.75), start.quaternion_xyzw), 1),
            ArmCommand("right_arm", sim.observe()["right_arm"].pose, 2),
        )
        preparation = prepare_xarm_batch(
            commands,
            sim._safety_mirror,
            malformed_inspector,
            sim._batch_safety_config,
        )

    assert not preparation.write_authorized
    assert preparation.reason == "batch_geometry_invalid"
    assert preparation.evidence["error"]["type"] == "OverflowError"
