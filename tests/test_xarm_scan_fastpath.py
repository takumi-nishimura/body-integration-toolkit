"""Focused regression coverage for constant-time scan fast-path refactoring."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from body_integration_toolkit.contracts import ArmCommand
from tests.test_xarm_escape import _escape_safety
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
    prepared_mujoco_backend,
)

mujoco = pytest.importorskip("mujoco")
xarm_geometry = import_module("body_integration_toolkit.backends.xarm_geometry")


def test_unrolled_signed_aabb_matches_sequence_form_exactly():
    scalar = xarm_geometry._signed_aabb_distance_lower_bound
    unrolled = xarm_geometry._signed_aabb_distance_lower_bound_values
    rng = np.random.default_rng(7574)
    for _ in range(512):
        minimum1 = rng.normal(size=3)
        extents1 = rng.uniform(0.001, 0.4, size=3)
        minimum2 = minimum1 + rng.normal(scale=0.2, size=3)
        extents2 = rng.uniform(0.001, 0.4, size=3)
        maximum1 = minimum1 + extents1
        maximum2 = minimum2 + extents2
        expected = scalar(
            minimum1.tolist(), maximum1.tolist(), minimum2.tolist(), maximum2.tolist()
        )
        actual = unrolled(
            float(minimum1[0]),
            float(minimum1[1]),
            float(minimum1[2]),
            float(maximum1[0]),
            float(maximum1[1]),
            float(maximum1[2]),
            float(minimum2[0]),
            float(minimum2[1]),
            float(minimum2[2]),
            float(maximum2[0]),
            float(maximum2[1]),
            float(maximum2[2]),
        )
        assert actual == expected


def test_tick7574_scan_fastpath_preserves_certification_workload_and_result():
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_escape_safety(),
    ) as sim:
        sim.data.qpos[sim._arms["left_arm"].qpos] = _TICK7574_LEFT_ARM_QPOS
        sim.data.qpos[sim._arms["right_arm"].qpos] = _TICK7574_RIGHT_ARM_QPOS
        sim.data.qvel[:] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        for binding in sim._arms.values():
            ctrl = sim._hold_controls(binding, sim.data)
            assert ctrl is not None
            sim.data.ctrl[binding.actuators] = ctrl

        batch = sim.send_batch(
            (
                ArmCommand("left_arm", _TICK7574_LEFT_TARGET, 1),
                ArmCommand("right_arm", _TICK7574_RIGHT_TARGET, 2),
            )
        )

    assert all(result.outcome == "accepted" for result in batch.results)
    result = batch.results[0]
    assert result.send_result is not None
    prediction = result.send_result.evidence["batch_inspection"]
    scaling = prediction["motion_scaling"]
    assert scaling["certification_workload"] == {
        "configuration_checks": 1272,
        "distance_queries": 1687,
        "scan_cache_hits": 292,
    }
    assert scaling["fraction"] == 0.0625
    assert scaling["escape_margin_m"] == pytest.approx(0.0173452914406576)
    assert prediction["batch"]["configuration_checks"] == 112
    assert prediction["batch"]["distance_queries"] == 155
    assert prediction["batch"]["scan_cache_hits"] == 291
    assert prediction["batch"]["minimum_certified_clearance_m"] == pytest.approx(
        0.017346020708987952
    )
