"""Regression tests for the allocation-free TCP IK rotation path."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.backends.xarm_ik import (
    XARM_ANGLE_TOL_RAD,
    XARM_POSITION_TOL_M,
    solve_xarm_tcp_ik,
)
from body_integration_toolkit.contracts import Pose
from tests.test_collision_certification_fixes import prepared_full_body_backend

mujoco = pytest.importorskip("mujoco")


def _scipy_oracle_solve(model, source, scratch, arm, target) -> bool:
    scratch.qpos[:] = source.qpos
    lower, upper = arm.limits.T
    scratch.qpos[arm.qpos] = np.clip(scratch.qpos[arm.qpos], lower, upper)
    desired = Rotation.from_quat(target.quaternion_xyzw).as_matrix()
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    damping = 0.02**2 * np.eye(6)
    for _ in range(80):
        mujoco.mj_kinematics(model, scratch)
        actual = scratch.site_xmat[arm.tcp].reshape(3, 3)
        dp = target.position - scratch.site_xpos[arm.tcp]
        dr = Rotation.from_matrix(desired @ actual.T).as_rotvec()
        if (
            np.linalg.norm(dp) <= XARM_POSITION_TOL_M
            and np.linalg.norm(dr) <= XARM_ANGLE_TOL_RAD
        ):
            return True
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_jacSite(model, scratch, jacp, jacr, arm.tcp)
        jac = np.vstack((jacp[:, arm.dofs], jacr[:, arm.dofs]))
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping, np.r_[dp, dr])
        dq *= min(1.0, 0.2 / max(np.max(np.abs(dq)), 1e-12))
        q = scratch.qpos[arm.qpos]
        scratch.qpos[arm.qpos] = np.clip(q + dq, lower, upper)
    return False


@pytest.mark.parametrize("reverse", [False, True])
def test_mujoco_rotation_ik_matches_scipy_oracle_on_success_and_failure(reverse):
    with prepared_full_body_backend() as sim:
        mirror = sim._safety_mirror
        arm = mirror.arms["left_arm"]
        if reverse:
            arm = replace(
                arm, qpos=arm.qpos[::-1], dofs=arm.dofs[::-1], limits=arm.limits[::-1]
            )
        start = sim.observe()["left_arm"].pose
        x, y, z = start.position
        cases = (
            Pose(start.position, start.quaternion_xyzw),
            Pose((x + 0.001, y, z), start.quaternion_xyzw),
            Pose((0.50, 0.0, 0.75), start.quaternion_xyzw),
            Pose((x + 0.001, y, z), tuple(2.0 * v for v in start.quaternion_xyzw)),
        )
        for target in cases:
            oracle_scratch = mujoco.MjData(mirror.model)
            fast_scratch = mujoco.MjData(mirror.model)
            expected = _scipy_oracle_solve(
                mirror.model, mirror.data, oracle_scratch, arm, target
            )
            actual = solve_xarm_tcp_ik(
                mirror.model, mirror.data, fast_scratch, arm, target
            )

            assert actual == expected
            np.testing.assert_allclose(
                fast_scratch.qpos[arm.qpos],
                oracle_scratch.qpos[arm.qpos],
                rtol=0.0,
                atol=1e-12,
            )


def test_reused_fk_buffer_does_not_leak_between_prefixes_or_sessions():
    from body_integration_toolkit.backends.xarm_certification import (
        XArmBatchCertificationSession,
    )

    with prepared_full_body_backend() as sim:
        mirror = sim._safety_mirror
        start = sim.observe()["left_arm"].pose
        x, y, z = start.position
        baseline = mirror.data.qpos.copy()
        endpoints = []
        for offset in (0.001, -0.001, 0.001):
            target = Pose((x + offset, y, z), start.quaternion_xyzw)
            session = XArmBatchCertificationSession(
                mirror, {"left_arm": target}, sim._batch_safety_config
            )
            session.inspect_prefix(1.0)
            endpoint = session.tcp_poses_at_fraction(1.0)["left_arm"]
            endpoints.append(endpoint)
            np.testing.assert_allclose(
                endpoint.position, target.position, atol=XARM_POSITION_TOL_M, rtol=0
            )
            np.testing.assert_allclose(
                session.tcp_poses_at_fraction(0.0)["left_arm"].position,
                start.position,
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_array_equal(mirror.data.qpos, baseline)
        assert endpoints[0] == endpoints[2]
