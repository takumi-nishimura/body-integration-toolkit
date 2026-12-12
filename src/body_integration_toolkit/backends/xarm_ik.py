"""Damped TCP inverse kinematics for a single xArm."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import mujoco
import numpy as np

from ..contracts import Pose

if TYPE_CHECKING:
    from .xarm_model import XArmIndices

# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)
XARM_POSITION_TOL_M = 2e-5
XARM_ANGLE_TOL_RAD = 1e-4


def solve_xarm_tcp_ik(
    model: mj.MjModel,
    source: mj.MjData,
    scratch: mj.MjData,
    arm: XArmIndices,
    target: Pose,
    *,
    initial_joints: Sequence[float] | None = None,
) -> bool:
    """Solve the shared six-dimensional TCP IK into ``scratch``.

    Iteration starts from ``initial_joints`` when supplied, otherwise from the
    joint positions in ``source``. It never mutates ``source``. The returned
    scratch configuration is meaningful only when this returns True.
    """
    scratch.qpos[:] = source.qpos
    if initial_joints is not None:
        seed = np.asarray(initial_joints, dtype=float)
        if seed.shape != (7,) or not np.all(np.isfinite(seed)):
            raise ValueError("IK seed must contain seven finite joint positions")
        scratch.qpos[arm.qpos] = seed
    lower, upper = arm.limits.T
    scratch.qpos[arm.qpos] = np.clip(scratch.qpos[arm.qpos], lower, upper)
    target_xyzw = np.asarray(target.quaternion_xyzw, dtype=float)
    target_norm = float(np.linalg.norm(target_xyzw))
    if target_norm == 0.0:
        raise ValueError("target quaternion must be nonzero")
    target_wxyz = np.empty(4, dtype=float)
    target_wxyz[0] = target_xyzw[3]
    target_wxyz[1:] = target_xyzw[:3]
    target_wxyz /= target_norm
    desired_flat = np.empty(9, dtype=float)
    mj.mju_quat2Mat(desired_flat, target_wxyz)
    desired = desired_flat.reshape(3, 3)
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    jac = np.empty((6, 7), dtype=float)
    error6 = np.empty(6, dtype=float)
    gram = np.empty((6, 6), dtype=float)
    dq = np.empty(7, dtype=float)
    updated = np.empty(7, dtype=float)
    damping = 0.02**2 * np.eye(6)
    error = np.empty((3, 3), dtype=float)
    error_quat = np.empty(4, dtype=float)
    dr = np.empty(3, dtype=float)
    for _ in range(80):
        mj.mj_kinematics(model, scratch)
        actual = scratch.site_xmat[arm.tcp].reshape(3, 3)
        dp = target.position - scratch.site_xpos[arm.tcp]
        np.matmul(desired, actual.T, out=error)
        mj.mju_mat2Quat(error_quat, error.ravel())
        mj.mju_quat2Vel(dr, error_quat, 1.0)
        if (
            np.linalg.norm(dp) <= XARM_POSITION_TOL_M
            and np.linalg.norm(dr) <= XARM_ANGLE_TOL_RAD
        ):
            return True
        mj.mj_comPos(model, scratch)
        mj.mj_jacSite(model, scratch, jacp, jacr, arm.tcp)
        jac[:3, :] = jacp[:, arm.dofs]
        jac[3:, :] = jacr[:, arm.dofs]
        error6[:3] = dp
        error6[3:] = dr
        np.matmul(jac, jac.T, out=gram)
        gram += damping
        solution = np.linalg.solve(gram, error6)
        np.matmul(jac.T, solution, out=dq)
        dq *= min(1.0, 0.2 / max(np.max(np.abs(dq)), 1e-12))
        q = scratch.qpos[arm.qpos]
        np.add(q, dq, out=updated)
        np.clip(updated, lower, upper, out=updated)
        scratch.qpos[arm.qpos] = updated
    return False
