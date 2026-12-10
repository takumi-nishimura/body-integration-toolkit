"""Regression coverage for Cartesian scaled-pose interpolation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.backends import xarm_batch
from body_integration_toolkit.backends.xarm_batch import _scaled_pose
from body_integration_toolkit.contracts import Pose


def test_identical_orientation_interpolation_does_not_construct_slerp(monkeypatch):
    def forbidden_slerp(*args, **kwargs):
        raise AssertionError("identical orientations should not need Slerp")

    monkeypatch.setattr(xarm_batch, "Slerp", forbidden_slerp, raising=False)
    quaternion_array = np.asarray((0.62, -0.14, -0.34, 0.6926316564515793))
    quaternion = tuple(quaternion_array / np.linalg.norm(quaternion_array))
    origin = Pose((0.5, 0.2, 1.0), quaternion)
    target = Pose((0.7, -0.1, 1.2), quaternion)

    scaled = _scaled_pose(origin, target, 0.25)

    assert scaled.position == pytest.approx((0.55, 0.125, 1.05))
    assert scaled.quaternion_xyzw == pytest.approx(quaternion)


def test_antipodal_identical_orientation_uses_positive_dot_branch(monkeypatch):
    def forbidden_slerp(*args, **kwargs):
        raise AssertionError("antipodal identical orientations should not need Slerp")

    monkeypatch.setattr(xarm_batch, "Slerp", forbidden_slerp, raising=False)
    quaternion = np.asarray((0.62, -0.14, -0.34, 0.6926316564515793))
    quaternion /= np.linalg.norm(quaternion)
    origin = Pose((0.5, 0.2, 1.0), tuple(quaternion))
    target = Pose((0.7, -0.1, 1.2), tuple(-quaternion))

    scaled = _scaled_pose(origin, target, 0.5)

    assert scaled.position == pytest.approx((0.6, 0.05, 1.1))
    assert np.dot(np.asarray(scaled.quaternion_xyzw), quaternion) > 0.0
    assert scaled.quaternion_xyzw == pytest.approx(tuple(quaternion))


def test_slerp_matches_scipy_rotation_oracle_for_representative_interpolations():
    from scipy.spatial.transform import Rotation, Slerp

    rng = np.random.default_rng(20261210)
    for _ in range(32):
        q0 = rng.normal(size=4)
        q1 = rng.normal(size=4)
        q0 /= np.linalg.norm(q0)
        q1 /= np.linalg.norm(q1)
        fraction = float(rng.uniform(0.0, 1.0))
        origin = Pose((0.5, 0.2, 1.0), tuple(q0))
        target = Pose((0.7, -0.1, 1.2), tuple(q1))

        actual = _scaled_pose(origin, target, fraction)
        rotations = Rotation.from_quat(np.stack([q0, q1]))
        oracle = Rotation.from_quat(
            Slerp([0.0, 1.0], rotations)([fraction]).as_quat()[0]
        ).as_matrix()
        actual_matrix = Rotation.from_quat(actual.quaternion_xyzw).as_matrix()

        assert actual_matrix == pytest.approx(oracle, abs=2e-14)
        assert np.linalg.norm(actual.quaternion_xyzw) == pytest.approx(1.0)


def test_mujoco_matrix_quaternion_matches_scipy_oracle():
    from body_integration_toolkit.backends.mujoco_quaternion import (
        quaternion_xyzw_from_matrix,
    )

    def canonical(values):
        array = np.asarray(values, dtype=float)
        pivot = int(np.argmax(np.abs(array)))
        return -array if array[pivot] < 0.0 else array

    rng = np.random.default_rng(20261210)
    for _ in range(512):
        matrix = Rotation.random(random_state=rng).as_matrix()
        expected = canonical(Rotation.from_matrix(matrix).as_quat())
        actual = canonical(quaternion_xyzw_from_matrix(matrix))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-15)


def test_mujoco_matrix_quaternion_handles_representative_exact_rotations():
    from body_integration_toolkit.backends.mujoco_quaternion import (
        quaternion_xyzw_from_matrix,
    )

    for matrix in (
        np.eye(3),
        np.diag((1.0, -1.0, -1.0)),
        np.diag((-1.0, 1.0, -1.0)),
        np.diag((-1.0, -1.0, 1.0)),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ):
        quat = np.asarray(quaternion_xyzw_from_matrix(matrix), dtype=float)
        np.testing.assert_allclose(np.linalg.norm(quat), 1.0, atol=1e-15)
        reconstructed = Rotation.from_quat(quat).as_matrix()
        np.testing.assert_allclose(reconstructed, matrix, atol=2e-15)
