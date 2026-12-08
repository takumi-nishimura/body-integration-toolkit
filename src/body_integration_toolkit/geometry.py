"""Rigid transforms in the common right-handed frame."""

from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import Pose


def multiply(left: Rotation, right: Rotation) -> Rotation:
    """Both operands use SciPy's Rotation multiplication overload."""
    return cast(Rotation, left * right)


def compose(parent: Pose, child: Pose) -> Pose:
    rotation = Rotation.from_quat(parent.quaternion_xyzw)
    position = np.asarray(parent.position) + rotation.apply(child.position)
    orientation = multiply(rotation, Rotation.from_quat(child.quaternion_xyzw))
    return Pose(tuple(position), tuple(orientation.as_quat()))


def inverse(pose: Pose) -> Pose:
    rotation = Rotation.from_quat(pose.quaternion_xyzw).inv()
    return Pose(
        tuple(rotation.apply(-np.asarray(pose.position))), tuple(rotation.as_quat())
    )


def from_unity(pose: Pose) -> Pose:
    """Map right/up/forward axes to forward/left/up, including the reflection."""
    basis = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]])
    matrix = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
    orientation = Rotation.from_matrix(basis @ matrix @ basis.T)
    return Pose(tuple(basis @ pose.position), tuple(orientation.as_quat()))
