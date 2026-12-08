import copy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.bodies.configuration import (
    load_body,
    load_body_config,
    read_body,
)
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.geometry import compose, inverse

BODIES = Path(__file__).resolve().parents[1] / "configs" / "bodies"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("dual_xarm7", [[0, 1, 0], [0, -1, 0]]),
        ("left_xarm7", [[0, 1, 0]]),
        ("upright_xarm7", [[0, 0, 1]]),
    ],
)
def test_mount_axes_in_torso_frame(name, expected):
    body = load_body(BODIES / f"{name}.yaml")
    assert len(body.arms) == len(expected)
    for arm, axis in zip(body.arms, expected, strict=True):
        actual = Rotation.from_quat(arm.mount.quaternion_xyzw).apply([0, 0, 1])
        np.testing.assert_allclose(actual, axis, atol=1e-10)
    if len(expected) == 2:
        left, right = body.arms
        assert left.mount.position[1] > 0 > right.mount.position[1]
        assert left.mount.position[2] == right.mount.position[2]


def test_dual_frame_mounts_and_fixed_neck_match_the_reconstructed_geometry():
    neck_joints = (
        0,
        0.090540047659422,
        0.301090754123565,
        0,
        -0.697024747218648,
        0,
    )
    for name, count in (("dual_xarm7", 2), ("left_xarm7", 1)):
        body = load_body(BODIES / f"{name}.yaml")
        assert len(body.arms) == count
        left = next(arm for arm in body.arms if arm.id == "left_arm")
        np.testing.assert_allclose(left.mount.position, (0, 0.148, 1.243))
        assert len(body.camera_mounts) == 1
        neck = body.camera_mounts[0]
        assert neck.id == "neck" and neck.model_ref == "lite6"
        np.testing.assert_allclose(neck.mount.position, (0, 0, 1.346))
        assert neck.initial_joints == neck_joints
        assert body.head_camera is not None
        np.testing.assert_allclose(
            body.head_camera.position,
            (0.20788010753606515, -0.0000014528397573361, 1.539843385246745),
            atol=1e-12,
        )


def test_compose_inverse_use_frame_of_translation():
    parent = Pose(
        (1, 0, 0), tuple(Rotation.from_euler("z", 90, degrees=True).as_quat())
    )
    child = Pose((1, 0, 0))
    tip = compose(parent, child)
    np.testing.assert_allclose(tip.position, [1, 1, 0])
    recovered = compose(inverse(parent), tip)
    np.testing.assert_allclose(recovered.position, child.position, atol=1e-10)
    np.testing.assert_allclose(
        recovered.quaternion_xyzw, child.quaternion_xyzw, atol=1e-10
    )


@pytest.mark.parametrize(
    "damage",
    [
        "cycle",
        "unknown-parent",
        "duplicate",
        "joint-name",
        "joint-count",
        "missing-model",
    ],
)
def test_reject_invalid_body_before_connecting(damage):
    data = load_body_config(BODIES / "dual_xarm7.yaml")
    left, right = data["components"][:2]
    if damage == "cycle":
        left["parent_frame"] = right["id"] + "/base"
        right["parent_frame"] = left["id"] + "/base"
    elif damage == "unknown-parent":
        left["parent_frame"] = "absent"
    elif damage == "duplicate":
        data["components"].append(copy.deepcopy(left))
    elif damage == "joint-name":
        left["initial_joints"]["other_joint"] = left["initial_joints"].pop("joint1")
    elif damage == "joint-count":
        left["initial_joints"].pop("joint7")
    else:
        left["model_ref"] = "other_model"
    with pytest.raises(ValueError):
        read_body(data, BODIES)
