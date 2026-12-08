from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from body_integration_toolkit.bodies.configuration import (
    load_body,
    load_body_config,
    read_body,
)

mujoco = pytest.importorskip("mujoco")
MujocoBackend = import_module(
    "body_integration_toolkit.backends.sim.mujoco"
).MujocoBackend

ROOT = Path(__file__).resolve().parents[1]
BODIES = ROOT / "configs" / "bodies"
ASSETS = ROOT / "models" / "xarm7"


def frame_geoms(model):
    return [
        index
        for index in range(model.ngeom)
        if model.geom(index).name.startswith("frame/")
    ]


def backend_for(name):
    body = load_body(BODIES / f"{name}.yaml")
    return MujocoBackend(
        body.arms,
        ASSETS,
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        batch_safety_config=body.safety,
    )


def test_frame_model_is_body_config_driven():
    assert load_body(BODIES / "dual_xarm7.yaml").frame_model == "aluminum_frame"
    assert load_body(BODIES / "left_xarm7.yaml").frame_model == "aluminum_frame"
    assert load_body(BODIES / "upright_xarm7.yaml").frame_model is None


@pytest.mark.parametrize(
    "frame,match",
    [
        ({"model": "unknown"}, "Unsupported frame model"),
        ({"model": "aluminum_frame", "extra": True}, "exactly one model key"),
    ],
)
def test_reject_invalid_frame_configuration(frame, match):
    data = load_body_config(BODIES / "dual_xarm7.yaml")
    data["frame"] = frame
    with pytest.raises(ValueError, match=match):
        read_body(data, BODIES)


def test_aluminum_frame_is_static_visible_collision_geometry():
    sim = backend_for("dual_xarm7")
    try:
        frame = frame_geoms(sim.model)
        assert len(frame) == 38
        assert all(sim.model.geom_bodyid[index] == 0 for index in frame)
        assert all(
            sim.model.geom_type[index] == mujoco.mjtGeom.mjGEOM_BOX for index in frame
        )
        assert all(sim.model.geom_contype[index] == 1 for index in frame)
        assert all(sim.model.geom_conaffinity[index] == 1 for index in frame)
        assert all(sim.model.geom_group[index] == 0 for index in frame)
    finally:
        sim.close()


def test_diagonal_braces_are_short_low_and_stay_outside_the_tower_interior():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "aluminum_frame.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    expected_centers = {
        "brace_leftright_front": (0.083, 0.1715, 0.140616847),
        "brace_leftright_back": (-0.083, -0.1715, 0.140616847),
        "brace_frontback_left": (0.1715, 0.083, 0.140616847),
        "brace_frontback_right": (-0.1715, -0.083, 0.140616847),
    }
    for name, center in expected_centers.items():
        geom = model.geom(name).id
        np.testing.assert_allclose(data.geom_xpos[geom], center, atol=1e-9)
        assert model.geom_size[geom][2] == pytest.approx(0.134)
        axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
        ends = data.geom_xpos[geom] + np.array((-0.134, 0.134))[:, None] * axis
        assert min(ends[:, 2]) == pytest.approx(0.040, abs=1e-8)
        assert max(ends[:, 2]) == pytest.approx(0.241233695, abs=1e-8)
        horizontal = np.linalg.norm((ends[1] - ends[0])[:2])
        assert horizontal == pytest.approx(0.177, abs=1e-8)

        # The tower interior begins 20 mm inside the post centerlines at |x| or |y| < 0.063.
        # Each brace centerline lies on a post plane at 0.083, so its 40 mm square section
        # only touches that interior boundary and never crosses it.
        transverse = 1 if name.startswith("brace_frontback") else 0
        assert abs(center[transverse]) == pytest.approx(0.083)
        inner_face = abs(center[transverse]) - model.geom_size[geom][transverse]
        assert inner_face == pytest.approx(0.063, abs=1e-9)


def test_600mm_members_are_horizontal_base_reinforcement():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "aluminum_frame.xml"))
    members = []
    for index in range(model.ngeom):
        name = model.geom(index).name
        if name.startswith("base_reinforcement_x_"):
            members.append((name, index))
    assert len(members) == 2
    assert {name for name, _ in members} == {
        "base_reinforcement_x_y-1",
        "base_reinforcement_x_y+1",
    }
    for name, index in members:
        np.testing.assert_allclose(
            model.geom_pos[index],
            (0, -0.083 if name.endswith("y-1") else 0.083, 0.02),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            model.geom_size[index], (0.3, 0.02, 0.02), atol=1e-12
        )
        assert model.geom_pos[index][2] + model.geom_size[index][2] <= 0.04 + 1e-12


def test_frame_is_absent_for_the_tabletop_body():
    sim = backend_for("upright_xarm7")
    try:
        assert frame_geoms(sim.model) == []
    finally:
        sim.close()


def test_initial_arm_pose_does_not_penetrate_the_frame():
    sim = backend_for("dual_xarm7")
    try:
        frame = frame_geoms(sim.model)
        arms = [
            index
            for index in range(sim.model.ngeom)
            if sim.model.geom(index).name.startswith(("left_arm/", "right_arm/"))
            and sim.model.geom_contype[index]
            and sim.model.geom_conaffinity[index]
        ]
        assert frame and arms
        for contact in sim.data.contact:
            pair = {
                sim.model.geom(contact.geom1).name,
                sim.model.geom(contact.geom2).name,
            }
            if any(name.startswith("frame/") for name in pair):
                assert contact.dist >= -1e-9, pair
        nearest = min(
            mujoco.mj_geomDistance(sim.model, sim.data, frame_id, arm_id, 1.0, None)
            for frame_id in frame
            for arm_id in arms
        )
        assert nearest >= -1e-9
    finally:
        sim.close()


def test_neck_visual_does_not_intersect_the_box_top():
    sim = backend_for("dual_xarm7")
    try:
        frame = frame_geoms(sim.model)
        neck = [
            index
            for index in range(sim.model.ngeom)
            if sim.model.geom(index).name.startswith("neck/")
        ]
        assert frame and neck
        nearest = min(
            mujoco.mj_geomDistance(sim.model, sim.data, frame_id, neck_id, 1.0, None)
            for frame_id in frame
            for neck_id in neck
        )
        assert nearest >= -1e-9
    finally:
        sim.close()


def test_physical_frame_replaces_only_the_abstract_support_sites():
    body = load_body(BODIES / "dual_xarm7.yaml")

    def make(frame_model):
        return MujocoBackend(
            body.arms,
            ASSETS,
            camera_mounts=body.camera_mounts,
            frame_model=frame_model,
            batch_safety_config=body.safety,
        )

    framed = make("aluminum_frame")
    unframed = make(None)
    try:
        assert unframed.model.nsite - framed.model.nsite == 3
    finally:
        framed.close()
        unframed.close()
