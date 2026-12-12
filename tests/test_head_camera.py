import json
import os
from contextlib import ExitStack, closing
from dataclasses import replace
from itertools import combinations
from math import cos, radians, sin, tan
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.bodies.head_camera import HeadCameraRig
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("head_left", "head_right", "head_center")


def test_shared_dual_body_selects_zed_mini_and_accepts_recorded_camera_overrides():
    configs = ROOT / "configs/experiments"
    manual = Experiment.load(configs / "keyboard_dual.yaml")
    demo = Experiment.load(configs / "dual_xarm7_demo.yaml")
    rig = manual.head_camera
    assert rig is not None and rig == demo.head_camera == manual.body.head_camera
    assert rig.housing == "zed_mini" and rig.baseline_m == 0.063
    assert (rig.width, rig.height) == (672, 376)
    assert (rig.height / 2) / tan(radians(rig.fovy_deg) / 2) == pytest.approx(367)
    old = replace(manual, config=manual.config | {"head_camera": {"baseline_m": 0.064}})
    assert old.head_camera == HeadCameraRig(baseline_m=0.064)
    assert replace(demo, config=demo.config | {"head_camera": None}).head_camera is None


@pytest.fixture
def make_backend():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend

    body = load_body(ROOT / "configs/bodies/dual_xarm7.yaml")
    arms, camera_mounts = body.arms, body.camera_mounts
    with ExitStack() as resources:

        def make(rig=None):
            backend = MujocoBackend(
                arms,
                ROOT / "models/xarm7",
                head_rig=rig,
                camera_mounts=camera_mounts,
                frame_model=body.frame_model,
                batch_safety_config=body.safety,
            )
            backend.connect()
            backend.prepare()
            backend.enable()
            return resources.enter_context(closing(backend))

        yield make


@pytest.mark.parametrize(
    "changes",
    [
        {"position": (0, 1)},
        {"position": (0, np.nan, 0)},
        {"baseline_m": 0},
        {"baseline_m": -0.01},
        {"baseline_m": np.inf},
        {"baseline_m": True},
        {"pitch_down_deg": np.nan},
        {"pitch_down_deg": -1},
        {"pitch_down_deg": 91},
        {"fovy_deg": 0},
        {"fovy_deg": 180},
        {"width": 320.5},
        {"height": 0},
        {"height": True},
        {"width": 2**31},
        {"housing": "unknown"},
        {"housing": "zed_mini", "baseline_m": 0.08},
    ],
)
def test_invalid_rig(changes):
    with pytest.raises(ValueError):
        replace(HeadCameraRig(), **changes)


def test_no_rig_builds_no_cameras(make_backend, monkeypatch):
    renderer = Mock(side_effect=AssertionError("unexpected GL context"))
    monkeypatch.setattr("mujoco.Renderer", renderer)
    sim = make_backend()
    assert sim.model.ncam == 0
    assert sim.head_camera_calibration() == {}
    assert sim.capture_head_rgb() == {}
    renderer.assert_not_called()


def test_camera_housing_is_mounted_on_the_lens_frame_and_preserves_arm_physics(
    make_backend,
):
    mujoco = pytest.importorskip("mujoco")
    rig = Experiment.load(ROOT / "configs/experiments/keyboard_dual.yaml").head_camera
    assert rig is not None
    sim = make_backend(rig)
    control = make_backend(replace(rig, housing=None))
    model = sim.model
    housing = model.geom("zed_mini/housing").id
    assert model.geom_type[housing] == mujoco.mjtGeom.mjGEOM_MESH
    parts = [
        i for i in range(model.ngeom) if model.geom(i).name.startswith("zed_mini/")
    ]
    assert parts and all(model.geom_group[i] == 5 for i in parts)
    assert not np.any(model.geom_contype[parts]) and not np.any(
        model.geom_conaffinity[parts]
    )
    calibration = sim.head_camera_calibration()
    for name, sign in zip(CAMERAS, (1, -1, 0), strict=True):
        info = calibration[name]
        assert info["housing"] == "zed_mini"
        transform = np.array(info["T_torso_from_optical"])
        np.testing.assert_allclose(
            transform[:3, 3], np.add(rig.position, (0, sign * 0.0315, 0))
        )
    case = sim.data.body("zed_mini/optical_midpoint")
    optical = np.array(calibration["head_center"]["T_torso_from_optical"])
    np.testing.assert_allclose(case.xpos, optical[:3, 3])
    np.testing.assert_allclose(
        case.xmat.reshape(3, 3)[:, 0], optical[:3, 2], atol=1e-14
    )
    assert not any(
        model.geom(i).name == "head_camera_mount" for i in range(model.ngeom)
    )
    neck = sim.data.body("neck/neck_base")
    np.testing.assert_allclose(neck.xpos, (0, 0, 1.346), atol=1e-12)
    flange = sim.data.site("neck/attachment_site").xpos
    pitch = radians(rig.pitch_down_deg)
    bracket_direction = np.array((cos(pitch), 0.0, -sin(pitch)))
    np.testing.assert_allclose(
        rig.position, flange + 0.01 * bracket_direction, atol=2e-7
    )
    neck_parts = [
        i for i in range(model.ngeom) if model.geom(i).name.startswith("neck/")
    ]
    assert len(neck_parts) == 7
    assert all(model.geom_group[i] == 2 for i in neck_parts)
    assert mujoco.MjvOption().geomgroup[2] == 1
    assert not np.any(model.geom_contype[neck_parts])
    assert not np.any(model.geom_conaffinity[neck_parts])
    assert (sim.model.nq, sim.model.nv, sim.model.nu) == (26, 26, 16)
    for body in (sim, control):
        start = body.observe()["left_arm"].pose
        goal = Pose(tuple(np.add(start.position, (0.025, 0, 0))), start.quaternion_xyzw)
        assert body.send("left_arm", goal).accepted_target == goal
        body.advance(100_000_000)
    np.testing.assert_array_equal(sim.data.qpos, control.data.qpos)
    np.testing.assert_array_equal(sim.data.ctrl, control.data.ctrl)


@pytest.mark.parametrize(
    "override",
    (
        {"pitch_down_deg": 38.0},
        {"position": (0.205877852522925, 0.0, 1.53790983005625)},
    ),
)
def test_zed_mini_on_the_fixed_neck_rejects_inconsistent_camera_geometry(
    make_backend, override
):
    rig = Experiment.load(ROOT / "configs/experiments/keyboard_dual.yaml").head_camera
    assert rig is not None
    with pytest.raises(ValueError, match="fixed Lite 6 neck"):
        make_backend(replace(rig, **override))


def test_zed_housing_clears_neck_end_link_with_the_10mm_bracket(make_backend):
    rig = Experiment.load(ROOT / "configs/experiments/keyboard_dual.yaml").head_camera
    assert rig is not None
    sim = make_backend(rig)

    def mesh_vertices(name):
        geom = sim.model.geom(name).id
        mesh = sim.model.geom_dataid[geom]
        start = sim.model.mesh_vertadr[mesh]
        count = sim.model.mesh_vertnum[mesh]
        local = sim.model.mesh_vert[start : start + count]
        rotation = sim.data.geom_xmat[geom].reshape(3, 3)
        return local @ rotation.T + sim.data.geom_xpos[geom]

    pitch = radians(rig.pitch_down_deg)
    axis = np.array((cos(pitch), 0.0, -sin(pitch)))
    housing = mesh_vertices("zed_mini/housing")
    end_link = mesh_vertices("neck/link6_visual")
    axial = (housing @ axis).min() - (end_link @ axis).max()
    nearest = np.linalg.norm(housing[:, None, :] - end_link[None, :, :], axis=2).min()
    assert axial == pytest.approx(0.002308020941344, abs=1e-7)
    assert nearest == pytest.approx(0.006711576120182, abs=1e-7)


def test_lower_pick_and_place_workspace_projects_inside_all_head_views(make_backend):
    rig = Experiment.load(ROOT / "configs/experiments/keyboard_dual.yaml").head_camera
    assert rig is not None
    sim = make_backend(rig)
    calibration = sim.head_camera_calibration()
    workspace_points = (
        (0.45, 0.0, 0.80),
        (0.38, 0.22, 0.84),
        (0.38, -0.22, 0.84),
        (0.40, 0.25, 0.85),
        (0.40, -0.25, 0.85),
        (0.50, 0.25, 0.80),
        (0.50, -0.25, 0.80),
    )
    margin_px = 25.0
    for camera in CAMERAS:
        info = calibration[camera]
        transform = np.array(info["T_torso_from_optical"])
        rotation, origin = transform[:3, :3], transform[:3, 3]
        intr = info["intrinsics"]
        for point in workspace_points:
            x, y, z = rotation.T @ (np.array(point) - origin)
            u = intr["cx"] + intr["fx"] * x / z
            v = intr["cy"] + intr["fy"] * y / z
            assert z > 0
            assert margin_px <= u <= rig.width - 1 - margin_px
            assert margin_px <= v <= rig.height - 1 - margin_px


@pytest.mark.skipif(
    os.environ.get("XARM7_HEAD_RGB_TEST") != "1", reason="opt-in offscreen OpenGL"
)
def test_zed_housing_appears_in_the_overview_and_never_occludes_its_three_views(
    make_backend,
):
    mujoco = pytest.importorskip("mujoco")
    rig = Experiment.load(ROOT / "configs/experiments/keyboard_dual.yaml").head_camera
    assert rig is not None
    sim = make_backend(rig)
    housing = sim.model.geom("zed_mini/housing").id
    camera = mujoco.MjvCamera()
    camera.lookat[:] = rig.position
    camera.distance = 0.38
    camera.azimuth = 165
    camera.elevation = -8
    options = mujoco.MjvOption()
    options.geomgroup[5] = 1
    with mujoco.Renderer(sim.model, height=rig.height, width=rig.width) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(sim.data, camera=camera, scene_option=options)
        seg = renderer.render()

        def area(segmentation, ids):
            return np.count_nonzero(
                (segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
                & np.isin(segmentation[:, :, 0], ids)
            )

        assert area(seg, [housing]) > 200
        arm_links = {
            name: [
                g
                for g in range(sim.model.ngeom)
                if sim.model.geom(g).name.startswith(name + "/")
            ]
            for name in ("left_arm", "right_arm")
        }
        for eye in CAMERAS:
            renderer.update_scene(sim.data, camera=eye)
            seg = renderer.render()
            assert not area(seg, [housing])
            assert all(area(seg, ids) > 50 for ids in arm_links.values())
    first = sim.capture_head_rgb()
    for arm, state in sim.observe().items():
        target = Pose(
            tuple(np.add(state.pose.position, (0.04, 0, 0))), state.pose.quaternion_xyzw
        )
        assert sim.send(arm, target).accepted_target == target
    mujoco.mj_forward(sim.model, sim.data)
    for eye, image in sim.capture_head_rgb().items():
        np.testing.assert_array_equal(first[eye], image)


@pytest.mark.parametrize(
    "rig",
    [
        HeadCameraRig(),
        HeadCameraRig(
            position=(-0.13, 0.018, 1.51),
            baseline_m=0.08,
            pitch_down_deg=29.5,
            fovy_deg=79,
            width=713,
            height=501,
        ),
    ],
)
def test_fixed_calibration_projects_both_tools_with_rectified_disparity(
    make_backend, monkeypatch, rig
):
    renderer = Mock(side_effect=AssertionError("calibration opened GL"))
    monkeypatch.setattr("mujoco.Renderer", renderer)
    sim = make_backend(rig)
    calibration = sim.head_camera_calibration()
    assert json.loads(json.dumps(calibration, allow_nan=False)) == calibration
    assert set(calibration) == set(CAMERAS)
    assert sim.model.ncam == 3
    assert sim.model.vis.global_.offwidth >= rig.width
    assert sim.model.vis.global_.offheight >= rig.height

    pitch = radians(rig.pitch_down_deg)
    f = (rig.height / 2) / tan(radians(rig.fovy_deg) / 2)
    cx, cy = (rig.width - 1) / 2, (rig.height - 1) / 2
    tools = sim.observe()
    projections = {arm: {} for arm in tools}
    for name, side in zip(CAMERAS, (1, -1, 0), strict=True):
        cam_id = sim.model.camera(name).id
        assert sim.model.cam_bodyid[cam_id] == 0
        assert sim.model.cam_ipd[cam_id] == 0
        np.testing.assert_array_equal(
            sim.model.cam_resolution[cam_id], [rig.width, rig.height]
        )
        cal = calibration[name]
        assert cal["parent_frame"] == "avatar/torso"
        assert cal["optical_frame"] == f"{name}/optical"
        assert cal["torso_axes"] == ["forward", "left", "up"]
        assert cal["optical_axes"] == ["right", "down", "forward"]
        assert cal["pixel_origin"] == "top_left_pixel_center"
        assert cal["length_unit"] == "m"
        assert cal["resolution"] == [rig.width, rig.height]
        intr = cal["intrinsics"]
        assert intr == pytest.approx({"fx": f, "fy": f, "cx": cx, "cy": cy})

        transform = np.array(cal["T_torso_from_optical"])
        rotation, origin = transform[:3, :3], transform[:3, 3]
        np.testing.assert_array_equal(transform[3], [0, 0, 0, 1])
        np.testing.assert_allclose(
            origin, np.add(rig.position, (0, side * rig.baseline_m / 2, 0)), atol=1e-14
        )
        np.testing.assert_allclose(rotation[:, 0], [0, -1, 0], atol=1e-14)
        np.testing.assert_allclose(
            rotation[:, 2], [cos(pitch), 0, -sin(pitch)], atol=1e-14
        )
        gl_rotation = sim.data.cam_xmat[cam_id].reshape(3, 3)
        np.testing.assert_allclose(origin, sim.data.cam_xpos[cam_id], atol=1e-14)
        np.testing.assert_allclose(
            rotation, gl_rotation @ np.diag([1, -1, -1]), atol=1e-14
        )

        for arm, state in tools.items():
            x, y, z = rotation.T @ (state.pose.position - origin)
            u, v = intr["cx"] + intr["fx"] * x / z, intr["cy"] + intr["fy"] * y / z
            assert z > 0 and 0 < v < rig.height
            if arm == "left_arm":
                assert 0 < u < cx
            else:
                assert cx < u < rig.width
            projections[arm][name] = (u, v, z)

    for eye in projections.values():
        ul, vl, zl = eye["head_left"]
        ur, vr, zr = eye["head_right"]
        uc, vc, zc = eye["head_center"]
        np.testing.assert_allclose([vl, vr, zl, zr], [vc, vc, zc, zc], atol=1e-12)
        assert ul - ur == pytest.approx(f * rig.baseline_m / zc)
        assert uc == pytest.approx((ul + ur) / 2)
    renderer.assert_not_called()


def test_lazy_renderer_samples_one_instant_and_releases_resources(
    make_backend, monkeypatch
):
    factory = Mock()
    monkeypatch.setattr("mujoco.Renderer", factory)
    rig = HeadCameraRig(width=32, height=24)
    sim = make_backend(rig)
    factory.assert_not_called()
    exposures = []

    def update_scene(data, camera):
        exposures.append((camera, data.time))
        if len(exposures) == 1:
            # Let the live simulation move between rendering the first and second views.
            sim.advance(2_000_000)

    def render(*, out):
        out.fill(len(exposures))
        return out

    renderer = factory.return_value
    renderer.update_scene.side_effect = update_scene
    renderer.render.side_effect = render
    first = sim.capture_head_rgb()
    second = sim.capture_head_rgb()
    factory.assert_called_once_with(sim.model, height=rig.height, width=rig.width)
    assert exposures == [(eye, t) for t in (0, sim.data.time) for eye in CAMERAS]
    assert sim.data.time == pytest.approx(0.002)
    for i, eye in enumerate(CAMERAS, start=1):
        np.testing.assert_array_equal(first[eye], i)
        np.testing.assert_array_equal(second[eye], i + 3)
    sim.close()
    sim.close()
    renderer.close.assert_called_once_with()


@pytest.mark.skipif(
    os.environ.get("XARM7_HEAD_RGB_TEST") != "1", reason="opt-in offscreen OpenGL"
)
@pytest.mark.parametrize("rig", [HeadCameraRig(), HeadCameraRig(width=713, height=501)])
def test_real_rgb_matches_each_named_view_and_changes_with_arm_motion(
    make_backend, rig
):
    mujoco = pytest.importorskip("mujoco")

    sim = make_backend(rig)
    start = sim.observe()["left_arm"].pose
    x, y, z = start.position
    target = Pose((x + 0.08, y, z), start.quaternion_xyzw)
    assert sim.send("left_arm", target).accepted_target == target
    sim.advance(2_000_000)
    marker = sim.data.mocap_pos.copy()
    initial_x = sim.observe()["left_arm"].pose.position[0]

    def physical_state():
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(sim.model, spec))
        mujoco.mj_getState(sim.model, sim.data, state, spec)
        return state

    before = physical_state()
    images = sim.capture_head_rgb()
    np.testing.assert_array_equal(physical_state(), before)
    assert set(images) == set(CAMERAS)
    with mujoco.Renderer(sim.model, height=rig.height, width=rig.width) as reference:
        for eye in CAMERAS:
            image = images[eye]
            assert image.shape == (rig.height, rig.width, 3)
            assert image.dtype == np.uint8
            assert image.flags.owndata and image.flags.c_contiguous
            reference.update_scene(sim.data, camera=eye)
            np.testing.assert_array_equal(image, reference.render())
    for a, b in combinations(CAMERAS, 2):
        assert not np.shares_memory(images[a], images[b])
        assert not np.array_equal(images[a], images[b])

    sim.advance(600_000_000)
    assert sim.observe()["left_arm"].pose.position[0] > initial_x + 0.05
    np.testing.assert_array_equal(sim.data.mocap_pos, marker)
    after = physical_state()
    moved = sim.capture_head_rgb()
    np.testing.assert_array_equal(physical_state(), after)
    for eye in CAMERAS:
        assert not np.shares_memory(images[eye], moved[eye])
        assert not np.array_equal(images[eye], moved[eye])
