import hashlib
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.bodies.hand import trigger_input
from body_integration_toolkit.contracts import Arm, Pose
from tests.xarm_fixtures import (
    XARM7_ASSETS as ASSETS,
)
from tests.xarm_fixtures import (
    XARM7_GRIPPER as GRIPPER,
)
from tests.xarm_fixtures import (
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
    xarm7_test_safety,
)

mujoco = pytest.importorskip("mujoco")
MujocoBackend = import_module(
    "body_integration_toolkit.backends.sim.mujoco"
).MujocoBackend

ROOT = Path(__file__).resolve().parents[1]
ARMS = dual_xarm7_arms(gripper=GRIPPER)


@pytest.fixture
def backend():
    with prepared_mujoco_backend(
        ARMS, ASSETS, batch_safety_config=dual_xarm7_safety()
    ) as sim:
        yield sim


def test_vendored_gripper_files_match_the_pinned_upstream_digests():
    lines = (ASSETS / "SHA256SUMS").read_text().splitlines()
    entries = {
        parts[1]: parts[0]
        for line in lines
        if len(parts := line.split(maxsplit=1)) == 2
    }
    expected = {
        "hand.xml": "2b404c4470c7998003f573cfc90c4fb513ef1b4d34b2fddccecbd3ef4a0e91a2",
        "assets/base_link.stl": "cdaa4cff22f7c9cff05c6a8ed32f94fd2b11a69d37dd97a159ccee2d8dd32f13",
        "assets/left_outer_knuckle.stl": "501665812b08d67e764390db781e839adc6896a9540301d60adf606f57648921",
        "assets/left_finger.stl": "a44756eb72f9c214cb37e61dc209cd7073fdff3e4271a7423476ef6fd090d2d4",
        "assets/left_inner_knuckle.stl": "e8e48692ad26837bb3d6a97582c89784d09948fc09bfe4e5a59017859ff04dac",
        "assets/right_outer_knuckle.stl": "75ca1107d0a42a0f03802a9a49cab48419b31851ee8935f8f1ca06be1c1c91e8",
        "assets/right_finger.stl": "c5dee87c7f37baf554b8456ebfe0b3e8ed0b22b8938bd1add6505c2ad6d32c7d",
        "assets/right_inner_knuckle.stl": "b41dd2c2c550281bf78d7cc6fa117b14786700e5c453560a0cb5fd6dfa0ffb3e",
        "LICENSE": "4fe659325706d0fc41592c8743d085a0bdf778056249f2a108943d22be916fb2",
    }
    assert len(entries) == 19
    for name, digest in expected.items():
        assert entries[name] == digest
        assert hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() == digest
    assert "BSD" not in (ASSETS / "LICENSE").read_text()
    assert (
        "Redistribution and use in source and binary forms"
        in (ASSETS / "LICENSE").read_text()
    )


def test_standard_dual_body_selects_grippers_and_legacy_bodies_do_not():
    dual = load_body(ROOT / "configs/bodies/dual_xarm7.yaml")
    assert [arm.gripper for arm in dual.arms] == [GRIPPER, GRIPPER]
    for name in ("left_xarm7", "upright_xarm7"):
        assert [
            arm.gripper
            for arm in load_body(ROOT / "configs/bodies" / f"{name}.yaml").arms
        ] == [None]


def test_grippers_are_optional_independently_for_each_arm():
    plain_arms = dual_xarm7_arms()
    mixed = [ARMS[0], plain_arms[1]]
    sim = MujocoBackend(mixed, ASSETS, batch_safety_config=dual_xarm7_safety())
    sim.connect()
    sim.prepare()
    sim.enable()
    try:
        assert (sim.model.njnt, sim.model.nu) == (20, 15)
        assert set(sim.observe_hands()) == {"left_arm"}
        assert sim.send_hand("right_arm", trigger_input(0.5)).reason == "unknown_target"
        assert len(sim.observe()["left_arm"].joint_positions) == 7
        assert len(sim.observe()["right_arm"].joint_positions) == 7
        with pytest.raises(KeyError, match="right_arm/gripper"):
            sim.model.body("right_arm/gripper/xarm_gripper_base_link")
    finally:
        sim.close()


def test_flange_mount_open_geometry_and_tcp_are_upstream_and_unchanged(backend):
    assert (backend.model.njnt, backend.model.nu) == (26, 16)
    hands = backend.observe_hands()
    assert set(hands) == {"left_arm", "right_arm"}
    nohand = MujocoBackend(
        dual_xarm7_arms(), ASSETS, batch_safety_config=dual_xarm7_safety()
    )
    try:
        assert (nohand.model.njnt, nohand.model.nu) == (14, 14)
        assert nohand.observe_hands() == {}
        for arm in ARMS:
            name = arm.id
            base = backend.data.body(f"{name}/gripper/xarm_gripper_base_link")
            link7 = backend.data.body(f"{name}/link7")
            flange = backend.data.site(f"{name}/attachment_site")
            np.testing.assert_allclose(base.xpos, flange.xpos, atol=1e-12)
            rotate_z_180 = Rotation.from_euler("z", np.pi).as_matrix()
            np.testing.assert_allclose(
                base.xmat.reshape(3, 3),
                link7.xmat.reshape(3, 3) @ rotate_z_180,
                atol=1e-12,
            )
            state = hands[name]
            assert state.driver_positions_rad == pytest.approx((0, 0), abs=1e-8)
            assert state.opening_fraction == pytest.approx(1.0, abs=1e-8)
            assert state.pad_center_distance_m == pytest.approx(0.092924, abs=1e-6)
            assert state.jaw_opening_m == pytest.approx(0.088924, abs=1e-6)
            np.testing.assert_allclose(
                backend.observe()[name].pose.position,
                nohand.observe()[name].pose.position,
                atol=1e-12,
            )
            assert len(backend.observe()[name].joint_positions) == 7
    finally:
        nohand.close()


@pytest.mark.parametrize(
    "active,stationary", [("left_arm", "right_arm"), ("right_arm", "left_arm")]
)
def test_each_gripper_closes_and_opens_while_the_opposite_hand_is_stationary(
    backend, active, stationary
):
    start = backend.observe_hands()
    close = backend.send_hand(active, trigger_input(0.25))
    assert close.accepted_command == trigger_input(0.25)
    assert close.command_space == "opening_fraction"
    assert close.actuator_values == pytest.approx((191.25,))
    hold = backend.send_hand(stationary, trigger_input(1.0))
    assert hold.accepted_command == trigger_input(1.0)
    backend.advance(2_000_000_000)
    closed = backend.observe_hands()
    assert closed[active].opening_fraction < 0.38
    assert 0.010 < closed[active].jaw_opening_m < 0.035
    assert closed[stationary].opening_fraction == pytest.approx(1.0, abs=0.03)
    assert closed[stationary].jaw_opening_m == pytest.approx(
        start[stationary].jaw_opening_m, abs=0.003
    )

    reopen = backend.send_hand(active, trigger_input(0.80))
    assert reopen.accepted_command == trigger_input(0.80)
    backend.advance(2_000_000_000)
    opened = backend.observe_hands()
    assert opened[active].opening_fraction > 0.68
    assert opened[active].jaw_opening_m > 0.060
    assert opened[stationary].jaw_opening_m == pytest.approx(
        start[stationary].jaw_opening_m, abs=0.003
    )


def test_both_grippers_can_move_with_an_arm_in_the_same_physics_step(backend):
    arm_state = backend.observe()["left_arm"].pose
    x, y, z = arm_state.position
    arm_target = Pose((x + 0.025, y, z), arm_state.quaternion_xyzw)
    assert backend.send("left_arm", arm_target).accepted_target == arm_target
    assert (
        backend.send_hand("left_arm", trigger_input(0.45)).accepted_command is not None
    )
    assert (
        backend.send_hand("right_arm", trigger_input(0.75)).accepted_command is not None
    )
    backend.advance(1_000_000_000)
    assert backend.observe()["left_arm"].pose.position[0] > x + 0.015
    hands = backend.observe_hands()
    assert hands["left_arm"].opening_fraction < hands["right_arm"].opening_fraction
    assert hands["left_arm"].opening_fraction < 0.65
    assert hands["right_arm"].opening_fraction < 0.95


def test_upstream_contact_exclusions_and_collision_geometry_survive_attachment(backend):
    expected = {
        ("right_inner_knuckle", "right_outer_knuckle"),
        ("right_inner_knuckle", "right_finger"),
        ("left_inner_knuckle", "left_outer_knuckle"),
        ("left_inner_knuckle", "left_finger"),
        ("left_inner_knuckle", "xarm_gripper_base_link"),
        ("right_inner_knuckle", "xarm_gripper_base_link"),
        ("left_outer_knuckle", "xarm_gripper_base_link"),
        ("right_outer_knuckle", "xarm_gripper_base_link"),
    }
    for arm in ("left_arm", "right_arm"):
        prefix = f"{arm}/gripper/"
        pairs = set()
        for signature in backend.model.exclude_signature:
            first_id = int(signature) >> 16
            second_id = int(signature) & 0xFFFF
            first = backend.model.body(first_id).name
            second = backend.model.body(second_id).name
            if first.startswith(prefix) and second.startswith(prefix):
                pair = {first.removeprefix(prefix), second.removeprefix(prefix)}
                pairs.add(tuple(sorted(pair)))
        assert pairs == {tuple(sorted(pair)) for pair in expected}
        hand_geoms = [
            geom
            for geom in range(backend.model.ngeom)
            if backend.model.geom(geom).name.startswith(prefix)
        ]
        assert hand_geoms
        assert np.any(backend.model.geom_contype[hand_geoms] != 0)
        assert np.any(backend.model.geom_conaffinity[hand_geoms] != 0)


def test_closed_gripper_contacts_do_not_block_arm_motion_but_floor_contacts_do():
    first = ARMS[0]
    sim = MujocoBackend(
        [Arm("solo", first.mount, first.initial_joints, gripper=GRIPPER)],
        ASSETS,
        batch_safety_config=xarm7_test_safety("solo"),
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    try:
        assert sim.send_hand("solo", trigger_input(0.0)).accepted_command is not None
        sim.advance(2_000_000_000)
        assert sim.observe_hands()["solo"].opening_fraction < 0.25
        start = sim.observe()["solo"].pose
        x, y, z = start.position
        nearby = Pose((x + 0.01, y, z), start.quaternion_xyzw)
        assert sim.send("solo", nearby).accepted_target == nearby
    finally:
        sim.close()

    low_mount = Pose((0, 0.23, 0.25), first.mount.quaternion_xyzw)
    low = MujocoBackend(
        [Arm("solo", low_mount, first.initial_joints, gripper=GRIPPER)],
        ASSETS,
        batch_safety_config=xarm7_test_safety("solo"),
    )
    low.connect()
    low.prepare()
    low.enable()
    try:
        start = low.observe()["solo"].pose
        x, y, z = start.position
        result = low.send("solo", Pose((x, y, z - 0.12), start.quaternion_xyzw))
        assert result.accepted_target is None
        assert result.reason == "path_clearance_violation"
    finally:
        low.close()


@pytest.mark.skipif(
    __import__("os").environ.get("XARM7_HEAD_RGB_TEST") != "1",
    reason="opt-in offscreen OpenGL",
)
def test_gripper_motion_changes_real_head_camera_frames():
    from body_integration_toolkit.bodies.head_camera import HeadCameraRig

    sim = MujocoBackend(
        ARMS,
        ASSETS,
        head_rig=HeadCameraRig(),
        batch_safety_config=dual_xarm7_safety(),
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    try:
        before = sim.capture_head_rgb()
        assert before and all(image.sum() for image in before.values())
        assert (
            sim.send_hand("left_arm", trigger_input(0.15)).accepted_command is not None
        )
        assert (
            sim.send_hand("right_arm", trigger_input(0.15)).accepted_command is not None
        )
        sim.advance(2_000_000_000)
        after = sim.capture_head_rgb()
        for camera in before:
            difference = np.abs(after[camera].astype(int) - before[camera].astype(int))
            assert np.count_nonzero(difference.sum(axis=2) > 10) > 100
    finally:
        sim.close()


def test_small_arm_step_settles_and_holds_with_the_gripper(backend):
    start = backend.observe()["left_arm"].pose
    goal = Pose(
        tuple(np.asarray(start.position) + [0.002, 0, 0]), start.quaternion_xyzw
    )
    assert backend.send("left_arm", goal).accepted_target == goal
    for step in range(1, 201):
        backend.advance(2_000_000)
        actual = backend.observe()["left_arm"].pose.position
        assert actual[0] <= goal.position[0] + 0.00002
        if step >= 100:
            assert np.linalg.norm(np.subtract(actual, goal.position)) <= 0.00002
