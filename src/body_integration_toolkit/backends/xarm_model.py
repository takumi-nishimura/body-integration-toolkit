"""Shared MuJoCo xArm body model assembly, inverse kinematics and collision inspection.

The simulator integrates this model with physics. The real xArm backend uses the
same compiled MJCF as a kinematic mirror so both backends inspect targets against
identical collision geometry instead of maintaining two approximations.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import cos, dist, radians, sin
from pathlib import Path

# The MuJoCo wheel exports native bindings without Python type stubs.
from typing import TYPE_CHECKING, Any, cast

import mujoco
import numpy as np

from ..bodies.assets import BodyAssets, XmlAsset, resolve_body_assets
from ..bodies.hand import XARM_GRIPPER_DRIVER_TRAVEL_RAD, XARM_GRIPPER_MODEL
from ..bodies.head_camera import OVERVIEW_GROUP, HeadCameraRig
from ..contracts import Arm, CameraMount, Pose
from .mujoco_quaternion import quaternion_xyzw_from_matrix
from .xarm_ik import XARM_POSITION_TOL_M, solve_xarm_tcp_ik

if TYPE_CHECKING:
    from .xarm_geometry import _SafetyModelGeometry
mj = cast(Any, mujoco)
XARM_STEP_NS = 2_000_000
# Camera offsets along torso +Y, expressed as fractions of the stereo baseline.
HEAD_CAMERA_OFFSETS = {"head_left": 0.5, "head_right": -0.5, "head_center": 0.0}


def pose_wxyz(pose: Pose) -> tuple[float, float, float, float]:
    x, y, z, w = pose.quaternion_xyzw
    return w, x, y, z


def add_axes(body, start: float, end: float, radius: float, group: int) -> None:
    colors = ((0.9, 0.12, 0.12, 1), (0.12, 0.72, 0.20, 1), (0.10, 0.38, 0.95, 1))
    for axis, color in zip(np.eye(3), colors, strict=True):
        body.add_site(
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*(start * axis), *(end * axis)],
            size=[radius, 0, 0],
            rgba=color,
            group=group,
        )


def _add_head_cameras(
    scene: mj.MjSpec,
    rig: HeadCameraRig,
    housing: XmlAsset | None,
    shoulder_height: float,
    has_neck_model: bool = False,
) -> None:
    pitch = radians(rig.pitch_down_deg)
    head = scene.worldbody.add_frame(
        name="head_rig", pos=rig.position, quat=(cos(pitch / 2), 0, sin(pitch / 2), 0)
    )
    if housing is not None:
        scene.attach(
            mj.MjSpec.from_file(str(housing.xml)), prefix="zed_mini/", frame=head
        )
        # A broad front fill also illuminates the downward-facing lens rims.
        scene.worldbody.add_light(
            name="front_fill",
            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            dir=(-1, 0.2, 0.35),
            diffuse=(0.34, 0.35, 0.38),
            specular=(0.20, 0.20, 0.20),
            castshadow=False,
        )
        # The ZED Mini camera_link mount is 13.25 mm below its optical midpoint.
        base = np.asarray(rig.position) - 0.01325 * np.array(
            (sin(pitch), 0, cos(pitch))
        )
        shoulder = (0, 0, shoulder_height)
        if not has_neck_model and dist(shoulder, base) > 1e-6:
            scene.worldbody.add_geom(
                name="head_camera_mount",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=(*shoulder, *base),
                size=(0.012, 0, 0),
                rgba=(0.26, 0.30, 0.34, 1),
                contype=0,
                conaffinity=0,
                group=OVERVIEW_GROUP,
            )
    # In the housing frame MuJoCo camera +X is right and +Y is up.
    for name, offset in HEAD_CAMERA_OFFSETS.items():
        head.add_camera(
            name=name,
            pos=(0, offset * rig.baseline_m, 0),
            xyaxes=(0, -1, 0, 0, 0, 1),
            resolution=(rig.width, rig.height),
            fovy=rig.fovy_deg,
            ipd=0,  # Each named camera already represents one pinhole.
        )
    visual = scene.visual.global_
    visual.offwidth = max(visual.offwidth, rig.width)
    visual.offheight = max(visual.offheight, rig.height)


def _neck_numeric_metadata(xml: Path, name: str) -> tuple[float, ...]:
    """Read generated numeric coupling metadata from the fixed-neck asset."""
    node = ET.parse(xml).getroot().find(f"custom/numeric[@name='{name}']")
    if node is None or not node.get("data"):
        raise ValueError(f"{xml}: missing generated fixed-neck metadata {name!r}")
    return tuple(float(value) for value in node.get("data", "").split())


def _add_camera_mounts(
    scene: mj.MjSpec,
    mounts: Sequence[CameraMount],
    assets: BodyAssets,
    head_rig: HeadCameraRig | None,
) -> None:
    for part in mounts:
        if part.model_ref != "lite6":
            raise ValueError(f"Unsupported fixed camera mount model: {part.model_ref}")
        model = assets.camera_mounts.get(part.model_ref)
        if model is None:
            raise ValueError(f"Unresolved fixed camera mount model: {part.model_ref}")
        expected_joints = _neck_numeric_metadata(model.xml, "joints")
        if not np.allclose(part.initial_joints, expected_joints, rtol=0, atol=1e-12):
            raise ValueError(
                f"{part.id}: initial joints do not match the generated Lite 6 neck asset"
            )
        if head_rig is not None and head_rig.housing == "zed_mini":
            (pitch,) = _neck_numeric_metadata(model.xml, "pitch_down_deg")
            position = _neck_numeric_metadata(model.xml, "camera_position")
            if not np.allclose(
                head_rig.pitch_down_deg, pitch, rtol=0, atol=1e-12
            ) or not np.allclose(head_rig.position, position, rtol=0, atol=1e-9):
                raise ValueError(
                    "The ZED Mini pitch and optical midpoint must match the fixed Lite 6 "
                    "neck; run scripts/generate_fixed_neck.py after changing the angle"
                )
        frame = scene.worldbody.add_frame(
            name=f"{part.id}/mount", pos=part.mount.position, quat=pose_wxyz(part.mount)
        )
        scene.attach(
            mj.MjSpec.from_file(str(model.xml)), prefix=f"{part.id}/", frame=frame
        )


def _add_frame(scene: mj.MjSpec, frame_model: XmlAsset | None) -> None:
    if frame_model is None:
        return
    mount = scene.worldbody.add_frame(name="aluminum_frame/mount")
    scene.attach(
        mj.MjSpec.from_file(str(frame_model.xml)), prefix="frame/", frame=mount
    )


def _robot_spec(assets: BodyAssets, gripper: str | None, annotations: int) -> mj.MjSpec:
    robot = mj.MjSpec.from_file(str(assets.arm.xml))
    # The upstream root's +0.12 m is a standalone placement, not a link length.
    base = robot.body("link_base")
    base.pos = (0, 0, 0)
    for geom in robot.geoms:
        geom.name = f"{geom.parent.name}_collision"
    robot.delete(robot.key("home"))
    tcp = robot.site("attachment_site")
    tcp.group = annotations
    tcp.size = (0.010, 0, 0)
    tcp.rgba = (0.08, 0.38, 0.62, 1)
    # The pinned attachment_site coincides with the link7 frame.
    add_axes(robot.body("link7"), 0.0, 0.045, 0.003, annotations)
    base.add_site(
        name="mount_axis",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=(0.10, 0, 0, 0.10, 0, 0.12),
        size=(0.004, 0, 0),
        rgba=(0.12, 0.65, 0.82, 1),
        group=annotations,
    )
    base.add_site(
        pos=(0.10, 0, 0.12),
        size=(0.010, 0, 0),
        rgba=(0.12, 0.65, 0.82, 1),
        group=annotations,
    )
    if gripper is not None:
        if gripper != XARM_GRIPPER_MODEL:
            raise ValueError(f"Unsupported xArm gripper model: {gripper}")
        if assets.gripper is None:
            raise ValueError(f"Resolved assets do not include gripper model: {gripper}")
        hand = mj.MjSpec.from_file(str(assets.gripper.xml))
        # Upstream xarm7.xml places the gripper root at the flange with zero offset
        # and rotates it 180 degrees about the flange z axis (wxyz 0 0 0 1).
        mount = robot.body("link7").add_frame(
            name="xarm_gripper_mount", pos=(0, 0, 0), quat=(0, 0, 0, 1)
        )
        robot.attach(hand, prefix="gripper/", frame=mount)
    return robot


def assemble_xarm_body(
    arms: Sequence[Arm],
    assets: BodyAssets,
    head_rig: HeadCameraRig | None,
    camera_mounts: Sequence[CameraMount] = (),
    frame_model: str | None = None,
) -> mj.MjModel:
    scene = build_xarm_scene(arms, assets, head_rig, camera_mounts, frame_model)
    return scene.compile()


def build_xarm_scene(
    arms: Sequence[Arm],
    assets: BodyAssets,
    head_rig: HeadCameraRig | None,
    camera_mounts: Sequence[CameraMount] = (),
    frame_model: str | None = None,
) -> mj.MjSpec:
    """Build a fresh scene so simulations can add task objects before compilation."""
    annotations = OVERVIEW_GROUP if head_rig and head_rig.housing else 0
    scene = mj.MjSpec.from_string("""
        <mujoco model="body integration toolkit">
          <option integrator="implicitfast" gravity="0 0 -9.81"/>
          <visual><global azimuth="150" elevation="-18"/></visual>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1=".18 .24 .31" rgb2=".46 .53 .60"
                     width="64" height="384"/>
            <texture name="grid" type="2d" builtin="checker" rgb1=".25 .29 .31" rgb2=".28 .32 .34"
                     width="64" height="64"/>
            <material name="ground" texture="grid" texuniform="true" texrepeat="2 2"/>
          </asset>
          <worldbody>
            <light pos="1 -1 3" dir="-.3 .3 -1" directional="true"/>
            <geom name="floor" type="plane" size="0 0 .05" material="ground"/>
          </worldbody>
        </mujoco>""")
    scene.option.timestep = XARM_STEP_NS * 1e-9
    scene.copy_during_attach = True
    shoulder_height = max(arm.mount.position[2] for arm in arms)
    if head_rig is not None:
        _add_head_cameras(
            scene, head_rig, assets.camera_housing, shoulder_height, bool(camera_mounts)
        )
    _add_camera_mounts(scene, camera_mounts, assets, head_rig)
    _add_frame(scene, assets.frame)
    world = scene.worldbody
    # These abstract sites stand in for missing support geometry in frameless bodies.
    # With the physical frame they misrepresent both the tower and the arm brackets.
    if frame_model is None and shoulder_height > 0.001:
        world.add_site(
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0, 0, 0, 0, 0, shoulder_height),
            size=(0.034, 0, 0),
            rgba=(0.22, 0.27, 0.3, 1),
        )
    for arm in arms:
        x, y, z = arm.mount.position
        if frame_model is None and np.hypot(x, y) > 0.001:
            world.add_site(
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=(0, 0, z, x, y, z),
                size=(0.032, 0, 0),
                rgba=(0.22, 0.27, 0.3, 1),
            )
        frame = world.add_frame(pos=arm.mount.position, quat=pose_wxyz(arm.mount))
        robot = _robot_spec(assets, arm.gripper, annotations)
        scene.attach(robot, prefix=f"{arm.id}/", frame=frame)
        target = world.add_body(name=f"{arm.id}/target", mocap=True)
        target.add_site(
            name=f"{arm.id}/target_site",
            size=(0.015, 0, 0),
            rgba=(1, 0.62, 0.06, 0.58),
            group=annotations,
        )
        add_axes(target, 0.049, 0.077, 0.0025, annotations)
    return scene


@dataclass(frozen=True)
class XArmIndices:
    base: int
    tcp: int
    marker: int
    qpos: np.ndarray
    dofs: np.ndarray
    actuators: np.ndarray
    limits: np.ndarray
    reach_bound: float

    @classmethod
    def bind(cls, model: mj.MjModel, name: str) -> XArmIndices:
        joints = [model.joint(f"{name}/joint{i}").id for i in range(1, 8)]
        actuators = [model.actuator(f"{name}/act{i}").id for i in range(1, 8)]
        tcp = model.site(f"{name}/attachment_site").id
        # A conservative geometric bound from the actual chain, independent of its fold.
        offsets = model.body_pos[model.jnt_bodyid[joints]]
        bound = np.linalg.norm(offsets, axis=1).sum() + np.linalg.norm(
            model.site_pos[tcp]
        )
        return cls(
            model.body(f"{name}/link_base").id,
            tcp,
            model.body(f"{name}/target").mocapid.item(),
            model.jnt_qposadr[joints],
            model.jnt_dofadr[joints],
            np.array(actuators),
            model.jnt_range[joints],
            float(bound),
        )


def _subtree_bodies(model: mj.MjModel, root: int) -> frozenset[int]:
    descendants = set()
    for body in range(1, model.nbody):
        current = body
        while current:
            if current == root:
                descendants.add(body)
                break
            current = model.body_parentid[current]
    return frozenset(descendants)


@dataclass(frozen=True)
class XArmGripperIndices:
    actuator: int
    qpos: np.ndarray
    dofs: np.ndarray
    pads: np.ndarray
    bodies: frozenset[int]
    ctrl_range: np.ndarray

    @classmethod
    def bind(cls, model: mj.MjModel, name: str) -> XArmGripperIndices:
        prefix = f"{name}/gripper"
        actuator = model.actuator(f"{prefix}/fingers_actuator").id
        joints = [
            model.joint(f"{prefix}/{side}_driver_joint").id
            for side in ("left", "right")
        ]
        pads = [
            model.geom(f"{prefix}/{side}_finger_pad_{index}").id
            for side in ("left", "right")
            for index in (1, 2)
        ]
        driver_range = model.jnt_range[joints[0]]
        if (
            not np.allclose(driver_range, (0.0, XARM_GRIPPER_DRIVER_TRAVEL_RAD))
            or not np.allclose(model.actuator_ctrlrange[actuator], (0.0, 255.0))
            or not np.allclose(model.jnt_range[joints[1]], driver_range)
        ):
            raise ValueError(f"{name}: gripper travel does not match pinned hand.xml")
        root = model.body(f"{prefix}/xarm_gripper_base_link").id
        return cls(
            actuator,
            model.jnt_qposadr[joints],
            model.jnt_dofadr[joints],
            np.array(pads),
            _subtree_bodies(model, root),
            model.actuator_ctrlrange[actuator].copy(),
        )


@dataclass(frozen=True)
class XArmCollisionContact:
    """JSON-friendly evidence for one collision contact in the assembled body."""

    body1: str
    body2: str
    geom1: str
    geom2: str
    distance_m: float
    position: tuple[float, float, float]

    def evidence(self) -> dict[str, object]:
        return {
            "body1": self.body1,
            "body2": self.body2,
            "geom1": self.geom1,
            "geom2": self.geom2,
            "distance_m": self.distance_m,
            "position": self.position,
        }


def xarm_collision_contacts(
    model: mj.MjModel,
    data: mj.MjData,
    arm: XArmIndices,
    gripper: XArmGripperIndices | None,
) -> tuple[XArmCollisionContact, ...]:
    """Return penetrating external contacts involving the commanded arm root.

    Contacts entirely inside the compliant xArm gripper are excluded: they are a
    normal consequence of closing the hand and must not reject flange tracking.
    """
    collisions = []
    for contact in data.contact:
        if contact.dist >= -1e-6:
            continue
        bodies = model.geom_bodyid[np.array((contact.geom1, contact.geom2))]
        if gripper is not None and all(body in gripper.bodies for body in bodies):
            continue
        roots = model.body_rootid[bodies]
        if not np.any(roots == arm.base):
            continue
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        body1 = model.geom_bodyid[geom1]
        body2 = model.geom_bodyid[geom2]
        collisions.append(
            XArmCollisionContact(
                model.body(body1).name if body1 else "world",
                model.body(body2).name if body2 else "world",
                model.geom(geom1).name,
                model.geom(geom2).name,
                float(contact.dist),
                (
                    float(contact.pos[0]),
                    float(contact.pos[1]),
                    float(contact.pos[2]),
                ),
            )
        )
    return tuple(collisions)


@dataclass(frozen=True)
class XArmTargetInspection:
    """Kinematic target prediction produced by the shared xArm body model."""

    outcome: str
    joint_positions: tuple[float, ...] = ()
    contacts: tuple[XArmCollisionContact, ...] = ()

    def evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = {"outcome": self.outcome}
        if self.joint_positions:
            evidence["joint_positions_rad"] = self.joint_positions
        if self.contacts:
            evidence["contacts"] = [contact.evidence() for contact in self.contacts]
            evidence["distance_convention"] = "negative_distance_is_penetration_m"
        return evidence


def inspect_xarm_target(
    model: mj.MjModel,
    source: mj.MjData,
    scratch: mj.MjData,
    arm: XArmIndices,
    gripper: XArmGripperIndices | None,
    target: Pose,
) -> XArmTargetInspection:
    """Predict one Cartesian target from ``source`` without mutating it."""
    if (
        dist(target.position, source.xpos[arm.base])
        > arm.reach_bound + XARM_POSITION_TOL_M
    ):
        return XArmTargetInspection("outside_chain_reach")
    # Only scratch data is touched until the full six-dimensional pose is feasible.
    if not solve_xarm_tcp_ik(model, source, scratch, arm, target):
        return XArmTargetInspection("ik_no_convergence")
    mj.mj_forward(model, scratch)
    # The compliant upstream gripper can legitimately close onto its own pads
    # or linkage. Never use those internal contacts to reject flange tracking.
    contacts = xarm_collision_contacts(model, scratch, arm, gripper)
    if contacts:
        return XArmTargetInspection(
            "ik_target_in_collision",
            tuple(float(v) for v in scratch.qpos[arm.qpos]),
            contacts,
        )
    return XArmTargetInspection(
        "clear", tuple(float(v) for v in scratch.qpos[arm.qpos])
    )


class XArmMirrorModel:
    """Kinematic mirror of the complete MJCF body, synchronized from joint feedback."""

    def __init__(
        self,
        arms: Sequence[Arm],
        asset_dir: Path | BodyAssets,
        *,
        head_rig: HeadCameraRig | None = None,
        camera_mounts: Sequence[CameraMount] = (),
        frame_model: str | None = None,
    ) -> None:
        if (
            not arms
            or any(not arm.id for arm in arms)
            or len({arm.id for arm in arms}) != len(arms)
        ):
            raise ValueError("Expected arms with distinct, nonempty IDs")
        if isinstance(asset_dir, BodyAssets):
            body_assets = asset_dir
        else:
            body_assets = resolve_body_assets(
                asset_dir,
                arms=arms,
                camera_mounts=camera_mounts,
                frame_model=frame_model,
                head_rig=head_rig,
            )
        self.body_assets = body_assets
        self.model = assemble_xarm_body(
            arms, body_assets, head_rig, camera_mounts, frame_model
        )
        self.data = mj.MjData(self.model)
        self._ik = mj.MjData(self.model)
        self.arms = {arm.id: XArmIndices.bind(self.model, arm.id) for arm in arms}
        self.grippers = {
            arm.id: XArmGripperIndices.bind(self.model, arm.id)
            for arm in arms
            if arm.gripper is not None
        }
        self._safety_geometry: _SafetyModelGeometry | None = None
        for arm in arms:
            binding = self.arms[arm.id]
            q = np.asarray(arm.initial_joints, dtype=float)
            if q.size == 0:
                continue
            if q.shape != (7,) or not np.all(
                (binding.limits[:, 0] <= q) & (q <= binding.limits[:, 1])
            ):
                raise ValueError(
                    f"{arm.id}: expected seven finite initial joints within model limits"
                )
            self.data.qpos[binding.qpos] = q
        mj.mj_forward(self.model, self.data)

    def synchronize(self, joint_positions: Mapping[str, Sequence[float]]) -> None:
        """Atomically replace the mirror configuration with complete arm feedback."""
        unknown = sorted(set(joint_positions) - set(self.arms))
        missing = sorted(set(self.arms) - set(joint_positions))
        if unknown or missing:
            raise ValueError(
                f"Mirror feedback does not match the body: missing={missing}, unknown={unknown}"
            )
        updated = self.data.qpos.copy()
        for arm_id, binding in self.arms.items():
            q = np.asarray(
                tuple(float(v) for v in joint_positions[arm_id]), dtype=float
            )
            if q.shape != (7,) or not np.all(np.isfinite(q)):
                raise ValueError(f"{arm_id}: expected seven finite feedback joints")
            lower, upper = binding.limits.T
            tolerance = 1e-9
            if np.any(q < lower - tolerance) or np.any(q > upper + tolerance):
                raise ValueError(f"{arm_id}: feedback joints outside model limits")
            updated[binding.qpos] = q
        self.data.qpos[:] = updated
        mj.mj_forward(self.model, self.data)

    def tcp_pose(self, target_id: str) -> Pose:
        """Return the mirrored TCP pose in the body root frame."""
        arm = self.arms[target_id]
        position = self.data.site_xpos[arm.tcp]
        quaternion = quaternion_xyzw_from_matrix(
            self.data.site_xmat[arm.tcp].reshape(3, 3)
        )
        return Pose(tuple(position), quaternion)

    def inspect_target(self, target_id: str, target: Pose) -> XArmTargetInspection:
        """Predict one Cartesian target without mutating the synchronized mirror."""
        return inspect_xarm_target(
            self.model,
            self.data,
            self._ik,
            self.arms[target_id],
            self.grippers.get(target_id),
            target,
        )
