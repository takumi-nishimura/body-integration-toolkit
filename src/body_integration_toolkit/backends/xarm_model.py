"""Shared MuJoCo xArm body model assembly, inverse kinematics and collision inspection.

The simulator integrates this model with physics. The real xArm backend uses the
same compiled MJCF as a kinematic mirror so both backends inspect targets against
identical collision geometry instead of maintaining two approximations.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import atan2, cos, dist, inf, isfinite, nextafter, radians, sin, sqrt
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial import ConvexHull, QhullError

from .mujoco_quaternion import quaternion_xyzw_from_matrix
from ..bodies.assets import BodyAssets, XmlAsset, resolve_body_assets
from ..bodies.hand import XARM_GRIPPER_DRIVER_TRAVEL_RAD, XARM_GRIPPER_MODEL
from ..bodies.head_camera import OVERVIEW_GROUP, HeadCameraRig
from ..body_safety import (
    XArmBatchInspection,
    XArmBatchTargetInspection,
    XArmSafetyConfig,
)
from ..contracts import Arm, CameraMount, Pose

# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)
XARM_STEP_NS = 2_000_000
XARM_POSITION_TOL_M = 2e-5
XARM_ANGLE_TOL_RAD = 1e-4
# Camera offsets along torso +Y, expressed as fractions of the stereo baseline.
HEAD_CAMERA_OFFSETS = {"head_left": 0.5, "head_right": -0.5, "head_center": 0.0}
XARM_GRIPPER_ENVELOPE_SAMPLES = 33
# Operational per-geom allowance used by bounded_at_snapshot. Two interacting
# gripper geoms can therefore move the certified wall outward by at most 1.5 mm
# (20 mm to 21.5 mm), rather than by the full travel envelope. The live backend
# validates the same allowance on a free-space rollout; if that validation is
# unavailable or fails, certification falls back to full_travel_envelope.
XARM_BOUNDED_GRIPPER_DISPLACEMENT_BUDGET_M = 7.5e-4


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
    return scene.compile()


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


# ---------------------------------------------------------------------------
# Batch safety geometry


def _collision_geom(model: mj.MjModel, geom: int) -> bool:
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


def _geom_name(model: mj.MjModel, geom: int) -> str:
    name = model.geom(geom).name
    if name:
        return name
    body = int(model.geom_bodyid[geom])
    return f"{model.body(body).name if body else 'world'}/geom{geom}"


@dataclass(frozen=True)
class _SafetyPair:
    geom1: int
    geom2: int
    arm1: str
    arm2: str | None
    kind: str


@dataclass(frozen=True)
class _PlanarSupport:
    """Exact O(log N) support function for a centrally symmetric 2D convex hull."""

    basis: tuple[tuple[float, float, float], tuple[float, float, float]]
    normal_angles: tuple[float, ...]
    pts_x: tuple[float, ...]
    pts_y: tuple[float, ...]
    slack_m: float

    def width_local(self, dx: float, dy: float, dz: float) -> float:
        b0, b1 = self.basis
        a = b0[0] * dx + b0[1] * dy + b0[2] * dz
        b = b1[0] * dx + b1[1] * dy + b1[2] * dz
        idx = bisect_left(self.normal_angles, atan2(b, a))
        return abs(self.pts_x[idx] * a + self.pts_y[idx] * b) + self.slack_m

    def world_basis(
        self, xmat_row: Sequence[float]
    ) -> tuple[float, float, float, float, float, float]:
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = xmat_row
        (b00, b01, b02), (b10, b11, b12) = self.basis
        return (
            r00 * b00 + r01 * b01 + r02 * b02,
            r10 * b00 + r11 * b01 + r12 * b02,
            r20 * b00 + r21 * b01 + r22 * b02,
            r00 * b10 + r01 * b11 + r02 * b12,
            r10 * b10 + r11 * b11 + r12 * b12,
            r20 * b10 + r21 * b11 + r22 * b12,
        )

    def width_world_basis(
        self,
        wb: tuple[float, float, float, float, float, float],
        dx: float,
        dy: float,
        dz: float,
    ) -> float:
        a = wb[0] * dx + wb[1] * dy + wb[2] * dz
        b = wb[3] * dx + wb[4] * dy + wb[5] * dz
        idx = bisect_left(self.normal_angles, atan2(b, a))
        return abs(self.pts_x[idx] * a + self.pts_y[idx] * b) + self.slack_m


def _build_planar_support(
    hull_2d: np.ndarray, basis: np.ndarray, slack_m: float
) -> _PlanarSupport | None:
    """Build an exact angular-bisect support table for a symmetric 2D convex hull."""
    if len(hull_2d) < 4:
        return None
    pts = np.asarray(hull_2d, dtype=float)
    nxt = np.roll(pts, -1, axis=0)
    signed_area = 0.5 * float(np.sum(pts[:, 0] * nxt[:, 1] - nxt[:, 0] * pts[:, 1]))
    if signed_area < 0.0:
        pts = pts[::-1]
        nxt = np.roll(pts, -1, axis=0)
    elif signed_area <= 1e-18:
        return None
    # Collapse consecutive near-duplicate vertices emitted by Qhull, folding any
    # collapsed edge length into slack so the support bound stays conservative.
    edge_lens = np.hypot(nxt[:, 0] - pts[:, 0], nxt[:, 1] - pts[:, 1])
    keep = edge_lens > 1e-14
    dedup_slack = 0.0
    if not np.all(keep):
        if int(np.sum(keep)) < 4:
            return None
        dedup_slack = float(np.sum(edge_lens[~keep]))
        pts = pts[keep]
        nxt = np.roll(pts, -1, axis=0)
    count = len(pts)
    if count < 4 or count % 2 != 0:
        return None
    half = count // 2
    if not np.allclose(pts[:half], -pts[half:], rtol=0.0, atol=1e-12):
        return None
    # Absolute support may come from the opposite vertex of a nearly symmetric hull.
    symmetry_slack = float(np.linalg.norm(pts[:half] + pts[half:], axis=1).max())
    edges = nxt - pts
    if np.any(np.hypot(edges[:, 0], edges[:, 1]) <= 1e-15):
        return None
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    angles = np.arctan2(normals[:, 1], normals[:, 0])
    start = int(np.argmin(angles))
    pts_rot = np.roll(pts, -start, axis=0)
    angles_rot = np.roll(angles, -start)
    if np.any(np.diff(angles_rot) < 0.0):
        return None
    b0 = (float(basis[0, 0]), float(basis[0, 1]), float(basis[0, 2]))
    b1 = (float(basis[1, 0]), float(basis[1, 1]), float(basis[1, 2]))
    pts_x = tuple(float(v) for v in pts_rot[:, 0]) + (float(pts_rot[0, 0]),)
    pts_y = tuple(float(v) for v in pts_rot[:, 1]) + (float(pts_rot[0, 1]),)
    return _PlanarSupport(
        basis=(b0, b1),
        normal_angles=tuple(float(v) for v in angles_rot),
        pts_x=pts_x,
        pts_y=pts_y,
        slack_m=float(slack_m + dedup_slack + symmetry_slack),
    )


@dataclass(frozen=True)
class _GripperEnvelope:
    trajectories: np.ndarray
    slack_m: float
    base_body: int
    scalar_bound_m: float
    hull_vectors: np.ndarray | None = None
    hull_slack_m: float | None = None
    planar_support: _PlanarSupport | None = None

    def width(self, direction_local: np.ndarray) -> float:
        if self.planar_support is not None:
            return self.planar_support.width_local(
                float(direction_local[0]),
                float(direction_local[1]),
                float(direction_local[2]),
            )
        if self.hull_vectors is not None:
            slack = self.slack_m if self.hull_slack_m is None else self.hull_slack_m
            if len(self.hull_vectors) == 0:
                return slack
            return float(np.abs(self.hull_vectors @ direction_local).max()) + slack
        projections = self.trajectories @ direction_local
        width = float(np.max(np.max(projections, axis=0) - np.min(projections, axis=0)))
        return width + self.slack_m


def _build_envelope_hull(
    trajectory: np.ndarray, slack: float
) -> tuple[np.ndarray | None, float | None, _PlanarSupport | None]:
    """Compute exact extreme vectors of pairwise per-vertex displacements.

    For any direction ``d``, ``max_v (max_s T[s,v].d - min_s T[s,v].d)`` equals
    ``max_{v, i>j} |(T[i,v] - T[j,v]).d|``, which is attained at the convex-hull
    vertices of the centrally symmetric difference set. When motion is lower-rank
    (e.g., a planar four-bar linkage), the out-of-subspace residual is added to
    ``slack`` so the reduced representation remains formally conservative.
    """
    sample_count = trajectory.shape[0]
    if sample_count < 2 or trajectory.shape[1] == 0:
        return np.empty((0, 3), dtype=float), slack, None
    centered = (trajectory - trajectory[0:1]).reshape(-1, 3)
    evals, evecs = np.linalg.eigh(centered.T @ centered)
    evals = np.maximum(evals[::-1], 0.0)
    vt = evecs[:, ::-1].T
    max_sval = sqrt(float(evals[0]))
    if max_sval <= 1e-12:
        return np.empty((0, 3), dtype=float), slack + 2.0 * max_sval, None
    tol = 1e-12 * max(max_sval, 1.0)
    rank = int(np.sum(np.sqrt(evals) > tol))
    idx_i, idx_j = np.triu_indices(sample_count, k=1)
    try:
        if rank == 1:
            proj1 = trajectory @ vt[0]
            span1 = float(np.max(proj1.max(axis=0) - proj1.min(axis=0)))
            diffs_orth = ((trajectory[idx_i] - trajectory[idx_j]) @ vt[1:].T).reshape(
                -1, 2
            )
            out_of_subspace = (
                float(np.linalg.norm(diffs_orth, axis=1).max())
                if len(diffs_orth)
                else 0.0
            )
            return (
                np.ascontiguousarray((span1 * vt[0])[None, :], dtype=float),
                slack + out_of_subspace,
                None,
            )
        if rank == 2:
            proj_plane = trajectory @ vt[:2].T
            diffs2 = (proj_plane[idx_i] - proj_plane[idx_j]).reshape(-1, 2)
            scale = np.maximum(np.max(np.abs(diffs2), axis=0), 1e-12)
            normed = diffs2 / scale
            x = normed[:, 0]
            y = normed[:, 1]
            d1 = x + y
            d2 = x - y
            seed_indices = [
                int(np.argmax(x)),
                int(np.argmin(x)),
                int(np.argmax(y)),
                int(np.argmin(y)),
                int(np.argmax(d1)),
                int(np.argmin(d1)),
                int(np.argmax(d2)),
                int(np.argmin(d2)),
            ]
            seed = np.vstack((normed[seed_indices], -normed[seed_indices]))
            seed_hull = ConvexHull(seed)
            # ConvexHull equations have unit outward normals: A @ p + b <= 0,
            # so any point strictly inside the inscribed circle is interior.
            inscribed = float(np.min(-seed_hull.equations[:, 2])) - 1e-12
            if inscribed > 0.0:
                keep = (x * x + y * y) >= inscribed * inscribed
                candidates = np.vstack(
                    (seed[seed_hull.vertices], normed[keep], -normed[keep])
                )
            else:
                candidates = np.vstack((normed, -normed))
            full_hull = ConvexHull(candidates)
            hull_2d = np.ascontiguousarray(
                candidates[full_hull.vertices] * scale, dtype=float
            )
            hull_vectors = np.ascontiguousarray(hull_2d @ vt[:2], dtype=float)
            proj_normal = trajectory @ vt[2]
            out_of_plane = float(
                np.max(proj_normal.max(axis=0) - proj_normal.min(axis=0))
            )
            total_slack = slack + out_of_plane
            planar = _build_planar_support(hull_2d, vt[:2], total_slack)
            return hull_vectors, total_slack, planar
        diffs3 = (trajectory[idx_i] - trajectory[idx_j]).reshape(-1, 3)
        sym3 = np.vstack((diffs3, -diffs3))
        full_hull = ConvexHull(sym3)
        return (
            np.ascontiguousarray(sym3[full_hull.vertices], dtype=float),
            slack,
            None,
        )
    except (QhullError, ValueError):
        # Degenerate trajectory falls back to exact projection over all samples.
        return None, None, None


def _descendant(model: mj.MjModel, body: int, root: int) -> bool:
    current = int(body)
    while current:
        if current == root:
            return True
        current = int(model.body_parentid[current])
    return False


def measured_gripper_bound_m(model: mj.MjModel, geom: int) -> float | None:
    """Twice the measured free-space surface displacement, rounded upward."""
    name = model.geom(geom).name
    body = model.body(model.geom_bodyid[geom]).name
    if name.endswith("_finger_pad_1"):
        return 9.74e-6
    if name.endswith("_finger_pad_2"):
        return 11.79e-6
    if body.endswith("_inner_knuckle"):
        return 1.91e-6
    if body.endswith("_outer_knuckle"):
        return 7.20e-6
    return None


def bounded_gripper_displacement_budget_m(model: mj.MjModel, geom: int) -> float | None:
    """Return the per-geom allowance shared by rollout validation and certificates.

    The measured micrometre-scale creep values identify the moving gripper geoms
    covered by the free-space measurements. They are far too small to represent
    ordinary rigid-body-induced finger motion during arm travel, so the bounded
    model uses a larger explicit operational allowance. This is sound because
    the backend must validate that same allowance on every candidate rollout;
    otherwise it does not use bounded_at_snapshot.
    """
    if measured_gripper_bound_m(model, geom) is None:
        return None
    return XARM_BOUNDED_GRIPPER_DISPLACEMENT_BUDGET_M


def _joint_lever_bound(model: mj.MjModel, joint: int, geom: int) -> float:
    joint_body = int(model.jnt_bodyid[joint])
    geom_body = int(model.geom_bodyid[geom])
    if geom_body != joint_body and not _descendant(model, geom_body, joint_body):
        return 0.0
    chain = []
    current = geom_body
    while current and current != joint_body:
        chain.append(current)
        current = int(model.body_parentid[current])
    if current != joint_body:
        return 0.0
    radius = float(np.linalg.norm(model.geom_pos[geom]) + model.geom_rbound[geom])
    radius += sum(float(np.linalg.norm(model.body_pos[body])) for body in chain)
    return radius


def _geom_local_points(model: mj.MjModel, geom: int) -> np.ndarray:
    if int(model.geom_type[geom]) == int(mj.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh])
        count = int(model.mesh_vertnum[mesh])
        vertices = np.asarray(model.mesh_vert[start : start + count], dtype=float)
        if len(vertices) > 128:
            try:
                vertices = vertices[ConvexHull(vertices).vertices]
            except Exception:  # noqa: BLE001, S110
                # A degenerate mesh is still bounded conservatively by all vertices.
                pass
        return np.asarray(vertices, dtype=float)
    center = np.asarray(model.geom_aabb[geom, :3], dtype=float)
    half = np.asarray(model.geom_aabb[geom, 3:], dtype=float)
    signs = np.array(np.meshgrid(*((-1.0, 1.0),) * 3)).T.reshape(-1, 3)
    return center + signs * half


class _SafetyModelGeometry:
    """Precomputed kinematic bounds, collision pairs and gripper envelopes."""

    def __init__(
        self,
        model: mj.MjModel,
        source: mj.MjData,
        arms: Mapping[str, XArmIndices],
        grippers: Mapping[str, XArmGripperIndices],
    ) -> None:
        self.arm_bodies = {
            arm_id: _subtree_bodies(model, binding.base)
            for arm_id, binding in arms.items()
        }
        self.geom_arms: dict[int, str] = {}
        arm_geoms: dict[str, list[int]] = {}
        for arm_id, bodies in self.arm_bodies.items():
            geoms = [
                geom
                for geom in range(model.ngeom)
                if int(model.geom_bodyid[geom]) in bodies
                and _collision_geom(model, geom)
            ]
            arm_geoms[arm_id] = geoms
            for geom in geoms:
                self.geom_arms[geom] = arm_id
        static_geoms = [
            geom
            for geom in range(model.ngeom)
            if geom not in self.geom_arms and _collision_geom(model, geom)
        ]

        self.coefficients: dict[str, np.ndarray] = {}
        for arm_id in arms:
            coefficients = np.zeros((model.ngeom, 7))
            joints = [model.joint(f"{arm_id}/joint{i}").id for i in range(1, 8)]
            for column, joint in enumerate(joints):
                for geom in arm_geoms[arm_id]:
                    coefficients[geom, column] = _joint_lever_bound(model, joint, geom)
            self.coefficients[arm_id] = coefficients

        self.pairs: list[_SafetyPair] = []
        for arm_id, geoms in arm_geoms.items():
            mobile = np.any(self.coefficients[arm_id] > 0.0, axis=1)
            for geom in geoms:
                if not mobile[geom]:
                    continue
                for static in static_geoms:
                    self.pairs.append(
                        _SafetyPair(geom, static, arm_id, None, "arm_environment")
                    )
        for index, first in enumerate(arms):
            for second in list(arms)[index + 1 :]:
                for geom1 in arm_geoms[first]:
                    for geom2 in arm_geoms[second]:
                        moving1 = np.any(self.coefficients[first][geom1] > 0.0)
                        moving2 = np.any(self.coefficients[second][geom2] > 0.0)
                        if moving1 or moving2:
                            self.pairs.append(
                                _SafetyPair(geom1, geom2, first, second, "arm_arm")
                            )

        self.geom_names: tuple[str, ...] = tuple(
            _geom_name(model, geom) for geom in range(model.ngeom)
        )
        self.arms_kinematically_independent: bool = (
            sum(len(bodies) for bodies in self.arm_bodies.values())
            == len(set().union(*self.arm_bodies.values()))
            if self.arm_bodies
            else True
        )
        self.geom_aabb_centers = np.ascontiguousarray(
            model.geom_aabb[:, :3], dtype=float
        )
        self.geom_aabb_halves = np.ascontiguousarray(
            model.geom_aabb[:, 3:], dtype=float
        )
        self.geom_aabb_tuples: tuple[
            tuple[float, float, float, float, float, float], ...
        ] = tuple(
            (
                float(model.geom_aabb[geom, 0]),
                float(model.geom_aabb[geom, 1]),
                float(model.geom_aabb[geom, 2]),
                float(model.geom_aabb[geom, 3]),
                float(model.geom_aabb[geom, 4]),
                float(model.geom_aabb[geom, 5]),
            )
            for geom in range(model.ngeom)
        )
        self.pair_geom1 = np.array([pair.geom1 for pair in self.pairs], dtype=int)
        self.pair_geom2 = np.array([pair.geom2 for pair in self.pairs], dtype=int)
        self.arm_order = tuple(arms)
        arm_positions = {arm_id: index for index, arm_id in enumerate(self.arm_order)}
        self.pair_arm1 = np.array(
            [arm_positions[pair.arm1] for pair in self.pairs], dtype=int
        )
        self.pair_arm2 = np.array(
            [
                -1 if pair.arm2 is None else arm_positions[pair.arm2]
                for pair in self.pairs
            ],
            dtype=int,
        )
        self.envelopes = self._build_gripper_envelopes(model, source, arms, grippers)
        self.pair_env1: tuple[_GripperEnvelope | None, ...] = tuple(
            self.envelopes.get(pair.geom1) for pair in self.pairs
        )
        self.pair_env2: tuple[_GripperEnvelope | None, ...] = tuple(
            self.envelopes.get(pair.geom2) for pair in self.pairs
        )
        self.pair_envelope_scalar = np.array(
            [
                (env1.scalar_bound_m if env1 is not None else 0.0)
                + (env2.scalar_bound_m if env2 is not None else 0.0)
                for env1, env2 in zip(self.pair_env1, self.pair_env2, strict=True)
            ],
            dtype=float,
        )
        self.pair_envelope_scalar_tuple: tuple[float, ...] = tuple(
            float(v) for v in self.pair_envelope_scalar
        )
        settled_budgets = {
            geom: bounded_gripper_displacement_budget_m(model, geom)
            or env.scalar_bound_m
            for geom, env in self.envelopes.items()
        }
        self.pair_settled_bounds = np.array(
            [
                settled_budgets.get(pair.geom1, 0.0)
                + settled_budgets.get(pair.geom2, 0.0)
                for pair in self.pairs
            ]
        )
        self.pair_settled_bounds_tuple: tuple[float, ...] = tuple(
            float(v) for v in self.pair_settled_bounds
        )
        env_items = list(self.envelopes.items())
        self._all_envelopes_planar: bool = bool(env_items) and all(
            env.planar_support is not None for _, env in env_items
        )
        env_to_slot = {geom: slot for slot, (geom, _) in enumerate(env_items)}
        self._pair_env_slot1 = np.array(
            [env_to_slot.get(pair.geom1, -1) for pair in self.pairs], dtype=int
        )
        self._pair_env_slot2 = np.array(
            [env_to_slot.get(pair.geom2, -1) for pair in self.pairs], dtype=int
        )
        self._env_base_bodies = np.array(
            [env.base_body for _, env in env_items], dtype=int
        )
        self._env_scalars = np.array(
            [env.scalar_bound_m for _, env in env_items], dtype=float
        )
        if env_items and all(env.hull_vectors is not None for _, env in env_items):
            max_verts = max(
                len(env.hull_vectors)
                for _, env in env_items
                if env.hull_vectors is not None
            )
            padded = np.zeros((len(env_items), max(max_verts, 1), 3), dtype=float)
            slacks = np.empty(len(env_items), dtype=float)
            for slot, (_, env) in enumerate(env_items):
                assert env.hull_vectors is not None
                if len(env.hull_vectors):
                    padded[slot, : len(env.hull_vectors)] = env.hull_vectors
                slacks[slot] = (
                    env.slack_m if env.hull_slack_m is None else env.hull_slack_m
                )
            self._env_hulls_padded: np.ndarray | None = padded
            self._env_slacks: np.ndarray | None = slacks
        else:
            self._env_hulls_padded = None
            self._env_slacks = None

    def _build_gripper_envelopes(
        self,
        model: mj.MjModel,
        source: mj.MjData,
        arms: Mapping[str, XArmIndices],
        grippers: Mapping[str, XArmGripperIndices],
    ) -> dict[int, _GripperEnvelope]:
        envelopes: dict[int, _GripperEnvelope] = {}
        if not grippers:
            return envelopes
        scratch = mj.MjData(model)
        sample_count = XARM_GRIPPER_ENVELOPE_SAMPLES
        samples = np.linspace(0.0, XARM_GRIPPER_DRIVER_TRAVEL_RAD, sample_count)
        step = float(samples[1] - samples[0])
        for arm_id, gripper in grippers.items():
            prefix = f"{arm_id}/gripper/"
            joint_names = (
                "left_driver_joint",
                "left_finger_joint",
                "left_inner_knuckle_joint",
                "right_driver_joint",
                "right_finger_joint",
                "right_inner_knuckle_joint",
            )
            joints = [model.joint(prefix + name).id for name in joint_names]
            qpos = model.jnt_qposadr[joints]
            root = model.body(f"{arm_id}/gripper/xarm_gripper_base_link").id
            moving = []
            for geom in range(model.ngeom):
                body = int(model.geom_bodyid[geom])
                if (
                    body in gripper.bodies
                    and body != root
                    and _collision_geom(model, geom)
                ):
                    moving.append(geom)
            local_points = {geom: _geom_local_points(model, geom) for geom in moving}
            trajectories = {
                geom: np.empty((sample_count, len(local_points[geom]), 3))
                for geom in moving
            }
            for sample_index, opening in enumerate(samples):
                scratch.qpos[:] = source.qpos
                scratch.qpos[qpos] = opening
                mj.mj_kinematics(model, scratch)
                base_position = scratch.xpos[root].copy()
                base_rotation = scratch.xmat[root].reshape(3, 3).copy()
                for geom, points in local_points.items():
                    rotation = scratch.geom_xmat[geom].reshape(3, 3)
                    world = scratch.geom_xpos[geom] + points @ rotation.T
                    trajectories[geom][sample_index] = (
                        world - base_position
                    ) @ base_rotation
            for geom, trajectory in trajectories.items():
                lever_sum = sum(
                    _joint_lever_bound(model, joint, geom) for joint in joints
                )
                slack = float(lever_sum * step + 1e-6)
                hull_vectors, hull_slack, planar_support = _build_envelope_hull(
                    trajectory, slack
                )
                if hull_vectors is not None and hull_slack is not None:
                    # Exact supremum of width(d) over all unit directions d:
                    # max_v |v.d| + hull_slack <= max_v ||v|| + hull_slack.
                    max_radius = (
                        float(np.linalg.norm(hull_vectors, axis=1).max())
                        if len(hull_vectors)
                        else 0.0
                    )
                    scalar_bound = max_radius + hull_slack
                else:
                    spans = []
                    for axis in np.eye(3):
                        projections = trajectory @ axis
                        spans.append(
                            float(
                                np.max(
                                    np.max(projections, axis=0)
                                    - np.min(projections, axis=0)
                                )
                            )
                            + slack
                        )
                    # Any oblique directional width is bounded by the Euclidean norm
                    # of the axis widths. Using only the largest axis would undercut
                    # the broadphase envelope for diagonal approach directions.
                    scalar_bound = float(np.linalg.norm(spans)) if spans else slack
                envelopes[geom] = _GripperEnvelope(
                    trajectory,
                    slack,
                    int(root),
                    scalar_bound,
                    hull_vectors=hull_vectors,
                    hull_slack_m=hull_slack,
                    planar_support=planar_support,
                )
        return envelopes

    @staticmethod
    def _envelope_width_for(
        data: mj.MjData, envelope: _GripperEnvelope | None, direction_world: np.ndarray
    ) -> float:
        if envelope is None:
            return 0.0
        ps = envelope.planar_support
        if ps is not None:
            dx = float(direction_world[0])
            dy = float(direction_world[1])
            dz = float(direction_world[2])
            norm = sqrt(dx * dx + dy * dy + dz * dz)
            if norm <= 1e-12:
                return envelope.scalar_bound_m
            inv = 1.0 / norm
            wb = ps.world_basis(data.xmat[envelope.base_body].tolist())
            return ps.width_world_basis(wb, dx * inv, dy * inv, dz * inv)
        rotation = data.xmat[envelope.base_body].reshape(3, 3)
        direction_local = rotation.T @ direction_world
        norm = sqrt(
            float(direction_local[0] * direction_local[0])
            + float(direction_local[1] * direction_local[1])
            + float(direction_local[2] * direction_local[2])
        )
        if norm <= 1e-12:
            return envelope.scalar_bound_m
        return envelope.width(direction_local / norm)

    def envelope_width(
        self, model: mj.MjModel, data: mj.MjData, geom: int, direction_world: np.ndarray
    ) -> float:
        return self._envelope_width_for(data, self.envelopes.get(geom), direction_world)

    def _side_envelope_widths(
        self,
        data: mj.MjData,
        slots: np.ndarray,
        directions_world: np.ndarray,
    ) -> np.ndarray:
        widths = np.zeros(len(slots), dtype=float)
        mask = slots >= 0
        if not np.any(mask):
            return widths
        assert self._env_hulls_padded is not None and self._env_slacks is not None
        ids = slots[mask]
        rots = data.xmat[self._env_base_bodies[ids]].reshape(-1, 3, 3)
        dirs_local = np.einsum("nji,nj->ni", rots, directions_world[mask])
        norms = np.sqrt(np.sum(dirs_local * dirs_local, axis=1))
        side_widths = self._env_scalars[ids].copy()
        valid = norms > 1e-12
        if np.any(valid):
            v_ids = ids[valid]
            unit_local = dirs_local[valid] / norms[valid, None]
            projections = np.einsum(
                "mhk,mk->mh", self._env_hulls_padded[v_ids], unit_local
            )
            side_widths[valid] = (
                np.abs(projections).max(axis=1) + self._env_slacks[v_ids]
            )
        widths[mask] = side_widths
        return widths

    def pair_envelope_widths(
        self,
        data: mj.MjData,
        pair_indices: np.ndarray,
        directions_world: np.ndarray,
    ) -> np.ndarray:
        """Compute directional envelope widths for a batch of candidate pairs."""
        count = len(pair_indices)
        if count == 0:
            return np.empty(0, dtype=float)
        if self._all_envelopes_planar:
            pair_env1 = self.pair_env1
            pair_env2 = self.pair_env2
            pairs = self.pairs
            xmat = data.xmat
            xmat_cache: dict[int, list[float]] = {}
            wb_cache: dict[int, tuple[float, float, float, float, float, float]] = {}
            widths = np.empty(count, dtype=float)
            dirs_list = directions_world.tolist()
            for idx, pair_index in enumerate(pair_indices.tolist()):
                dx, dy, dz = dirs_list[idx]
                norm = sqrt(dx * dx + dy * dy + dz * dz)
                pair = pairs[pair_index]
                total = 0.0
                for geom_id, env in (
                    (pair.geom1, pair_env1[pair_index]),
                    (pair.geom2, pair_env2[pair_index]),
                ):
                    if env is None:
                        continue
                    if norm <= 1e-12:
                        total += env.scalar_bound_m
                        continue
                    ps = env.planar_support
                    assert ps is not None
                    wb = wb_cache.get(geom_id)
                    if wb is None:
                        body_xmat = xmat_cache.get(env.base_body)
                        if body_xmat is None:
                            body_xmat = xmat[env.base_body].tolist()
                            xmat_cache[env.base_body] = body_xmat
                        wb = ps.world_basis(body_xmat)
                        wb_cache[geom_id] = wb
                    inv = 1.0 / norm
                    total += ps.width_world_basis(wb, dx * inv, dy * inv, dz * inv)
                widths[idx] = total
            return widths
        if self._env_hulls_padded is not None and self._env_slacks is not None:
            return self._side_envelope_widths(
                data, self._pair_env_slot1[pair_indices], directions_world
            ) + self._side_envelope_widths(
                data, self._pair_env_slot2[pair_indices], directions_world
            )
        widths = np.empty(count, dtype=float)
        for idx, pair_index in enumerate(pair_indices):
            direction = directions_world[idx]
            widths[idx] = self._envelope_width_for(
                data, self.pair_env1[int(pair_index)], direction
            ) + self._envelope_width_for(
                data, self.pair_env2[int(pair_index)], direction
            )
        return widths


_WORLD_AABB_EPSILON = float(np.finfo(float).eps)
_WORLD_AABB_SUBNORMAL = float(np.nextafter(0.0, 1.0))


def _addition_error_value(a: Any, b: Any, result: Any) -> Any:
    """Exact rounding error of one non-overflowing binary64 addition."""
    b_virtual = result - a
    a_virtual = result - b_virtual
    return (a - a_virtual) + (b - b_virtual)


def _world_aabb_axis_bounds_scalar(
    position: float,
    r0: float,
    r1: float,
    r2: float,
    center0: float,
    center1: float,
    center2: float,
    half0: float,
    half1: float,
    half2: float,
) -> tuple[float, float]:
    """Evaluate one outward-rounded world AABB axis without NumPy scalar overhead."""
    center_product0 = r0 * center0
    center_product1 = r1 * center1
    center_product2 = r2 * center2
    half_product0 = abs(r0) * half0
    half_product1 = abs(r1) * half1
    half_product2 = abs(r2) * half2

    center_first = position + center_product0
    center_second = center_product1 + center_product2
    world_center = center_first + center_second
    half_first = half_product0 + half_product1
    world_half = half_first + half_product2

    # A uniform magnitude bound is much cheaper than exact product classification
    # and TwoSum accumulation, while remaining a rigorous binary64 error bound for
    # finite non-overflowing inputs. Six multiplications, five inner additions, and
    # one final center +/- half operation each contribute at most unit roundoff
    # times a magnitude bounded by this scale; 32 eps is more than twice that
    # worst-case total. The subnormal term covers underflow in tiny products or
    # sums, including the few additional roundings involved in evaluating the pad.
    exact_operations = (
        (r0 == 0.0 or center0 == 0.0 or abs(r0) == 1.0 or abs(center0) == 1.0)
        and (r1 == 0.0 or center1 == 0.0 or abs(r1) == 1.0 or abs(center1) == 1.0)
        and (r2 == 0.0 or center2 == 0.0 or abs(r2) == 1.0 or abs(center2) == 1.0)
        and (r0 == 0.0 or half0 == 0.0 or abs(r0) == 1.0 or abs(half0) == 1.0)
        and (r1 == 0.0 or half1 == 0.0 or abs(r1) == 1.0 or abs(half1) == 1.0)
        and (r2 == 0.0 or half2 == 0.0 or abs(r2) == 1.0 or abs(half2) == 1.0)
        and _addition_error_value(position, center_product0, center_first) == 0.0
        and _addition_error_value(center_product1, center_product2, center_second)
        == 0.0
        and _addition_error_value(center_first, center_second, world_center) == 0.0
        and _addition_error_value(half_product0, half_product1, half_first) == 0.0
        and _addition_error_value(half_first, half_product2, world_half) == 0.0
    )
    lower_base = world_center - world_half
    upper_base = world_center + world_half
    exact_operations = exact_operations and (
        _addition_error_value(world_center, -world_half, lower_base) == 0.0
        and _addition_error_value(world_center, world_half, upper_base) == 0.0
    )
    if exact_operations:
        return lower_base, upper_base

    scale = (
        abs(position)
        + abs(center_product0)
        + abs(center_product1)
        + abs(center_product2)
        + abs(half_product0)
        + abs(half_product1)
        + abs(half_product2)
        + abs(world_center)
        + abs(world_half)
    )
    pad = 32.0 * (_WORLD_AABB_EPSILON * scale + _WORLD_AABB_SUBNORMAL)
    return nextafter(nextafter(lower_base, -inf) - pad, -inf), nextafter(
        nextafter(upper_base, inf) + pad, inf
    )


def _world_aabb_axis_bounds(
    position: Any,
    r0: Any,
    r1: Any,
    r2: Any,
    center0: Any,
    center1: Any,
    center2: Any,
    half0: Any,
    half1: Any,
    half2: Any,
) -> tuple[Any, Any]:
    """Return outwardly rounded world min/max for one AABB axis.

    The containment proof uses a uniform binary64 magnitude bound rather than a
    fixed spatial tolerance. The six products, five inner additions, and final
    center ± half operation each contribute at most unit roundoff times a
    magnitude bounded by the sum of the absolute operands and intermediate
    center/half magnitudes. Thirty-two machine epsilons is several times that
    worst-case total for finite non-overflowing inputs, and the minimum-
    subnormal term covers underflow as well as the roundings made while
    evaluating the pad itself. The final explicit nextafter steps make the
    rounding direction outward. This is looser than exact TwoSum accounting but
    remains rigorous, and at ordinary metre-scale robot coordinates the pad is
    only a few times 1e-15 m, over twelve orders of magnitude below the 20 mm
    safety margin.
    """
    if np.isscalar(position):
        return _world_aabb_axis_bounds_scalar(
            float(position),
            float(r0),
            float(r1),
            float(r2),
            float(center0),
            float(center1),
            float(center2),
            float(half0),
            float(half1),
            float(half2),
        )

    center_product0 = r0 * center0
    center_product1 = r1 * center1
    center_product2 = r2 * center2
    half_product0 = abs(r0) * half0
    half_product1 = abs(r1) * half1
    half_product2 = abs(r2) * half2

    center_first = position + center_product0
    center_second = center_product1 + center_product2
    world_center = center_first + center_second
    half_first = half_product0 + half_product1
    world_half = half_first + half_product2

    # Vector lanes use the same uniform magnitude bound as the scalar path. This
    # is deliberately looser than TwoSum accounting but still only adds a few
    # femtometres at metre-scale robot coordinates, far below any safety margin.
    lower_base = world_center - world_half
    upper_base = world_center + world_half

    scale = (
        abs(position)
        + abs(center_product0)
        + abs(center_product1)
        + abs(center_product2)
        + abs(half_product0)
        + abs(half_product1)
        + abs(half_product2)
        + abs(world_center)
        + abs(world_half)
    )
    pad = 32.0 * (_WORLD_AABB_EPSILON * scale + _WORLD_AABB_SUBNORMAL)
    lower = np.nextafter(np.nextafter(lower_base, -np.inf) - pad, -np.inf)
    upper = np.nextafter(np.nextafter(upper_base, np.inf) + pad, np.inf)

    # Axis-aligned structural lanes (notably static plane and frame proxies) are
    # common and can often be evaluated exactly. Recompute only those few lanes
    # through the scalar exactness test instead of paying vectorized TwoSum cost
    # for every rotated link lane.
    structural = (
        ((r0 == 0.0) | (abs(r0) == 1.0))
        & ((r1 == 0.0) | (abs(r1) == 1.0))
        & ((r2 == 0.0) | (abs(r2) == 1.0))
    )
    for lane in np.flatnonzero(structural).tolist():
        exact_lower, exact_upper = _world_aabb_axis_bounds_scalar(
            float(position[lane]),
            float(r0[lane]),
            float(r1[lane]),
            float(r2[lane]),
            float(center0[lane]),
            float(center1[lane]),
            float(center2[lane]),
            float(half0[lane]),
            float(half1[lane]),
            float(half2[lane]),
        )
        lower[lane] = exact_lower
        upper[lane] = exact_upper
    return lower, upper


def _world_aabbs(
    model: mj.MjModel,
    data: mj.MjData,
    centers: np.ndarray | None = None,
    halves: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    local_centers = model.geom_aabb[:, :3] if centers is None else centers
    local_halves = model.geom_aabb[:, 3:] if halves is None else halves
    rotations = data.geom_xmat.reshape(model.ngeom, 3, 3)
    positions = data.geom_xpos
    minimum = np.empty((model.ngeom, 3), dtype=float)
    maximum = np.empty((model.ngeom, 3), dtype=float)
    for axis in range(3):
        lower, upper = _world_aabb_axis_bounds(
            positions[:, axis],
            rotations[:, axis, 0],
            rotations[:, axis, 1],
            rotations[:, axis, 2],
            local_centers[:, 0],
            local_centers[:, 1],
            local_centers[:, 2],
            local_halves[:, 0],
            local_halves[:, 1],
            local_halves[:, 2],
        )
        minimum[:, axis] = lower
        maximum[:, axis] = upper
    return minimum, maximum


def _signed_aabb_distance_lower_bound(
    minimum1: Sequence[float],
    maximum1: Sequence[float],
    minimum2: Sequence[float],
    maximum2: Sequence[float],
) -> float:
    """Return a conservative signed-distance lower bound for geoms inside two AABBs.

    For disjoint boxes the usual box separation is a lower bound because the
    boxes are supersets of the geoms. A nonnegative box separation is not a
    valid lower bound once the boxes overlap and the exact geom distance may be
    a negative penetration depth. In that case, separating either containing
    box interval along any axis also separates the geoms. The shortest such
    axis escape therefore upper-bounds the possible penetration depth, and its
    negation is a valid (usually conservative) signed-distance lower bound.
    """
    separation_sq = 0.0
    overlapping = True
    shortest_escape = float("inf")
    for axis in range(3):
        lo1 = float(minimum1[axis])
        hi1 = float(maximum1[axis])
        lo2 = float(minimum2[axis])
        hi2 = float(maximum2[axis])
        gap1 = lo1 - hi2
        gap2 = lo2 - hi1
        positive_gap = max(gap1, gap2)
        if positive_gap > 0.0:
            overlapping = False
            separation_sq += positive_gap * positive_gap
        else:
            # Move box 1 positively by hi2-lo1 or negatively by hi1-lo2.
            # The smaller amount separates the containing intervals on this axis.
            shortest_escape = min(shortest_escape, hi2 - lo1, hi1 - lo2)
    if overlapping:
        return -shortest_escape
    return sqrt(separation_sq)


def _signed_aabb_distance_lower_bound_values(
    min1x: float,
    min1y: float,
    min1z: float,
    max1x: float,
    max1y: float,
    max1z: float,
    min2x: float,
    min2y: float,
    min2z: float,
    max2x: float,
    max2y: float,
    max2z: float,
) -> float:
    """Unrolled scalar form of ``_signed_aabb_distance_lower_bound``."""
    separation_sq = 0.0
    overlapping = True
    shortest_escape = float("inf")

    gap1 = min1x - max2x
    gap2 = min2x - max1x
    positive_gap = max(gap1, gap2)
    if positive_gap > 0.0:
        overlapping = False
        separation_sq += positive_gap * positive_gap
    else:
        shortest_escape = min(shortest_escape, max2x - min1x, max1x - min2x)

    gap1 = min1y - max2y
    gap2 = min2y - max1y
    positive_gap = max(gap1, gap2)
    if positive_gap > 0.0:
        overlapping = False
        separation_sq += positive_gap * positive_gap
    else:
        shortest_escape = min(shortest_escape, max2y - min1y, max1y - min2y)

    gap1 = min1z - max2z
    gap2 = min2z - max1z
    positive_gap = max(gap1, gap2)
    if positive_gap > 0.0:
        overlapping = False
        separation_sq += positive_gap * positive_gap
    else:
        shortest_escape = min(shortest_escape, max2z - min1z, max1z - min2z)

    if overlapping:
        return -shortest_escape
    return sqrt(separation_sq)


def _signed_aabb_distance_lower_bounds(
    minimum: np.ndarray,
    maximum: np.ndarray,
    geom1: np.ndarray,
    geom2: np.ndarray,
) -> np.ndarray:
    """Vectorized form of ``_signed_aabb_distance_lower_bound``."""
    mn1 = minimum[geom1]
    mx1 = maximum[geom1]
    mn2 = minimum[geom2]
    mx2 = maximum[geom2]
    axis_gaps = np.maximum(np.maximum(mn1 - mx2, mn2 - mx1), 0.0)
    separation = np.sqrt(np.sum(axis_gaps * axis_gaps, axis=1))
    overlap = np.all((mn1 <= mx2) & (mn2 <= mx1), axis=1)
    escape = np.min(np.minimum(mx2 - mn1, mx1 - mn2), axis=1)
    return np.where(overlap, -escape, separation)


@dataclass
class _SweepState:
    configuration_checks: int = 0
    distance_queries: int = 0
    worst_pair: dict[str, object] | None = None
    worst_certified_clearance: float = float("inf")


def _pair_evidence(
    model: mj.MjModel,
    pair: _SafetyPair,
    distance: float,
    envelope: float,
    displacement: float,
    parameters: dict[str, float],
    *,
    distance_source: str = "mujoco_geom_distance",
    geom_names: tuple[str, ...] | None = None,
) -> dict[str, object]:
    geom1_name = (
        geom_names[pair.geom1]
        if geom_names is not None
        else _geom_name(model, pair.geom1)
    )
    geom2_name = (
        geom_names[pair.geom2]
        if geom_names is not None
        else _geom_name(model, pair.geom2)
    )
    return {
        "kind": pair.kind,
        "arm1": pair.arm1,
        "arm2": pair.arm2,
        "geom1": geom1_name,
        "geom2": geom2_name,
        "distance_m": float(distance),
        "distance_source": distance_source,
        "gripper_envelope_m": float(envelope),
        "displacement_bound_m": float(displacement),
        "certified_clearance_m": float(distance - envelope - displacement),
        "cell_center_parameters": parameters,
    }


def prepare_safety_geometry(mirror) -> _SafetyModelGeometry:
    """Build reusable geometry once per compiled mirror, without inspecting a command."""
    if mirror._safety_geometry is None:
        mirror._safety_geometry = _SafetyModelGeometry(
            mirror.model, mirror.data, mirror.arms, mirror.grippers
        )
    return mirror._safety_geometry


_WORKSPACE_ESCAPE_TOLERANCE_M = 1e-12
_WORKSPACE_PATH_MAX_DEPTH = 8
# Each mixed second derivative of the revolute chain has at most two unit
# cross-product terms acting on a moment arm no longer than the chain reach;
# diagonal derivatives have one. The factor therefore conservatively covers
# the ordered-pair expansion and floating-point evaluation.
_WORKSPACE_PATH_ACCELERATION_MARGIN = 2.0
_WORKSPACE_PATH_ENDPOINT_ROUNDOFF_M = 1e-15


def _axis_violation_amounts(
    bounds, position: tuple[float, float, float]
) -> tuple[tuple[float, float], ...]:
    """Return positive lower/upper violation amounts for each axis."""
    amounts = []
    for value, lower, upper in zip(
        position, bounds.minimum, bounds.maximum, strict=True
    ):
        value = float(value)
        amounts.append((max(0.0, lower - value), max(0.0, value - upper)))
    return tuple(amounts)


def _outside_distance(amounts: tuple[tuple[float, float], ...]) -> float:
    return sqrt(sum(amount * amount for axis in amounts for amount in axis))


def _workspace_non_worsening(
    bounds,
    current_position: tuple[float, float, float],
    target_position: tuple[float, float, float],
) -> tuple[bool, dict[str, object]]:
    """Evaluate the workspace-violation escape gate for one endpoint.

    The escape is intentionally stricter than a smaller aggregate distance alone:
    no lower/upper axis violation may increase, and the Euclidean outside distance
    must strictly decrease. A retreat cannot therefore trade one violated face for
    a newly violated face. The endpoint may either remain outside or re-enter the
    workspace; the joint-linear path certificate decides which motions are safe.
    """
    current_amounts = _axis_violation_amounts(bounds, current_position)
    target_amounts = _axis_violation_amounts(bounds, target_position)
    current_distance = _outside_distance(current_amounts)
    target_distance = _outside_distance(target_amounts)
    componentwise_not_worse = all(
        target_side <= current_side + _WORKSPACE_ESCAPE_TOLERANCE_M
        for current_axis, target_axis in zip(
            current_amounts, target_amounts, strict=True
        )
        for current_side, target_side in zip(current_axis, target_axis, strict=True)
    )
    reduction = current_distance - target_distance
    allowed = (
        current_distance > 0.0
        and componentwise_not_worse
        and reduction > _WORKSPACE_ESCAPE_TOLERANCE_M
    )
    evidence: dict[str, object] = {
        "kind": "non_worsening",
        "metric": "componentwise_axis_violation_and_euclidean_outside_distance",
        "current_outside_distance_m": current_distance,
        "target_outside_distance_m": target_distance,
        "target_inside_bounds": target_distance == 0.0,
        "reduction_m": reduction,
        "componentwise_not_worse": componentwise_not_worse,
        "tolerance_m": _WORKSPACE_ESCAPE_TOLERANCE_M,
        "allowed": allowed,
    }
    return allowed, evidence


def _workspace_margin_budget(start_margin: float, end_margin: float) -> float:
    """Return the interpolation-error budget implied by two endpoint margins."""
    start = max(0.0, float(start_margin))
    end = max(0.0, float(end_margin))
    return (sqrt(start) + sqrt(end)) ** 2


@dataclass
class _XArmBatchContext:
    """Validated target kinematics shared by one nested certification session."""

    safety_config: XArmSafetyConfig
    geometry_checked: _SafetyModelGeometry
    solutions: dict[str, tuple[float, ...]]
    target_details: dict[str, dict[str, object]]
    initial: dict[str, np.ndarray]
    final: dict[str, np.ndarray]
    deltas: dict[str, np.ndarray]
    moving: list[str]


@dataclass(frozen=True)
class _SweepScanRecord:
    """Deterministic result of one adaptive-cell scan inside one session."""

    status: str
    uncertain_indices: np.ndarray
    uncertain_ev: dict[str, object] | None
    safe_worst: float
    safe_pair: dict[str, object] | None
    violation_ev: dict[str, object] | None
    unsupported: str | None
    stationary_worst: float
    stationary_pair: dict[str, object] | None
    stationary_certified: bool


class XArmBatchCertificationSession:
    """Nested joint-prefix certification scoped to one mirror snapshot and target set.

    The session is internal batch geometry machinery: callers must create a new
    instance for each dispatch batch. Its caches are keyed in the global joint-path
    coordinate, so prefix bisection reuses only configurations on the same
    q0-to-q1 interpolation and never shares narrowphase results across targets.
    """

    def __init__(
        self,
        mirror: XArmMirrorModel,
        targets: Mapping[str, Pose],
        safety_config: XArmSafetyConfig | None,
        *,
        ik_seeds: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self._ik_seeds = dict(ik_seeds or {})
        self.mirror = mirror
        self.targets = dict(targets)
        self.safety_config = safety_config
        self._snapshot_qpos = mirror.data.qpos.copy()
        self._context: _XArmBatchContext | None = None
        self._preparation_rejection: XArmBatchInspection | None = None
        self._exact_pair_cache: dict[
            tuple[int, float, float | None], tuple[float, float]
        ] = {}
        self._geom_aabb_cache: dict[
            tuple[int, float | None], tuple[float, float, float, float, float, float]
        ] = {}
        self._env_world_basis_cache: dict[
            tuple[int, float | None], tuple[float, float, float, float, float, float]
        ] = {}
        self._arm_qpos_cache: dict[str, dict[float, np.ndarray]] = {}
        self._broadphase_pair_cache: dict[
            tuple[int, float | None, float | None, bool], tuple[float, float]
        ] = {}
        self._scan_cache: dict[tuple[object, ...], _SweepScanRecord] = {}
        self._prefix_tcp_pose_cache: dict[float, dict[str, Pose]] = {}
        self._prefix_tcp_data: mj.MjData | None = None
        self.total_configuration_checks = 0
        self.total_distance_queries = 0
        self.scan_cache_hits = 0
        self.workspace_path_endpoint_fk_evaluations = 0
        self.workspace_path_interval_evaluations = 0

    def _batch(
        self,
        status: str,
        reason: str,
        evidence: dict[str, object],
        arm_reasons: dict[str, str] | None = None,
        solutions: dict[str, tuple[float, ...]] | None = None,
        arm_evidence: dict[str, dict[str, object]] | None = None,
    ) -> XArmBatchInspection:
        reasons = arm_reasons or {}
        joints = solutions or {}
        details = arm_evidence or {}
        return XArmBatchInspection(
            status,
            reason,
            evidence,
            {
                arm_id: XArmBatchTargetInspection(
                    joints.get(arm_id, ()),
                    reasons.get(arm_id, ""),
                    details.get(arm_id, {}),
                )
                for arm_id in self.targets
            },
        )

    def _set_preparation_rejection(
        self,
        reason: str,
        evidence: dict[str, object],
        arm_reasons: dict[str, str] | None = None,
        solutions: dict[str, tuple[float, ...]] | None = None,
        arm_evidence: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self._preparation_rejection = self._batch(
            "reject", reason, evidence, arm_reasons, solutions, arm_evidence
        )

    def _prepare(self) -> None:
        """Validate targets and solve the fixed full-target joint endpoint once."""
        if self._context is not None or self._preparation_rejection is not None:
            return
        mirror = self.mirror
        targets = self.targets
        safety_config = self.safety_config
        if not isinstance(safety_config, XArmSafetyConfig):
            self._set_preparation_rejection(
                "safety_config_invalid",
                {"stage": "configuration", "fail_closed": True},
                {arm_id: "safety_config_invalid" for arm_id in targets},
            )
            return
        unknown = sorted(set(targets) - set(mirror.arms))
        if unknown or not targets:
            self._set_preparation_rejection(
                "invalid_target_set",
                {"stage": "targets", "unknown_targets": unknown, "fail_closed": True},
                {arm_id: "invalid_target_set" for arm_id in targets},
            )
            return
        missing_bounds = sorted(set(mirror.arms) - set(safety_config.tcp_bounds_m))
        extra_bounds = sorted(set(safety_config.tcp_bounds_m) - set(mirror.arms))
        if missing_bounds or extra_bounds:
            self._set_preparation_rejection(
                "safety_config_incomplete",
                {
                    "stage": "configuration",
                    "missing_tcp_bounds": missing_bounds,
                    "extra_tcp_bounds": extra_bounds,
                    "fail_closed": True,
                },
                {arm_id: "safety_config_incomplete" for arm_id in targets},
            )
            return
        if safety_config.gripper_motion_model == "unmodeled":
            self._set_preparation_rejection(
                "unmodeled_gripper_motion",
                {
                    "stage": "gripper_motion",
                    "gripper_motion_model": safety_config.gripper_motion_model,
                    "fail_closed": True,
                },
                {arm_id: "unmodeled_gripper_motion" for arm_id in targets},
            )
            return

        source = mirror.data
        bounds_details: dict[str, dict[str, object]] = {}
        violating = []
        for arm_id, target in targets.items():
            bounds = safety_config.tcp_bounds_m[arm_id]
            violations = bounds.violations(target.position)
            escape_evidence = None
            escape_allowed = False
            current_violations = []
            if violations:
                binding = mirror.arms[arm_id]
                site_position = source.site_xpos[binding.tcp]
                current_position = (
                    float(site_position[0]),
                    float(site_position[1]),
                    float(site_position[2]),
                )
                current_violations = bounds.violations(current_position)
                escape_allowed, escape_evidence = _workspace_non_worsening(
                    bounds, current_position, target.position
                )
            tcp_bounds = {
                **bounds.evidence(),
                "inside": not violations,
                "violations": violations,
                "current_violations": current_violations,
                "frame": "body_root",
                "unit": "m",
            }
            if escape_evidence is not None:
                tcp_bounds["workspace_escape"] = escape_evidence
            bounds_details[arm_id] = {"tcp_bounds": tcp_bounds}
            if violations and not escape_allowed:
                violating.append(arm_id)
        if violating:
            self._set_preparation_rejection(
                "tcp_outside_workspace_bounds",
                {
                    "stage": "cheap_tcp_bounds",
                    "violating_arms": violating,
                    "collision_model": "not_evaluated_after_cheap_reject",
                },
                {
                    arm_id: "tcp_outside_workspace_bounds"
                    if arm_id in violating
                    else "batch_not_evaluated_after_bounds_reject"
                    for arm_id in targets
                },
                arm_evidence=bounds_details,
            )
            return

        model = mirror.model
        source = mirror.data
        scratch = mirror._ik
        solutions: dict[str, tuple[float, ...]] = {}
        target_details: dict[str, dict[str, object]] = {
            arm_id: dict(details) for arm_id, details in bounds_details.items()
        }
        ik_failures = []
        for arm_id, target in targets.items():
            binding = mirror.arms[arm_id]
            current_tcp = Pose(
                tuple(source.site_xpos[binding.tcp]),
                quaternion_xyzw_from_matrix(
                    source.site_xmat[binding.tcp].reshape(3, 3)
                ),
            )
            if target == current_tcp:
                # The current joint vector is an exact endpoint for an unchanged TCP
                # command. Choosing it avoids solver null-space drift on zero motion.
                solved = True
                scratch.qpos[binding.qpos] = source.qpos[binding.qpos]
            else:
                solved = solve_xarm_tcp_ik(
                    model,
                    source,
                    scratch,
                    binding,
                    target,
                    initial_joints=self._ik_seeds.get(arm_id),
                )
            target_details[arm_id]["ik"] = {"converged": solved}
            if solved:
                solutions[arm_id] = tuple(float(v) for v in scratch.qpos[binding.qpos])
            else:
                ik_failures.append(arm_id)
        if ik_failures:
            self._set_preparation_rejection(
                "ik_no_convergence",
                {"stage": "inverse_kinematics", "failed_arms": ik_failures},
                {
                    arm_id: "ik_no_convergence"
                    if arm_id in ik_failures
                    else "batch_rejected_by_other_arm"
                    for arm_id in targets
                },
                solutions,
                target_details,
            )
            return

        geometry_checked = prepare_safety_geometry(mirror)
        initial: dict[str, np.ndarray] = {
            arm_id: source.qpos[binding.qpos].astype(float).copy()
            for arm_id, binding in mirror.arms.items()
        }
        final: dict[str, np.ndarray] = {
            arm_id: initial[arm_id].copy() for arm_id in mirror.arms
        }
        for arm_id, joints in solutions.items():
            final[arm_id] = np.asarray(joints, dtype=float)
        deltas = {arm_id: final[arm_id] - initial[arm_id] for arm_id in mirror.arms}
        moving = [
            arm_id
            for arm_id in targets
            if float(np.max(np.abs(deltas[arm_id]))) > 1e-12
        ]
        self._context = _XArmBatchContext(
            safety_config,
            geometry_checked,
            solutions,
            target_details,
            initial,
            final,
            deltas,
            moving,
        )
        for arm_id in moving:
            self._arm_qpos_cache.setdefault(arm_id, {})[0.0] = initial[arm_id]

    def _snapshot_rejection(self) -> XArmBatchInspection:
        return self._batch(
            "reject",
            "certification_snapshot_invalid",
            {
                "stage": "certification_session",
                "fail_closed": True,
                "detail": "mirror qpos changed after the certification session opened",
            },
            {arm_id: "certification_snapshot_invalid" for arm_id in self.targets},
        )

    def _snapshot_valid(self) -> bool:
        return bool(np.array_equal(self.mirror.data.qpos, self._snapshot_qpos))

    def inspect_prefix(
        self,
        fraction: float = 1.0,
        *,
        clearance_margin_override_m: float | None = None,
    ) -> XArmBatchInspection:
        """Certify the nested joint-linear prefix ``q0 + fraction * (q1 - q0)``."""
        fraction = float(fraction)
        if not isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("prefix fraction must be finite and inside [0, 1]")
        if not self._snapshot_valid():
            return self._snapshot_rejection()
        self._prepare()
        if self._preparation_rejection is not None:
            return self._preparation_rejection
        if self._context is None:
            return self._batch(
                "reject",
                "batch_geometry_invalid",
                {"stage": "certification_session", "fail_closed": True},
                {arm_id: "batch_geometry_invalid" for arm_id in self.targets},
            )
        endpoint_rejection = self._endpoint_bounds_rejection(fraction)
        if endpoint_rejection is not None:
            return endpoint_rejection
        return self._sweep(
            fraction, clearance_margin_override_m=clearance_margin_override_m
        )

    def inspect_zero_motion(self) -> XArmBatchInspection:
        """Inspect the exact shared start configuration without sweeping a volume."""
        return self.inspect_prefix(0.0)

    def search_joint_prefix(
        self,
        *,
        iterations: int,
        clearance_margin_override_m: float | None = None,
    ) -> tuple[float, XArmBatchInspection | None]:
        """Bisect the largest certifiable nested joint-linear prefix."""
        low, high = 0.0, 1.0
        fraction = 0.0
        certified = None
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            candidate = self.inspect_prefix(
                mid, clearance_margin_override_m=clearance_margin_override_m
            )
            if (
                candidate.status == "clear"
                and not candidate.reason
                and not any(entry.reason for entry in candidate.arms.values())
            ):
                fraction = mid
                certified = candidate
                low = mid
            else:
                high = mid
        return fraction, certified

    def joint_positions_at_fraction(
        self, fraction: float
    ) -> dict[str, tuple[float, ...]]:
        """Return the joint-linearly scaled endpoint for every requested arm."""
        context = self._context
        if context is None:
            return {}
        fraction = float(fraction)
        if fraction == 1.0:
            return {
                arm_id: tuple(float(v) for v in context.final[arm_id])
                for arm_id in self.targets
            }
        return {
            arm_id: tuple(
                float(v)
                for v in (context.initial[arm_id] + fraction * context.deltas[arm_id])
            )
            for arm_id in self.targets
        }

    def tcp_poses_at_fraction(self, fraction: float) -> dict[str, Pose]:
        """Forward-kinematics the scaled endpoint in a private data copy."""
        context = self._context
        if context is None:
            return {}
        fraction = float(fraction)
        cached = self._prefix_tcp_pose_cache.get(fraction)
        if cached is not None:
            return cached
        if self._prefix_tcp_data is None:
            self._prefix_tcp_data = mj.MjData(self.mirror.model)
        data = self._prefix_tcp_data
        data.qpos[:] = self._snapshot_qpos
        joints = self.joint_positions_at_fraction(fraction)
        for arm_id, values in joints.items():
            data.qpos[self.mirror.arms[arm_id].qpos] = values
        mj.mj_kinematics(self.mirror.model, data)
        poses = {}
        for arm_id in joints:
            binding = self.mirror.arms[arm_id]
            quaternion = quaternion_xyzw_from_matrix(
                data.site_xmat[binding.tcp].reshape(3, 3)
            )
            px, py, pz = (float(v) for v in data.site_xpos[binding.tcp])
            poses[arm_id] = Pose((px, py, pz), quaternion)
        self._prefix_tcp_pose_cache[fraction] = poses
        return poses

    def _workspace_path_certificate(
        self,
        arm_id: str,
        fraction: float,
        bounds,
        current_position: tuple[float, float, float],
    ) -> dict[str, object]:
        """Certify non-worsening workspace violation along one joint-linear prefix.

        The certificate uses exact forward kinematics at adaptive interval endpoints.
        Within an interval it compares the linearly interpolated endpoint margins
        with a conservative second-derivative bound for the TCP path. Subdivision
        is fail-closed: an unresolved interval rejects the candidate rather than
        treating endpoint improvement as proof of path improvement.
        """
        context = self._context
        if context is None:
            raise RuntimeError("certification session was not prepared")
        binding = self.mirror.arms[arm_id]
        current_amounts = _axis_violation_amounts(bounds, current_position)
        lower = tuple(
            lo - amounts[0] - _WORKSPACE_ESCAPE_TOLERANCE_M
            for lo, amounts in zip(bounds.minimum, current_amounts, strict=True)
        )
        upper = tuple(
            hi + amounts[1] + _WORKSPACE_ESCAPE_TOLERANCE_M
            for hi, amounts in zip(bounds.maximum, current_amounts, strict=True)
        )
        delta = context.deltas[arm_id]
        angular_sum = float(np.sum(np.abs(delta)))
        base_evidence: dict[str, object] = {
            "kind": "joint_linear_path_non_worsening",
            "method": "adaptive_endpoint_fk_with_second_derivative_bound",
            "allowed_box_minimum_m": [float(v) for v in lower],
            "allowed_box_maximum_m": [float(v) for v in upper],
            "prefix_fraction": float(fraction),
            "max_depth": _WORKSPACE_PATH_MAX_DEPTH,
        }
        if fraction == 0.0 or angular_sum <= 1e-15:
            return {
                **base_evidence,
                "status": "clear",
                "stationary": True,
                "configuration_checks": 0,
                "certified_intervals": 0,
                "max_depth_reached": 0,
            }

        acceleration_bound = (
            _WORKSPACE_PATH_ACCELERATION_MARGIN
            * float(binding.reach_bound)
            * angular_sum
            * angular_sum
        )
        interval_evaluations = 0
        endpoint_fk_evaluations = 0
        certified_intervals = 0
        max_depth_reached = 0

        def position_at(value: float) -> tuple[float, float, float]:
            nonlocal endpoint_fk_evaluations
            endpoint_fk_evaluations += 1
            return self.tcp_poses_at_fraction(float(value))[arm_id].position

        def endpoint_violation(
            value: float, position: tuple[float, float, float]
        ) -> dict[str, object] | None:
            lower_excess = [
                max(0.0, lo - float(p)) for lo, p in zip(lower, position, strict=True)
            ]
            upper_excess = [
                max(0.0, float(p) - hi) for p, hi in zip(position, upper, strict=True)
            ]
            if (
                max(lower_excess) <= _WORKSPACE_PATH_ENDPOINT_ROUNDOFF_M
                and max(upper_excess) <= _WORKSPACE_PATH_ENDPOINT_ROUNDOFF_M
            ):
                return None
            return {
                "fraction": float(value),
                "position_m": [float(v) for v in position],
                "lower_violation_m": [float(v) for v in lower_excess],
                "upper_violation_m": [float(v) for v in upper_excess],
            }

        def certify_interval(
            start: float,
            end: float,
            start_position: tuple[float, float, float],
            end_position: tuple[float, float, float],
            depth: int,
        ) -> dict[str, object]:
            nonlocal interval_evaluations, certified_intervals, max_depth_reached
            interval_evaluations += 1
            max_depth_reached = max(max_depth_reached, depth)
            for value, position in ((start, start_position), (end, end_position)):
                violation = endpoint_violation(value, position)
                if violation is not None:
                    return {"status": "violation", "violation": violation}

            width = end - start
            error_coefficient = 0.5 * acceleration_bound * width * width
            uncertain_constraints = []
            for axis in range(3):
                lower_start = start_position[axis] - lower[axis]
                lower_end = end_position[axis] - lower[axis]
                upper_start = upper[axis] - start_position[axis]
                upper_end = upper[axis] - end_position[axis]
                for side, margins in (
                    ("minimum", (lower_start, lower_end)),
                    ("maximum", (upper_start, upper_end)),
                ):
                    budget = _workspace_margin_budget(*margins)
                    if error_coefficient > budget:
                        uncertain_constraints.append(
                            {
                                "axis": ("x", "y", "z")[axis],
                                "limit": side,
                                "start_margin_m": float(margins[0]),
                                "end_margin_m": float(margins[1]),
                                "margin_budget_m": float(budget),
                                "error_coefficient_m": float(error_coefficient),
                            }
                        )
            if not uncertain_constraints:
                certified_intervals += 1
                return {"status": "clear"}
            if depth >= _WORKSPACE_PATH_MAX_DEPTH:
                return {
                    "status": "uncertain",
                    "uncertain_interval": [float(start), float(end)],
                    "uncertain_constraints": uncertain_constraints,
                }

            middle = 0.5 * (start + end)
            middle_position = position_at(middle)
            first = certify_interval(
                start, middle, start_position, middle_position, depth + 1
            )
            if first["status"] != "clear":
                return first
            return certify_interval(
                middle, end, middle_position, end_position, depth + 1
            )

        start_position = position_at(0.0)
        end_position = position_at(fraction)
        result = certify_interval(0.0, float(fraction), start_position, end_position, 0)
        self.workspace_path_endpoint_fk_evaluations += endpoint_fk_evaluations
        self.workspace_path_interval_evaluations += interval_evaluations
        return {
            **base_evidence,
            **result,
            "stationary": False,
            "acceleration_bound_m_per_fraction2": float(acceleration_bound),
            "acceleration_margin_factor": _WORKSPACE_PATH_ACCELERATION_MARGIN,
            "configuration_checks": endpoint_fk_evaluations,
            "interval_evaluations": interval_evaluations,
            "certified_intervals": certified_intervals,
            "max_depth_reached": max_depth_reached,
        }

    def _endpoint_bounds_rejection(self, fraction: float) -> XArmBatchInspection | None:
        """Validate the actual FK endpoint of a nonzero joint-space prefix."""
        context = self._context
        if context is None or fraction == 0.0:
            return None
        poses = self.tcp_poses_at_fraction(fraction)
        if set(poses) != set(self.targets):
            return self._batch(
                "reject",
                "batch_geometry_invalid",
                {
                    "stage": "prefix_endpoint_forward_kinematics",
                    "prefix_fraction": float(fraction),
                    "fail_closed": True,
                },
                {arm_id: "batch_geometry_invalid" for arm_id in self.targets},
            )
        violating = []
        arm_details: dict[str, dict[str, object]] = {}
        positions: dict[str, tuple[float, float, float]] = {}
        for arm_id in self.targets:
            bounds = context.safety_config.tcp_bounds_m[arm_id]
            position = poses[arm_id].position
            violations = bounds.violations(position)
            positions[arm_id] = position
            binding = self.mirror.arms[arm_id]
            site_position = self.mirror.data.site_xpos[binding.tcp]
            current_position = (
                float(site_position[0]),
                float(site_position[1]),
                float(site_position[2]),
            )
            current_outside = (
                _outside_distance(_axis_violation_amounts(bounds, current_position))
                > 0.0
            )
            escape_evidence = None
            escape_allowed = False
            if violations or current_outside:
                escape_allowed, escape_evidence = _workspace_non_worsening(
                    bounds, current_position, position
                )
                if escape_allowed:
                    path = self._workspace_path_certificate(
                        arm_id, fraction, bounds, current_position
                    )
                    escape_evidence["path"] = path
                    escape_allowed = path["status"] == "clear"
                    escape_evidence["allowed"] = escape_allowed
            tcp_bounds = {
                **bounds.evidence(),
                "inside": not violations,
                "violations": violations,
                "current_violations": bounds.violations(current_position),
                "frame": "body_root",
                "unit": "m",
                "evaluated_at": "fk_prefix_endpoint",
                "prefix_fraction": float(fraction),
            }
            if escape_evidence is not None:
                tcp_bounds["workspace_escape"] = escape_evidence
            arm_details[arm_id] = {"tcp_bounds": tcp_bounds}
            if (violations or current_outside) and not escape_allowed:
                violating.append(arm_id)
        if not violating:
            for arm_id, details in arm_details.items():
                context.target_details[arm_id].update(details)
            return None
        return self._batch(
            "reject",
            "tcp_outside_workspace_bounds",
            {
                "stage": "fk_prefix_endpoint_tcp_bounds",
                "prefix_fraction": float(fraction),
                "violating_arms": violating,
                "endpoint_positions_m": positions,
                "fail_closed": True,
            },
            {
                arm_id: "tcp_outside_workspace_bounds"
                if arm_id in violating
                else "batch_rejected_by_other_arm"
                for arm_id in self.targets
            },
            self.joint_positions_at_fraction(fraction),
            arm_details,
        )

    def has_joint_endpoints(self) -> bool:
        """Return whether every requested arm has a certified full-target IK endpoint."""
        context = self._context
        return context is not None and all(
            len(context.solutions.get(arm_id, ())) == 7 for arm_id in self.targets
        )

    def workload(self) -> dict[str, int]:
        """Return actual certification work performed inside this nested session."""
        workload = {
            "configuration_checks": self.total_configuration_checks,
            "distance_queries": self.total_distance_queries,
            "scan_cache_hits": self.scan_cache_hits,
        }
        if self.workspace_path_endpoint_fk_evaluations:
            workload["workspace_path_endpoint_fk_evaluations"] = (
                self.workspace_path_endpoint_fk_evaluations
            )
            workload["workspace_path_interval_evaluations"] = (
                self.workspace_path_interval_evaluations
            )
        return workload

    def _sweep(
        self,
        prefix_fraction: float,
        *,
        clearance_margin_override_m: float | None,
    ) -> XArmBatchInspection:
        context = self._context
        if context is None:
            raise RuntimeError("certification session was not prepared")
        batch = self._batch
        mirror = self.mirror
        targets = self.targets
        safety_config = context.safety_config
        model = mirror.model
        source = mirror.data
        scratch = mirror._ik
        geometry_checked = context.geometry_checked
        initial = context.initial
        deltas = context.deltas
        moving = context.moving
        target_details = {
            arm_id: dict(details) for arm_id, details in context.target_details.items()
        }
        prefix_solutions = self.joint_positions_at_fraction(prefix_fraction)
        state = _SweepState()
        unresolved: dict[str, object] | None = None
        violation: dict[str, object] | None = None
        unsupported: str | None = None
        budget_reason: str | None = None
        deepest_level = 0

        if clearance_margin_override_m is None:
            margin = safety_config.collision_margin_m
        else:
            margin = float(clearance_margin_override_m)
        if not isfinite(margin):
            return batch(
                "reject",
                "safety_config_invalid",
                {"stage": "configuration", "fail_closed": True},
                {arm_id: "safety_config_invalid" for arm_id in targets},
            )
        use_full_envelope = safety_config.gripper_motion_model == "full_travel_envelope"
        pairs = geometry_checked.pairs
        pair_count = len(pairs)
        all_pair_indices = np.arange(pair_count, dtype=int)
        geom_names = geometry_checked.geom_names
        pair_geom1 = geometry_checked.pair_geom1
        pair_geom2 = geometry_checked.pair_geom2
        pair_env1 = geometry_checked.pair_env1
        pair_env2 = geometry_checked.pair_env2
        use_settled_bound = safety_config.gripper_motion_model == "bounded_at_snapshot"
        pair_envelope_scalar = geometry_checked.pair_envelope_scalar
        pair_envelope_scalar_tuple = geometry_checked.pair_envelope_scalar_tuple
        pair_settled_bounds = geometry_checked.pair_settled_bounds
        pair_settled_bounds_tuple = geometry_checked.pair_settled_bounds_tuple
        if use_full_envelope:
            pair_broadphase_envelopes = pair_envelope_scalar_tuple
        elif use_settled_bound:
            pair_broadphase_envelopes = pair_settled_bounds_tuple
        else:
            pair_broadphase_envelopes = (0.0,) * pair_count
        margin_override_active = clearance_margin_override_m is not None
        aabb_centers = geometry_checked.geom_aabb_centers
        aabb_halves = geometry_checked.geom_aabb_halves
        geom_aabb_tuples = geometry_checked.geom_aabb_tuples
        independent_arms = geometry_checked.arms_kinematically_independent
        moving_count = len(moving)
        moving_positions = {arm_id: index for index, arm_id in enumerate(moving)}
        pair_t1_positions = tuple(moving_positions.get(pair.arm1, -1) for pair in pairs)
        pair_t2_positions = tuple(
            -2 if pair.arm2 is None else moving_positions.get(pair.arm2, -1)
            for pair in pairs
        )
        arm_positions = {
            arm_id: index for index, arm_id in enumerate(geometry_checked.arm_order)
        }
        arm_pair_displacements: dict[str, np.ndarray] = {}
        for arm_id in moving:
            arm_index = arm_positions[arm_id]
            geom_disp = geometry_checked.coefficients[arm_id] @ np.abs(deltas[arm_id])
            pair_disp = np.where(
                geometry_checked.pair_arm1 == arm_index, geom_disp[pair_geom1], 0.0
            )
            pair_disp += np.where(
                geometry_checked.pair_arm2 == arm_index, geom_disp[pair_geom2], 0.0
            )
            arm_pair_displacements[arm_id] = pair_disp
        moving_mask = np.zeros(pair_count, dtype=bool)
        for arm_id in moving:
            arm_index = arm_positions[arm_id]
            moving_mask |= (geometry_checked.pair_arm1 == arm_index) | (
                geometry_checked.pair_arm2 == arm_index
            )
        stationary_mask = ~moving_mask
        stationary_mask_tuple = tuple(bool(v) for v in stationary_mask)
        moving_pair_indices = (
            np.flatnonzero(moving_mask) if moving else all_pair_indices
        )
        has_stationary_pairs = bool(moving and np.any(stationary_mask))
        stationary_worst = float("inf")
        stationary_pair: dict[str, object] | None = None
        stationary_certified = not has_stationary_pairs

        fromto = np.empty(6, dtype=float)
        empty_indices = np.empty(0, dtype=int)
        all_pair_key = tuple(all_pair_indices.tolist())
        moving_pair_key = tuple(moving_pair_indices.tolist())
        zero_all_envelopes = (
            np.zeros(pair_count, dtype=float)
            if not use_full_envelope and not use_settled_bound
            else None
        )
        # Per-batch caches (strictly local to this inspect_xarm_batch call):
        # - exact_pair_cache: (pair_index, t_arm1, t_arm2) -> (distance, envelope)
        # - geom_aabb_cache: (geom_id, t_arm_or_none) -> (min_xyz, max_xyz) 6-tuple
        # - env_world_basis_cache: (geom_id, t_arm_or_none) -> 6-float world planar basis
        # When arm kinematic subtrees are disjoint, each geom's world AABB and its
        # gripper base orientation depend only on its own arm's parameter t within
        # this batch (never shared across arms, distinct poses, or distinct batches).
        exact_pair_cache = self._exact_pair_cache
        geom_aabb_cache = self._geom_aabb_cache
        env_world_basis_cache = self._env_world_basis_cache
        arm_qpos_cache = self._arm_qpos_cache
        moving_qpos_targets: list[slice | np.ndarray] = []
        moving_initial: list[np.ndarray] = []
        moving_deltas: list[np.ndarray] = []
        moving_qpos_cache: list[dict[float, np.ndarray]] = []
        for arm_id in moving:
            qpos_idx = mirror.arms[arm_id].qpos
            if len(qpos_idx) > 0 and np.array_equal(
                qpos_idx, np.arange(int(qpos_idx[0]), int(qpos_idx[0]) + len(qpos_idx))
            ):
                moving_qpos_targets.append(
                    slice(int(qpos_idx[0]), int(qpos_idx[0]) + len(qpos_idx))
                )
            else:
                moving_qpos_targets.append(qpos_idx)
            moving_initial.append(initial[arm_id])
            moving_deltas.append(deltas[arm_id])
            moving_qpos_cache.append(arm_qpos_cache.setdefault(arm_id, {}))

        scratch.qpos[:] = source.qpos
        scratch_arm_t = [0.0] * moving_count
        scratch_kin_key: tuple[float, ...] | None = None
        scratch_geom_xpos = scratch.geom_xpos
        scratch_geom_xmat = scratch.geom_xmat
        scratch_xmat = scratch.xmat

        def ensure_kinematics(kin_key: tuple[float, ...]) -> None:
            nonlocal scratch_kin_key
            if scratch_kin_key == kin_key:
                return
            if moving_count == 2:
                t0, t1 = kin_key
                if t0 != scratch_arm_t[0]:
                    q_vals = moving_qpos_cache[0].get(t0)
                    if q_vals is None:
                        q_vals = moving_initial[0] + t0 * moving_deltas[0]
                        moving_qpos_cache[0][t0] = q_vals
                    scratch.qpos[moving_qpos_targets[0]] = q_vals
                    scratch_arm_t[0] = t0
                if t1 != scratch_arm_t[1]:
                    q_vals = moving_qpos_cache[1].get(t1)
                    if q_vals is None:
                        q_vals = moving_initial[1] + t1 * moving_deltas[1]
                        moving_qpos_cache[1][t1] = q_vals
                    scratch.qpos[moving_qpos_targets[1]] = q_vals
                    scratch_arm_t[1] = t1
            else:
                for arm_index, t_val in enumerate(kin_key):
                    if t_val != scratch_arm_t[arm_index]:
                        q_vals = moving_qpos_cache[arm_index].get(t_val)
                        if q_vals is None:
                            q_vals = (
                                moving_initial[arm_index]
                                + t_val * moving_deltas[arm_index]
                            )
                            moving_qpos_cache[arm_index][t_val] = q_vals
                        scratch.qpos[moving_qpos_targets[arm_index]] = q_vals
                        scratch_arm_t[arm_index] = t_val
            mj.mj_kinematics(model, scratch)
            scratch_kin_key = kin_key

        def env_width_unit(
            kin_key: tuple[float, ...],
            geom_id: int,
            envelope: _GripperEnvelope | None,
            t_key: float | None,
            dx: float,
            dy: float,
            dz: float,
        ) -> float:
            if envelope is None:
                return 0.0
            ps = envelope.planar_support
            if ps is not None:
                if independent_arms:
                    b_key = (geom_id, t_key)
                    wb = env_world_basis_cache.get(b_key)
                    if wb is None:
                        ensure_kinematics(kin_key)
                        wb = ps.world_basis(scratch_xmat[envelope.base_body].tolist())
                        env_world_basis_cache[b_key] = wb
                else:
                    ensure_kinematics(kin_key)
                    wb = ps.world_basis(scratch_xmat[envelope.base_body].tolist())
                return ps.width_world_basis(wb, dx, dy, dz)
            ensure_kinematics(kin_key)
            return geometry_checked._envelope_width_for(
                scratch, envelope, np.array((dx, dy, dz), dtype=float)
            )

        def planar_env_width_unit(
            kin_key: tuple[float, ...],
            geom_id: int,
            envelope: _GripperEnvelope | None,
            t_key: float | None,
            dx: float,
            dy: float,
            dz: float,
        ) -> float:
            if envelope is None:
                return 0.0
            ps = envelope.planar_support
            if ps is None:
                return env_width_unit(kin_key, geom_id, envelope, t_key, dx, dy, dz)
            b_key = (geom_id, t_key)
            wb = env_world_basis_cache.get(b_key)
            if wb is None:
                ensure_kinematics(kin_key)
                wb = ps.world_basis(scratch_xmat[envelope.base_body].tolist())
                env_world_basis_cache[b_key] = wb
            wb0, wb1, wb2, wb3, wb4, wb5 = wb
            a = wb0 * dx + wb1 * dy + wb2 * dz
            b = wb3 * dx + wb4 * dy + wb5 * dz
            idx = bisect_left(ps.normal_angles, atan2(b, a))
            return abs(ps.pts_x[idx] * a + ps.pts_y[idx] * b) + ps.slack_m

        width_for_envelope = (
            planar_env_width_unit
            if independent_arms and geometry_checked._all_envelopes_planar
            else env_width_unit
        )

        def geom_aabb_cached(
            kin_key: tuple[float, ...],
            geom_id: int,
            t_key: float | None,
        ) -> tuple[float, float, float, float, float, float]:
            if independent_arms:
                key = (geom_id, t_key)
                cached_box = geom_aabb_cache.get(key)
                if cached_box is not None:
                    return cached_box
            ensure_kinematics(kin_key)
            px, py, pz = scratch_geom_xpos[geom_id].tolist()
            r00, r01, r02, r10, r11, r12, r20, r21, r22 = scratch_geom_xmat[
                geom_id
            ].tolist()
            cx, cy, cz, hx, hy, hz = geom_aabb_tuples[geom_id]
            minx, maxx = _world_aabb_axis_bounds_scalar(
                px, r00, r01, r02, cx, cy, cz, hx, hy, hz
            )
            miny, maxy = _world_aabb_axis_bounds_scalar(
                py, r10, r11, r12, cx, cy, cz, hx, hy, hz
            )
            minz, maxz = _world_aabb_axis_bounds_scalar(
                pz, r20, r21, r22, cx, cy, cz, hx, hy, hz
            )
            box = (
                float(minx),
                float(miny),
                float(minz),
                float(maxx),
                float(maxy),
                float(maxz),
            )
            if independent_arms:
                geom_aabb_cache[(geom_id, t_key)] = box
            return box

        pair_displacement_list_cache: dict[tuple[float, ...], list[float]] = {}
        pair_displacement_array_cache: dict[tuple[float, ...], np.ndarray] = {}

        def pair_displacements_list_for(
            radii: tuple[float, ...],
        ) -> list[float]:
            cached_row = pair_displacement_list_cache.get(radii)
            if cached_row is not None:
                return cached_row
            row = [0.0] * pair_count
            for arm_index, arm_id in enumerate(moving):
                arm_radius = radii[arm_index]
                if arm_radius > 0.0:
                    arm_row = arm_pair_displacements[arm_id].tolist()
                    for pair_index in range(pair_count):
                        row[pair_index] += arm_radius * arm_row[pair_index]
            pair_displacement_list_cache[radii] = row
            return row

        def pair_displacements_array_for(radii: tuple[float, ...]) -> np.ndarray:
            cached_row = pair_displacement_array_cache.get(radii)
            if cached_row is not None:
                return cached_row
            row: np.ndarray | None = None
            for arm_index, arm_id in enumerate(moving):
                arm_radius = radii[arm_index]
                if arm_radius > 0.0:
                    term = arm_radius * arm_pair_displacements[arm_id]
                    if row is None:
                        row = term
                    else:
                        row += term
            if row is None:
                row = np.zeros(pair_count, dtype=float)
            pair_displacement_array_cache[radii] = row
            return row

        def scan_configuration_uncached(
            parameters: dict[str, float],
            radius: dict[str, float],
            active_indices: np.ndarray,
            *,
            record_stationary: bool = False,
            complete_static_scan: bool = False,
            parameter_values: tuple[float, ...] | None = None,
            radius_values: tuple[float, ...] | None = None,
        ) -> tuple[
            str,
            np.ndarray,
            dict[str, object] | None,
            float,
            dict[str, object] | None,
        ]:
            """Scan one cell center over ``active_indices`` and classify its certificate."""
            nonlocal violation, unsupported, budget_reason
            nonlocal stationary_worst, stationary_pair, stationary_certified

            active_count = len(active_indices)
            if active_count == 0:
                return "safe", active_indices, None, float("inf"), None

            if parameter_values is None:
                kin_key = tuple(parameters.get(arm_id, 0.0) for arm_id in moving)
            else:
                kin_key = parameter_values
            if radius_values is None:
                radius_values = tuple(
                    float(radius.get(arm_id, 0.0)) for arm_id in moving
                )
            radius_is_zero = all(value == 0.0 for value in radius_values)

            safe_worst = float("inf")
            safe_worst_spec: tuple[int, float, float, float, str] | None = None
            local_stationary_worst = float("inf")
            local_stationary_spec: tuple[int, float, float, float, str] | None = None
            failed_entries: list[tuple[int, float, float]] = []

            if active_count == 1:
                pair_index = int(active_indices[0])
                pair = pairs[pair_index]
                t1_pos = pair_t1_positions[pair_index]
                t1_key = kin_key[t1_pos] if t1_pos >= 0 else None
                t2_pos = pair_t2_positions[pair_index]
                t2_key = kin_key[t2_pos] if t2_pos >= 0 else None
                broadphase_key = (
                    pair_index,
                    t1_key,
                    t2_key,
                    margin_override_active,
                )
                pair_broadphase = (
                    self._broadphase_pair_cache.get(broadphase_key)
                    if independent_arms
                    else None
                )
                if pair_broadphase is None:
                    if independent_arms:
                        box1 = geom_aabb_cache.get((pair.geom1, t1_key))
                        box2 = geom_aabb_cache.get((pair.geom2, t2_key))
                    else:
                        box1 = None
                        box2 = None
                    if box1 is None:
                        box1 = geom_aabb_cached(kin_key, pair.geom1, t1_key)
                    if box2 is None:
                        box2 = geom_aabb_cached(kin_key, pair.geom2, t2_key)
                    min1x, min1y, min1z, max1x, max1y, max1z = box1
                    min2x, min2y, min2z, max2x, max2y, max2z = box2
                    sx = max(min1x - max2x, min2x - max1x, 0.0)
                    sy = max(min1y - max2y, min2y - max1y, 0.0)
                    sz = max(min1z - max2z, min2z - max1z, 0.0)

                    if margin_override_active:
                        aabb_dist = _signed_aabb_distance_lower_bound_values(
                            min1x,
                            min1y,
                            min1z,
                            max1x,
                            max1y,
                            max1z,
                            min2x,
                            min2y,
                            min2z,
                            max2x,
                            max2y,
                            max2z,
                        )
                    else:
                        aabb_d2 = sx * sx + sy * sy + sz * sz
                        aabb_dist = sqrt(aabb_d2)
                    pair_env = pair_broadphase_envelopes[pair_index]
                    if independent_arms:
                        self._broadphase_pair_cache[broadphase_key] = (
                            aabb_dist,
                            pair_env,
                        )
                else:
                    aabb_dist, pair_env = pair_broadphase

                pair_disp = pair_displacements_list_for(radius_values)[pair_index]
                thresh = margin + pair_disp + pair_env
                uncertain_spec: tuple[int, float, float, float] | None = None
                if aabb_dist > thresh:
                    certified = aabb_dist - pair_env - pair_disp
                    safe_worst = certified
                    safe_worst_spec = (
                        pair_index,
                        aabb_dist,
                        pair_env,
                        pair_disp,
                        "oriented_aabb_lower_bound",
                    )
                    if record_stationary and stationary_mask_tuple[pair_index]:
                        local_stationary_worst = certified
                        local_stationary_spec = (
                            pair_index,
                            aabb_dist,
                            pair_env,
                            pair_disp,
                            "oriented_aabb_lower_bound",
                        )
                else:
                    t1 = kin_key[t1_pos] if t1_pos >= 0 else 0.0
                    if t2_pos == -2:
                        t2 = None
                    elif t2_pos >= 0:
                        t2 = kin_key[t2_pos]
                    else:
                        t2 = 0.0
                    cache_key = (pair_index, t1, t2)
                    cached = exact_pair_cache.get(cache_key)
                    if cached is not None:
                        distance, envelope = cached
                    else:
                        if state.distance_queries >= safety_config.max_distance_queries:
                            budget_reason = "distance_query_budget_exhausted"
                            return "budget", empty_indices, None, safe_worst, None
                        ensure_kinematics(kin_key)
                        state.distance_queries += 1
                        fromto.fill(0.0)
                        try:
                            distance = float(
                                mj.mj_geomDistance(
                                    model, scratch, pair.geom1, pair.geom2, 0.5, fromto
                                )
                            )
                        # MuJoCo raises for unsupported pairs.
                        except Exception as error:  # noqa: BLE001
                            unsupported = f"{type(error).__name__}: {error}"
                            return "unsupported", empty_indices, None, safe_worst, None
                        if use_full_envelope:
                            if distance >= 1e-12:
                                f0, f1, f2, f3, f4, f5 = fromto.tolist()
                                dx = f3 - f0
                                dy = f4 - f1
                                dz = f5 - f2
                                norm = sqrt(dx * dx + dy * dy + dz * dz)
                                if norm > 1e-12:
                                    inv = 1.0 / norm
                                    envelope1 = pair_env1[pair_index]
                                    envelope2 = pair_env2[pair_index]
                                    envelope = 0.0
                                    if envelope1 is not None:
                                        envelope = width_for_envelope(
                                            kin_key,
                                            pair.geom1,
                                            envelope1,
                                            t1_key,
                                            dx * inv,
                                            dy * inv,
                                            dz * inv,
                                        )
                                    if envelope2 is not None:
                                        envelope += width_for_envelope(
                                            kin_key,
                                            pair.geom2,
                                            envelope2,
                                            t2_key,
                                            dx * inv,
                                            dy * inv,
                                            dz * inv,
                                        )
                                else:
                                    envelope = pair_envelope_scalar_tuple[pair_index]
                            else:
                                envelope = pair_envelope_scalar_tuple[pair_index]
                        else:
                            envelope = pair_env
                        exact_pair_cache[cache_key] = (distance, envelope)

                    certified = distance - envelope - pair_disp
                    exact_center_violation = distance <= margin + envelope
                    if (
                        not exact_center_violation
                        and pair_disp == 0.0
                        and radius_is_zero
                        and certified <= margin
                    ):
                        # At zero radius the violation and uncertainty predicates are
                        # the same exact-arithmetic inequality. Treat their last-ulp
                        # floating-point disagreement as the violating case rather
                        # than allowing an exact endpoint to remain merely uncertain.
                        exact_center_violation = True
                    if exact_center_violation:
                        pair_violation = _pair_evidence(
                            model,
                            pair,
                            distance,
                            envelope,
                            pair_disp,
                            parameters,
                            geom_names=geom_names,
                        )
                        if not complete_static_scan:
                            violation = pair_violation
                            return "violation", empty_indices, None, safe_worst, None
                        if certified < float("inf"):
                            violation = pair_violation
                            if certified < state.worst_certified_clearance:
                                state.worst_certified_clearance = certified
                                state.worst_pair = pair_violation
                            return "violation", empty_indices, None, safe_worst, None
                    if certified <= margin:
                        uncertain_spec = (pair_index, distance, envelope, pair_disp)
                    else:
                        safe_worst = certified
                        safe_worst_spec = (
                            pair_index,
                            distance,
                            envelope,
                            pair_disp,
                            "mujoco_geom_distance",
                        )
                        if record_stationary and stationary_mask_tuple[pair_index]:
                            local_stationary_worst = certified
                            local_stationary_spec = (
                                pair_index,
                                distance,
                                envelope,
                                pair_disp,
                                "mujoco_geom_distance",
                            )

                safe_pair_ev: dict[str, object] | None = None
                if safe_worst_spec is not None:
                    p_idx, dist_m, env_m, disp_m, src = safe_worst_spec
                    safe_pair_ev = _pair_evidence(
                        model,
                        pairs[p_idx],
                        dist_m,
                        env_m,
                        disp_m,
                        parameters,
                        distance_source=src,
                        geom_names=geom_names,
                    )

                if record_stationary:
                    stationary_worst = local_stationary_worst
                    if local_stationary_spec is not None:
                        p_idx, dist_m, env_m, disp_m, src = local_stationary_spec
                        stationary_pair = _pair_evidence(
                            model,
                            pairs[p_idx],
                            dist_m,
                            env_m,
                            disp_m,
                            parameters,
                            distance_source=src,
                            geom_names=geom_names,
                        )
                    stationary_certified = True

                if uncertain_spec is not None:
                    p_idx, dist_m, env_m, disp_m = uncertain_spec
                    uncertain_ev = _pair_evidence(
                        model,
                        pairs[p_idx],
                        dist_m,
                        env_m,
                        disp_m,
                        parameters,
                        geom_names=geom_names,
                    )
                    return (
                        "uncertain",
                        np.array((pair_index,), dtype=int),
                        uncertain_ev,
                        safe_worst,
                        safe_pair_ev,
                    )
                return "safe", empty_indices, None, safe_worst, safe_pair_ev

            # Pre-narrowphase culling intentionally uses only the direction-
            # independent scalar envelope. The separating direction of the containing
            # AABBs need not be the exact closest-point direction, and the envelope
            # width along the exact direction can be larger. Directional widths are
            # sound only after mj_geomDistance has supplied that actual closest-point
            # direction.
            if active_count <= 16:
                pair_displacement_row = pair_displacements_list_for(radius_values)

                for pair_index in active_indices.tolist():
                    pair = pairs[pair_index]
                    t1_pos = pair_t1_positions[pair_index]
                    t1_key = kin_key[t1_pos] if t1_pos >= 0 else None
                    t2_pos = pair_t2_positions[pair_index]
                    t2_key = kin_key[t2_pos] if t2_pos >= 0 else None
                    broadphase_key = (
                        pair_index,
                        t1_key,
                        t2_key,
                        margin_override_active,
                    )
                    pair_broadphase = (
                        self._broadphase_pair_cache.get(broadphase_key)
                        if independent_arms
                        else None
                    )
                    if pair_broadphase is None:
                        if independent_arms:
                            aabb_key1 = (pair.geom1, t1_key)
                            box1 = geom_aabb_cache.get(aabb_key1)
                            aabb_key2 = (pair.geom2, t2_key)
                            box2 = geom_aabb_cache.get(aabb_key2)
                        else:
                            box1 = None
                            box2 = None
                        if box1 is None:
                            box1 = geom_aabb_cached(kin_key, pair.geom1, t1_key)
                        if box2 is None:
                            box2 = geom_aabb_cached(kin_key, pair.geom2, t2_key)
                        min1x, min1y, min1z, max1x, max1y, max1z = box1
                        min2x, min2y, min2z, max2x, max2y, max2z = box2
                        sx = max(min1x - max2x, min2x - max1x, 0.0)
                        sy = max(min1y - max2y, min2y - max1y, 0.0)
                        sz = max(min1z - max2z, min2z - max1z, 0.0)

                        if clearance_margin_override_m is not None:
                            aabb_dist = _signed_aabb_distance_lower_bound_values(
                                min1x,
                                min1y,
                                min1z,
                                max1x,
                                max1y,
                                max1z,
                                min2x,
                                min2y,
                                min2z,
                                max2x,
                                max2y,
                                max2z,
                            )
                        else:
                            aabb_d2 = sx * sx + sy * sy + sz * sz
                            aabb_dist = sqrt(aabb_d2)
                        pair_env = pair_broadphase_envelopes[pair_index]
                        if independent_arms:
                            self._broadphase_pair_cache[broadphase_key] = (
                                aabb_dist,
                                pair_env,
                            )
                    else:
                        aabb_dist, pair_env = pair_broadphase
                    pair_disp = pair_displacement_row[pair_index]

                    thresh = margin + pair_disp + pair_env
                    # Compare the already computed distance directly. Squaring both
                    # sides adds rounding that can invert strict ordering at the
                    # margin boundary; signed escape distances also cannot be squared.
                    is_safe = aabb_dist > thresh

                    if is_safe:
                        certified = aabb_dist - pair_env - pair_disp
                        if certified < safe_worst:
                            safe_worst = certified
                            safe_worst_spec = (
                                pair_index,
                                aabb_dist,
                                pair_env,
                                pair_disp,
                                "oriented_aabb_lower_bound",
                            )
                        if (
                            record_stationary
                            and stationary_mask_tuple[pair_index]
                            and certified < local_stationary_worst
                        ):
                            local_stationary_worst = certified
                            local_stationary_spec = (
                                pair_index,
                                aabb_dist,
                                pair_env,
                                pair_disp,
                                "oriented_aabb_lower_bound",
                            )
                    else:
                        failed_entries.append((pair_index, pair_disp, pair_env))
            else:
                ensure_kinematics(kin_key)
                is_all_pairs = active_indices is all_pair_indices
                if is_all_pairs:
                    active_g1 = pair_geom1
                    active_g2 = pair_geom2
                else:
                    active_g1 = pair_geom1[active_indices]
                    active_g2 = pair_geom2[active_indices]
                minimum, maximum = _world_aabbs(
                    model, scratch, aabb_centers, aabb_halves
                )
                mnx = minimum[:, 0]
                mny = minimum[:, 1]
                mnz = minimum[:, 2]
                mxx = maximum[:, 0]
                mxy = maximum[:, 1]
                mxz = maximum[:, 2]
                if clearance_margin_override_m is not None:
                    pair_aabb_distance = _signed_aabb_distance_lower_bounds(
                        minimum, maximum, active_g1, active_g2
                    )
                else:
                    dx_arr = np.maximum(
                        mnx[active_g1] - mxx[active_g2],
                        mnx[active_g2] - mxx[active_g1],
                    )
                    np.maximum(dx_arr, 0.0, out=dx_arr)
                    dy_arr = np.maximum(
                        mny[active_g1] - mxy[active_g2],
                        mny[active_g2] - mxy[active_g1],
                    )
                    np.maximum(dy_arr, 0.0, out=dy_arr)
                    dz_arr = np.maximum(
                        mnz[active_g1] - mxz[active_g2],
                        mnz[active_g2] - mxz[active_g1],
                    )
                    np.maximum(dz_arr, 0.0, out=dz_arr)
                    dx_arr *= dx_arr
                    dy_arr *= dy_arr
                    dz_arr *= dz_arr
                    dx_arr += dy_arr
                    dx_arr += dz_arr
                    pair_aabb_d2 = dx_arr
                    pair_aabb_distance = np.sqrt(pair_aabb_d2)

                full_pair_displacements = pair_displacements_array_for(radius_values)
                pair_displacements = (
                    full_pair_displacements
                    if is_all_pairs
                    else full_pair_displacements[active_indices]
                )

                if use_full_envelope:
                    pair_envelopes = (
                        pair_envelope_scalar
                        if is_all_pairs
                        else pair_envelope_scalar[active_indices]
                    )
                elif use_settled_bound:
                    pair_envelopes = (
                        pair_settled_bounds
                        if is_all_pairs
                        else pair_settled_bounds[active_indices]
                    )
                else:
                    pair_envelopes = (
                        zero_all_envelopes
                        if is_all_pairs and zero_all_envelopes is not None
                        else np.zeros(active_count, dtype=float)
                    )

                broadphase_thresholds = margin + pair_displacements + pair_envelopes
                # Compare the already computed distance directly. Squaring both
                # sides adds rounding that can invert strict ordering at the margin
                # boundary; signed escape distances also cannot be squared.
                broadphase_safe = pair_aabb_distance > broadphase_thresholds
                failed_positions = np.flatnonzero(~broadphase_safe)

                # Lowered escape margins may be negative, so the broadphase distance
                # must remain a signed-distance lower bound even for penetrating or
                # nested geometry. The conversion above keeps broadphase enabled
                # without culling pairs whose exact signed distance could still be
                # worse than the escape reference.
                broadphase_certified = (
                    pair_aabb_distance - pair_envelopes - pair_displacements
                )
                if len(failed_positions) == 0:
                    safe_best_pos = int(np.argmin(broadphase_certified))
                    safe_worst = float(broadphase_certified[safe_best_pos])
                    best_pair_idx = (
                        safe_best_pos
                        if is_all_pairs
                        else int(active_indices[safe_best_pos])
                    )
                    safe_worst_spec = (
                        best_pair_idx,
                        float(pair_aabb_distance[safe_best_pos]),
                        float(pair_envelopes[safe_best_pos]),
                        float(pair_displacements[safe_best_pos]),
                        "oriented_aabb_lower_bound",
                    )
                    if record_stationary:
                        stat_safe = np.flatnonzero(
                            stationary_mask
                            if is_all_pairs
                            else stationary_mask[active_indices]
                        )
                        if len(stat_safe):
                            stat_pos = int(
                                stat_safe[
                                    int(np.argmin(broadphase_certified[stat_safe]))
                                ]
                            )
                            local_stationary_worst = float(
                                broadphase_certified[stat_pos]
                            )
                            local_stationary_spec = (
                                stat_pos
                                if is_all_pairs
                                else int(active_indices[stat_pos]),
                                float(pair_aabb_distance[stat_pos]),
                                float(pair_envelopes[stat_pos]),
                                float(pair_displacements[stat_pos]),
                                "oriented_aabb_lower_bound",
                            )
                else:
                    safe_positions = np.flatnonzero(broadphase_safe)
                    if len(safe_positions):
                        safe_best_pos = int(
                            safe_positions[
                                int(np.argmin(broadphase_certified[safe_positions]))
                            ]
                        )
                        safe_worst = float(broadphase_certified[safe_best_pos])
                        safe_worst_spec = (
                            safe_best_pos
                            if is_all_pairs
                            else int(active_indices[safe_best_pos]),
                            float(pair_aabb_distance[safe_best_pos]),
                            float(pair_envelopes[safe_best_pos]),
                            float(pair_displacements[safe_best_pos]),
                            "oriented_aabb_lower_bound",
                        )
                        if record_stationary:
                            stat_safe = safe_positions[
                                stationary_mask[safe_positions]
                                if is_all_pairs
                                else stationary_mask[active_indices[safe_positions]]
                            ]
                            if len(stat_safe):
                                stat_pos = int(
                                    stat_safe[
                                        int(np.argmin(broadphase_certified[stat_safe]))
                                    ]
                                )
                                local_stationary_worst = float(
                                    broadphase_certified[stat_pos]
                                )
                                local_stationary_spec = (
                                    stat_pos
                                    if is_all_pairs
                                    else int(active_indices[stat_pos]),
                                    float(pair_aabb_distance[stat_pos]),
                                    float(pair_envelopes[stat_pos]),
                                    float(pair_displacements[stat_pos]),
                                    "oriented_aabb_lower_bound",
                                )
                    for pos in failed_positions.tolist():
                        pair_index = pos if is_all_pairs else int(active_indices[pos])
                        failed_entries.append(
                            (
                                pair_index,
                                float(pair_displacements[pos]),
                                float(pair_envelopes[pos]),
                            )
                        )

            uncertain_list: list[int] = []
            uncertain_worst = float("inf")
            uncertain_worst_spec: tuple[int, float, float, float] | None = None
            worst_violation_ev: dict[str, object] | None = None
            worst_violation_certified = float("inf")

            for pair_index, pair_displacement, fallback_env in failed_entries:
                pair = pairs[pair_index]
                t1_pos = pair_t1_positions[pair_index]
                t1 = kin_key[t1_pos] if t1_pos >= 0 else 0.0
                t2_pos = pair_t2_positions[pair_index]
                if t2_pos == -2:
                    t2 = None
                elif t2_pos >= 0:
                    t2 = kin_key[t2_pos]
                else:
                    t2 = 0.0
                cache_key = (pair_index, t1, t2)
                cached = exact_pair_cache.get(cache_key)
                if cached is not None:
                    distance, envelope = cached
                else:
                    if state.distance_queries >= safety_config.max_distance_queries:
                        budget_reason = "distance_query_budget_exhausted"
                        return "budget", empty_indices, None, safe_worst, None
                    ensure_kinematics(kin_key)
                    state.distance_queries += 1
                    fromto.fill(0.0)
                    try:
                        distance = float(
                            mj.mj_geomDistance(
                                model, scratch, pair.geom1, pair.geom2, 0.5, fromto
                            )
                        )
                    except Exception as error:  # noqa: BLE001 - MuJoCo raises for unsupported pairs.
                        unsupported = f"{type(error).__name__}: {error}"
                        return "unsupported", empty_indices, None, safe_worst, None
                    if use_full_envelope:
                        if distance >= 1e-12:
                            f0, f1, f2, f3, f4, f5 = fromto.tolist()
                            dx = f3 - f0
                            dy = f4 - f1
                            dz = f5 - f2
                            norm = sqrt(dx * dx + dy * dy + dz * dz)
                            if norm > 1e-12:
                                inv = 1.0 / norm
                                t1_key = t1 if t1_pos >= 0 else None
                                t2_key = t2 if t2_pos >= 0 else None
                                envelope1 = pair_env1[pair_index]
                                envelope2 = pair_env2[pair_index]
                                envelope = 0.0
                                if envelope1 is not None:
                                    envelope = width_for_envelope(
                                        kin_key,
                                        pair.geom1,
                                        envelope1,
                                        t1_key,
                                        dx * inv,
                                        dy * inv,
                                        dz * inv,
                                    )
                                if envelope2 is not None:
                                    envelope += width_for_envelope(
                                        kin_key,
                                        pair.geom2,
                                        envelope2,
                                        t2_key,
                                        dx * inv,
                                        dy * inv,
                                        dz * inv,
                                    )
                            else:
                                envelope = pair_envelope_scalar_tuple[pair_index]
                        else:
                            envelope = pair_envelope_scalar_tuple[pair_index]
                    else:
                        envelope = fallback_env
                    exact_pair_cache[cache_key] = (distance, envelope)

                certified = distance - envelope - pair_displacement
                exact_center_violation = distance <= margin + envelope
                if (
                    not exact_center_violation
                    and pair_displacement == 0.0
                    and radius_is_zero
                    and certified <= margin
                ):
                    # At zero radius the violation and uncertainty predicates are
                    # the same exact-arithmetic inequality. Treat their last-ulp
                    # floating-point disagreement as the violating case rather
                    # than allowing an exact endpoint to remain merely uncertain.
                    exact_center_violation = True
                if exact_center_violation:
                    pair_violation = _pair_evidence(
                        model,
                        pair,
                        distance,
                        envelope,
                        pair_displacement,
                        parameters,
                        geom_names=geom_names,
                    )
                    if not complete_static_scan:
                        violation = pair_violation
                        return "violation", empty_indices, None, safe_worst, None
                    if certified < worst_violation_certified:
                        worst_violation_certified = certified
                        worst_violation_ev = pair_violation
                    continue
                if certified <= margin:
                    uncertain_list.append(pair_index)
                    if certified < uncertain_worst:
                        uncertain_worst = certified
                        uncertain_worst_spec = (
                            pair_index,
                            distance,
                            envelope,
                            pair_displacement,
                        )
                else:
                    if certified < safe_worst:
                        safe_worst = certified
                        safe_worst_spec = (
                            pair_index,
                            distance,
                            envelope,
                            pair_displacement,
                            "mujoco_geom_distance",
                        )
                    if (
                        record_stationary
                        and stationary_mask_tuple[pair_index]
                        and certified < local_stationary_worst
                    ):
                        local_stationary_worst = certified
                        local_stationary_spec = (
                            pair_index,
                            distance,
                            envelope,
                            pair_displacement,
                            "mujoco_geom_distance",
                        )

            if worst_violation_ev is not None:
                # A zero-motion inspection is one exact configuration, not a swept
                # cell. Scanning every narrowphase candidate here is what makes the
                # reported minimum the true aggregate worst pair rather than whichever
                # violating pair happened to be encountered first. Broadphase-safe
                # pairs are all above the margin, so they cannot be worse than a
                # violating pair in this static scan.
                violation = worst_violation_ev
                if worst_violation_certified < state.worst_certified_clearance:
                    state.worst_certified_clearance = worst_violation_certified
                    state.worst_pair = worst_violation_ev
                return "violation", empty_indices, None, safe_worst, None

            safe_pair_ev: dict[str, object] | None = None
            if safe_worst_spec is not None:
                p_idx, dist_m, env_m, disp_m, src = safe_worst_spec
                safe_pair_ev = _pair_evidence(
                    model,
                    pairs[p_idx],
                    dist_m,
                    env_m,
                    disp_m,
                    parameters,
                    distance_source=src,
                    geom_names=geom_names,
                )

            if record_stationary:
                stationary_worst = local_stationary_worst
                if local_stationary_spec is not None:
                    p_idx, dist_m, env_m, disp_m, src = local_stationary_spec
                    stationary_pair = _pair_evidence(
                        model,
                        pairs[p_idx],
                        dist_m,
                        env_m,
                        disp_m,
                        parameters,
                        distance_source=src,
                        geom_names=geom_names,
                    )
                stationary_certified = True

            if uncertain_list:
                uncertain_ev = None
                if uncertain_worst_spec is not None:
                    p_idx, dist_m, env_m, disp_m = uncertain_worst_spec
                    uncertain_ev = _pair_evidence(
                        model,
                        pairs[p_idx],
                        dist_m,
                        env_m,
                        disp_m,
                        parameters,
                        geom_names=geom_names,
                    )
                return (
                    "uncertain",
                    np.array(uncertain_list, dtype=int),
                    uncertain_ev,
                    safe_worst,
                    safe_pair_ev,
                )
            return "safe", empty_indices, None, safe_worst, safe_pair_ev

        def scan_configuration(
            parameters: dict[str, float],
            radius: dict[str, float],
            active_indices: np.ndarray,
            *,
            record_stationary: bool = False,
            complete_static_scan: bool = False,
        ) -> tuple[
            str,
            np.ndarray,
            dict[str, object] | None,
            float,
            dict[str, object] | None,
        ]:
            """Return a cached deterministic cell scan when the exact same cell recurs."""
            nonlocal violation, unsupported
            nonlocal stationary_worst, stationary_pair, stationary_certified
            if moving_count == 2:
                parameter_values = (
                    float(parameters.get(moving[0], 0.0)),
                    float(parameters.get(moving[1], 0.0)),
                )
                radius_values = (
                    float(radius.get(moving[0], 0.0)),
                    float(radius.get(moving[1], 0.0)),
                )
            elif moving_count == 1:
                parameter_values = (float(parameters.get(moving[0], 0.0)),)
                radius_values = (float(radius.get(moving[0], 0.0)),)
            elif moving_count == 0:
                parameter_values = ()
                radius_values = ()
            else:
                parameter_values = tuple(
                    float(parameters.get(arm_id, 0.0)) for arm_id in moving
                )
                radius_values = tuple(
                    float(radius.get(arm_id, 0.0)) for arm_id in moving
                )
            if active_indices is all_pair_indices:
                active_key = all_pair_key
            elif active_indices is moving_pair_indices:
                active_key = moving_pair_key
            elif len(active_indices) == 1:
                active_key = (int(active_indices[0]),)
            else:
                active_key = tuple(active_indices.tolist())
            key = (
                margin,
                clearance_margin_override_m is not None,
                parameter_values,
                radius_values,
                active_key,
                record_stationary,
                complete_static_scan,
            )
            cached = self._scan_cache.get(key)
            if cached is not None:
                self.scan_cache_hits += 1
                if cached.violation_ev is not None:
                    violation = cached.violation_ev
                    cached_violation_clearance = float(
                        cast(float, cached.violation_ev["certified_clearance_m"])
                    )
                    if cached_violation_clearance < state.worst_certified_clearance:
                        state.worst_certified_clearance = cached_violation_clearance
                        state.worst_pair = cached.violation_ev
                if cached.unsupported is not None:
                    unsupported = cached.unsupported
                if cached.stationary_certified:
                    stationary_worst = cached.stationary_worst
                    stationary_pair = cached.stationary_pair
                    stationary_certified = True
                return (
                    cached.status,
                    cached.uncertain_indices.copy(),
                    cached.uncertain_ev,
                    cached.safe_worst,
                    cached.safe_pair,
                )

            state.configuration_checks += 1
            self.total_configuration_checks += 1
            before_distance_queries = state.distance_queries
            before_violation = violation
            before_unsupported = unsupported
            result = scan_configuration_uncached(
                parameters,
                radius,
                active_indices,
                record_stationary=record_stationary,
                complete_static_scan=complete_static_scan,
                parameter_values=parameter_values,
                radius_values=radius_values,
            )
            self.total_distance_queries += (
                state.distance_queries - before_distance_queries
            )
            status, uncertain_indices, uncertain_ev, safe_worst, safe_pair = result
            if status != "budget":
                violation_ev = violation if violation is not before_violation else None
                unsupported_ev = (
                    unsupported if unsupported is not before_unsupported else None
                )
                self._scan_cache[key] = _SweepScanRecord(
                    status,
                    uncertain_indices.copy(),
                    uncertain_ev,
                    safe_worst,
                    safe_pair,
                    violation_ev,
                    unsupported_ev,
                    stationary_worst,
                    stationary_pair,
                    stationary_certified,
                )
            return result

        zero_radii = {arm_id: 0.0 for arm_id in mirror.arms}
        probed_corners: set[tuple[float, ...]] = set()

        def probe_corners(
            combinations: Sequence[tuple[float, ...]],
            active_indices: np.ndarray,
            *,
            preserve_violation: bool = False,
        ) -> str:
            """Lazily probe endpoint corners on demand, respecting budgets."""
            nonlocal violation, budget_reason
            saved_violation = violation
            saved_budget = budget_reason
            for combination in combinations:
                if combination in probed_corners:
                    continue
                if state.configuration_checks >= safety_config.max_configuration_checks:
                    if preserve_violation:
                        violation = saved_violation
                        budget_reason = saved_budget
                        return "violation"
                    budget_reason = "configuration_check_budget_exhausted"
                    return "budget"
                probed_corners.add(combination)
                parameters = {
                    arm_id: float(value)
                    for arm_id, value in zip(moving, combination, strict=True)
                }
                status, _, _, _, _ = scan_configuration(
                    parameters, zero_radii, active_indices
                )
                if status == "violation":
                    if preserve_violation and saved_violation is not None:
                        new_dist = (
                            float(cast(float, violation["distance_m"]))
                            if violation
                            else float("inf")
                        )
                        old_dist = float(cast(float, saved_violation["distance_m"]))
                        if new_dist < old_dist:
                            saved_violation = violation
                            if new_dist < 0.0:
                                return "violation"
                        else:
                            violation = saved_violation
                    else:
                        return "violation"
                elif status != "safe":
                    if preserve_violation:
                        violation = saved_violation
                        budget_reason = saved_budget
                        return "violation"
                    return status
            if preserve_violation:
                violation = saved_violation
                budget_reason = saved_budget
                return "violation"
            return "safe"

        def touching_corners(
            intervals: tuple[tuple[float, float], ...],
        ) -> list[tuple[float, ...]]:
            """Return corners incident to the global start or prefix endpoint."""
            axis_corners: list[tuple[float, ...]] = []
            for lower, upper in intervals:
                pts = []
                if lower <= prefix_fraction <= upper:
                    pts.append(prefix_fraction)
                if lower == 0.0 and 0.0 != prefix_fraction:
                    pts.append(0.0)
                if not pts:
                    return []
                axis_corners.append(tuple(pts))
            return list(product(*axis_corners))

        minimum_depth = (
            safety_config.initial_sweep_substeps.bit_length() - 1 if moving else 0
        )
        max_depth = safety_config.max_sweep_substeps.bit_length() - 1 if moving else 0
        if clearance_margin_override_m is not None and len(moving) == 1:
            # Escape certificates compare a swept lower bound with a static reference
            # only tens of micrometres away. The ordinary 32-cell floor can leave a
            # one-arm retreat unresolved solely because the conservative rotational
            # radius is larger than that slack. Escape mode may refine further, still
            # fail closed on the same budgets, and never relaxes a verdict. The extra
            # depth is limited to one moving arm because tensor-product cells make it
            # computationally hopeless for synchronized two-arm escapes.
            max_depth = max(max_depth, 8)  # 256 endpoint-interpolation cells per arm
        if moving and prefix_fraction < 1.0:
            # Prefix cells are clipped in the shared global path coordinate. Their
            # first overlapping cell can span the whole prefix rather than only
            # 1/initial_sweep_substeps of it, so retain the same finest relative
            # resolution as an independent certification of that scaled endpoint.
            max_depth += 1

        # Build the initial grid directly at ``minimum_depth`` (avoiding redundant
        # coarser scans whose children would still have to be evaluated).
        # Each queue entry is (intervals, active_indices, inherited_worst, inherited_pair).
        level_cells: list[
            tuple[
                tuple[tuple[float, float], ...],
                np.ndarray | None,
                float,
                dict[str, object] | None,
            ]
        ] = []
        if not moving:
            level_cells.append(((), all_pair_indices, float("inf"), None))
        else:
            substeps = safety_config.initial_sweep_substeps
            # Visit target-adjacent cells first so endpoint/approach collisions reject
            # immediately before scanning start-side cells.
            axis_intervals = tuple(
                (i / substeps, (i + 1) / substeps) for i in range(substeps - 1, -1, -1)
            )
            for cell in product(axis_intervals, repeat=len(moving)):
                level_cells.append((tuple(cell), None, float("inf"), None))

        sweep_status = "safe"
        depth = minimum_depth
        if prefix_fraction == 0.0 and moving:
            zero_parameters = {arm_id: 0.0 for arm_id in moving}
            zero_status, _, zero_uncertain_ev, zero_worst, zero_pair = (
                scan_configuration(
                    zero_parameters,
                    zero_radii,
                    all_pair_indices,
                    complete_static_scan=True,
                )
            )
            if zero_status == "safe" and zero_worst < state.worst_certified_clearance:
                state.worst_certified_clearance = zero_worst
                state.worst_pair = zero_pair
            if zero_status == "uncertain":
                unresolved = zero_uncertain_ev
            sweep_status = zero_status
            level_cells = []

        while level_cells and sweep_status == "safe":
            next_level_cells: list[
                tuple[
                    tuple[tuple[float, float], ...],
                    np.ndarray | None,
                    float,
                    dict[str, object] | None,
                ]
            ] = []
            for intervals, cell_active, inherited_worst, inherited_pair in level_cells:
                if moving_count == 2:
                    overlaps_prefix = (
                        intervals[0][0] < prefix_fraction
                        and intervals[1][0] < prefix_fraction
                    )
                else:
                    overlaps_prefix = all(
                        lower < prefix_fraction for lower, _ in intervals
                    )
                if moving and not overlaps_prefix:
                    continue
                if moving:
                    if moving_count == 2:
                        (lower0, upper0), (lower1, upper1) = intervals
                        intervals = (
                            (lower0, min(upper0, prefix_fraction)),
                            (lower1, min(upper1, prefix_fraction)),
                        )
                    else:
                        intervals = tuple(
                            (lower, min(upper, prefix_fraction))
                            for lower, upper in intervals
                        )
                if state.configuration_checks >= safety_config.max_configuration_checks:
                    budget_reason = "configuration_check_budget_exhausted"
                    sweep_status = "budget"
                    break
                deepest_level = max(deepest_level, depth)
                if moving_count == 2:
                    (lower0, upper0), (lower1, upper1) = intervals
                    center = {
                        moving[0]: 0.5 * (lower0 + upper0),
                        moving[1]: 0.5 * (lower1 + upper1),
                    }
                    radius = {
                        moving[0]: 0.5 * (upper0 - lower0),
                        moving[1]: 0.5 * (upper1 - lower1),
                    }
                else:
                    center = {}
                    radius = {}
                    for arm_id, (lower, upper) in zip(moving, intervals, strict=True):
                        center[arm_id] = 0.5 * (lower + upper)
                        radius[arm_id] = 0.5 * (upper - lower)
                    for arm_id in mirror.arms:
                        radius.setdefault(arm_id, 0.0)

                record_stationary = False
                if cell_active is None:
                    if stationary_certified:
                        active_indices = moving_pair_indices
                        if stationary_worst < inherited_worst:
                            inherited_worst = stationary_worst
                            inherited_pair = stationary_pair
                    else:
                        active_indices = all_pair_indices
                        record_stationary = has_stationary_pairs
                else:
                    active_indices = cell_active

                status, uncertain_indices, uncertain_ev, safe_worst, safe_pair = (
                    scan_configuration(
                        center,
                        radius,
                        active_indices,
                        record_stationary=record_stationary,
                        complete_static_scan=not moving,
                    )
                )
                if status == "safe":
                    if inherited_worst < safe_worst:
                        cell_worst = inherited_worst
                        cell_pair = inherited_pair
                    else:
                        cell_worst = safe_worst
                        cell_pair = safe_pair
                    if cell_worst < state.worst_certified_clearance:
                        state.worst_certified_clearance = cell_worst
                        state.worst_pair = cell_pair
                    continue
                if status == "violation":
                    # Surface a penetrating endpoint collision immediately when a
                    # cell only observed a positive margin violation.
                    if (
                        moving
                        and violation is not None
                        and float(cast(float, violation["distance_m"])) >= 0.0
                    ):
                        target_corner = (prefix_fraction,) * len(moving)
                        violation_corners = list(touching_corners(intervals))
                        if target_corner not in violation_corners:
                            violation_corners.insert(0, target_corner)
                        corner_active = (
                            moving_pair_indices
                            if stationary_certified
                            else all_pair_indices
                        )
                        probe_corners(
                            violation_corners, corner_active, preserve_violation=True
                        )
                    sweep_status = "violation"
                    break
                if status != "uncertain":
                    sweep_status = status
                    break

                if inherited_worst < safe_worst:
                    next_worst = inherited_worst
                    next_pair = inherited_pair
                else:
                    next_worst = safe_worst
                    next_pair = safe_pair

                # Probe corners incident to deeply uncertain or terminal cells using
                # only the remaining uncertain pairs (all other pairs are already
                # certified safe on the entire cell, including those corners).
                if moving and (depth >= minimum_depth + 1 or depth >= max_depth):
                    corners = touching_corners(intervals)
                    if corners:
                        corner_status = probe_corners(corners, uncertain_indices)
                        if corner_status != "safe":
                            sweep_status = corner_status
                            break

                if depth >= max_depth:
                    unresolved = uncertain_ev
                    sweep_status = "unresolved"
                    break

                if moving_count == 2:
                    (lower0, upper0), (lower1, upper1) = intervals
                    middle0 = 0.5 * (lower0 + upper0)
                    middle1 = 0.5 * (lower1 + upper1)
                    first0 = (lower0, middle0)
                    second0 = (middle0, upper0)
                    first1 = (lower1, middle1)
                    second1 = (middle1, upper1)
                    child_intervals = (
                        (first0, first1),
                        (first0, second1),
                        (second0, first1),
                        (second0, second1),
                    )
                    for child in child_intervals:
                        if not (
                            child[0][0] < prefix_fraction
                            and child[1][0] < prefix_fraction
                        ):
                            continue
                        next_level_cells.append(
                            (child, uncertain_indices, next_worst, next_pair)
                        )
                else:
                    choices = []
                    for lower, upper in intervals:
                        middle = 0.5 * (lower + upper)
                        choices.append(((lower, middle), (middle, upper)))
                    for children in product(*choices):
                        child = tuple(tuple(part) for part in children)
                        if moving and not all(
                            lower < prefix_fraction for lower, _ in child
                        ):
                            continue
                        next_level_cells.append(
                            (child, uncertain_indices, next_worst, next_pair)
                        )
            level_cells = next_level_cells
            depth += 1

        # Escape re-certification uses a lowered effective margin whose value comes
        # from the exact static configuration. The adaptive cell certificate can be
        # less tight near that boundary, so explicitly probe the target corner before
        # calling a lowered-margin sweep clear. This keeps the escape comparison
        # anchored at both ends of the linearly interpolated command rather than only
        # at aggregate cell bounds.
        if (
            sweep_status == "safe"
            and clearance_margin_override_m is not None
            and moving
        ):
            if state.configuration_checks >= safety_config.max_configuration_checks:
                budget_reason = "configuration_check_budget_exhausted"
                sweep_status = "budget"
            else:
                target_parameters = {arm_id: prefix_fraction for arm_id in moving}
                corner_status, _, _, _, _ = scan_configuration(
                    target_parameters, zero_radii, all_pair_indices
                )
                if corner_status != "safe":
                    sweep_status = corner_status

        if sweep_status == "unresolved" and budget_reason is None:
            budget_reason = "sweep_uncertainty_unresolved"
        evaluated_substeps = 1 << deepest_level

        hardware_assumptions = [
            "the xArm controller remains inside the certified joint-interpolation envelope",
            "mirror feedback is fresh and synchronized immediately before dispatch",
        ]
        model_evidence: dict[str, object] = {
            "collision_model": {
                "geometry": "compiled_mjcf_collision_geoms",
                "pairs": "moving_arm_links_and_gripper_vs_environment_or_other_arm",
                "pair_count": len(geometry_checked.pairs),
                "distance": "mujoco_mj_geomDistance_with_oriented_aabb_broadphase",
                "same_arm_self_collision": "out_of_scope",
                "gripper_motion_model": safety_config.gripper_motion_model,
                "gripper_envelope": {
                    "construction": "sampled_equality_coupled_four_bar_surface_projections_plus_lever_slack",
                    "opening_range_rad": [0.0, XARM_GRIPPER_DRIVER_TRAVEL_RAD],
                    "opening_samples": XARM_GRIPPER_ENVELOPE_SAMPLES,
                    "applies_to": "full_travel_envelope",
                },
            },
            "joint_trajectory_model": {
                "interpolation": "linear_in_actuated_arm_joint_positions",
                "synchronization": "cartesian_product_of_independent_arm_cell_indices",
                "prefix_fraction": float(prefix_fraction),
                "fraction_space": "joint_linear",
                "substeps_evaluated": evaluated_substeps,
                "initial_sweep_substeps": safety_config.initial_sweep_substeps,
                "max_sweep_substeps": (1 << max_depth)
                if moving
                else safety_config.max_sweep_substeps,
            },
            "hardware_assumptions": hardware_assumptions,
            "collision_margin_m": safety_config.collision_margin_m,
            "effective_collision_margin_m": margin,
            "configuration_checks": state.configuration_checks,
            "distance_queries": state.distance_queries,
            "scan_cache_hits": self.scan_cache_hits,
            "session_configuration_checks": self.total_configuration_checks,
            "session_distance_queries": self.total_distance_queries,
            "minimum_certified_clearance_m": None
            if state.worst_certified_clearance == float("inf")
            else float(state.worst_certified_clearance),
            "worst_pair": state.worst_pair,
        }
        if self.workspace_path_endpoint_fk_evaluations:
            model_evidence["session_workspace_path_endpoint_fk_evaluations"] = (
                self.workspace_path_endpoint_fk_evaluations
            )
            model_evidence["session_workspace_path_interval_evaluations"] = (
                self.workspace_path_interval_evaluations
            )
        if safety_config.gripper_motion_model == "fixed_at_snapshot":
            hardware_assumptions.append(
                "dispatcher has verified that all grippers remain fixed at their snapshot openings"
            )
        elif use_settled_bound:
            hardware_assumptions.append(
                "free-space rollout validation: both grippers remain within the explicit 0.75 mm per-geom displacement allowance until arm commands are replaced"
            )
        elif safety_config.gripper_motion_model == "full_travel_envelope":
            hardware_assumptions.append(
                "gripper joints remain on the compiled equality-coupled four-bar opening branch"
            )

        if unsupported:
            model_evidence.update({"stage": "distance_query", "error": unsupported})
            return batch(
                "reject",
                "unsupported_collision_geometry",
                model_evidence,
                {arm_id: "unsupported_collision_geometry" for arm_id in targets},
                prefix_solutions,
                target_details,
            )
        if violation:
            model_evidence.update(
                {"stage": "swept_collision", "collision_pair": violation}
            )
            involved = {violation.get("arm1"), violation.get("arm2")}
            return batch(
                "reject",
                "path_clearance_violation",
                model_evidence,
                {
                    arm_id: "path_clearance_violation"
                    if arm_id in involved
                    else "batch_rejected_by_other_arm"
                    for arm_id in targets
                },
                prefix_solutions,
                target_details,
            )
        if budget_reason:
            model_evidence.update(
                {
                    "stage": "adaptive_sweep",
                    "unresolved_pair": unresolved,
                    "fail_closed": True,
                }
            )
            return batch(
                "reject",
                budget_reason,
                model_evidence,
                {arm_id: budget_reason for arm_id in targets},
                prefix_solutions,
                target_details,
            )

        if sweep_status != "safe":
            reason = budget_reason or "sweep_uncertainty_unresolved"
            model_evidence.update(
                {
                    "stage": "adaptive_sweep",
                    "sweep_status": sweep_status,
                    "unresolved_pair": unresolved,
                    "fail_closed": True,
                }
            )
            return batch(
                "reject",
                reason,
                model_evidence,
                {arm_id: reason for arm_id in targets},
                prefix_solutions,
                target_details,
            )

        model_evidence["stage"] = "adaptive_sweep"
        return batch(
            "clear",
            "",
            model_evidence,
            {arm_id: "" for arm_id in targets},
            prefix_solutions,
            target_details,
        )


def inspect_xarm_batch_with_session(
    mirror: XArmMirrorModel,
    targets: Mapping[str, Pose],
    safety_config: XArmSafetyConfig | None,
    *,
    clearance_margin_override_m: float | None = None,
    ik_seeds: Mapping[str, Sequence[float]] | None = None,
) -> tuple[XArmBatchInspection, XArmBatchCertificationSession]:
    """Inspect the full target while exposing its scoped nested session."""
    session = XArmBatchCertificationSession(
        mirror, targets, safety_config, ik_seeds=ik_seeds
    )
    inspection = session.inspect_prefix(
        1.0, clearance_margin_override_m=clearance_margin_override_m
    )
    return inspection, session


def inspect_xarm_batch(
    mirror: XArmMirrorModel,
    targets: Mapping[str, Pose],
    safety_config: XArmSafetyConfig | None,
    *,
    clearance_margin_override_m: float | None = None,
    ik_seeds: Mapping[str, Sequence[float]] | None = None,
) -> XArmBatchInspection:
    """Inspect all requested arm targets on one synchronized mirror snapshot.

    The collision certificate covers every configuration in a tensor product of
    independent per-arm linear joint interpolation cells. Cells are adaptively
    subdivided whenever the conservative rotational displacement bound cannot
    establish the configured clearance. Failure to resolve that uncertainty is
    a rejection, never an approval.
    """
    inspection, _ = inspect_xarm_batch_with_session(
        mirror,
        targets,
        safety_config,
        clearance_margin_override_m=clearance_margin_override_m,
        ik_seeds=ik_seeds,
    )
    return inspection
