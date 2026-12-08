"""Shoulder-mounted Menagerie xArm7 instances, controlled in the torso frame."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import radians, tan
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ...bodies.assets import BodyAssets, resolve_body_assets
from ...bodies.hand import (
    XARM_GRIPPER_DRIVER_TRAVEL_RAD,
    XARM_GRIPPER_PAD_THICKNESS_M,
    HandCommand,
    HandSendResult,
    HandState,
    xarm_ctrl_for_opening,
)
from ...bodies.head_camera import OVERVIEW_GROUP, HeadCameraRig
from ...body_safety import XArmSafetyConfig
from ...contracts import Arm, ArmCommand, ArmCommandResult, BatchSendResult, CameraMount
from ..base import BackendCapabilities, BackendLifecycle, BodyState, Pose, SendResult
from ..batch import (
    control_exception_payload,
    not_sent_arm_result,
    restore_control_interrupt,
    rejected_arm_result,
    validated_arm_commands,
)
from ..xarm_batch import (
    XArmMirrorView,
    gripper_motion_model,
    prepare_batch_geometry,
    prepare_xarm_batch,
    resolve_batch_inspector,
)
from ..xarm_model import (
    HEAD_CAMERA_OFFSETS as _HEAD_CAMERA_OFFSETS,
    XARM_STEP_NS,
    XArmGripperIndices as _GripperIndices,
    XArmIndices as _ArmIndices,
    assemble_xarm_body as _assemble,
    pose_wxyz as _wxyz,
)

if TYPE_CHECKING:
    from mujoco.viewer import Handle


# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)
_STEP_NS = XARM_STEP_NS
_COMMAND_SPACE = "joint_position_rad"


@dataclass(frozen=True)
class _Display:
    handle: Handle
    data: mj.MjData


@dataclass(frozen=True)
class _HeadCapture:
    renderer: mj.Renderer
    data: mj.MjData


class MujocoBackend:
    """Run fixed-step physics; expose the compiled model and live data for inspection."""

    def __init__(
        self,
        arms: Sequence[Arm],
        asset_dir: Path | BodyAssets,
        *,
        head_rig: HeadCameraRig | None = None,
        camera_mounts: Sequence[CameraMount] = (),
        frame_model: str | None = None,
        torso_frame: str = "avatar/torso",
        clock_id: str = "simulation_tick",
        clock_epoch: int = 0,
        batch_inspector=None,
        batch_safety_config=None,
    ):
        if (
            not arms
            or any(not arm.id for arm in arms)
            or len({a.id for a in arms}) != len(arms)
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
        self.model = _assemble(arms, body_assets, head_rig, camera_mounts, frame_model)
        self._head_rig = head_rig
        self._torso_frame = torso_frame
        self._head_capture: _HeadCapture | None = None
        self.data = mj.MjData(self.model)
        self._ik = mj.MjData(self.model)
        self._arms = {arm.id: _ArmIndices.bind(self.model, arm.id) for arm in arms}
        self._hands = {
            arm.id: _GripperIndices.bind(self.model, arm.id)
            for arm in arms
            if arm.gripper is not None
        }
        self._remainder_ns = 0
        self._display: _Display | None = None
        self._clock_id = clock_id
        self._clock_epoch = clock_epoch
        self._lifecycle = BackendLifecycle(tuple(self._arms))
        self._batch_inspector = resolve_batch_inspector(batch_inspector)
        self._batch_safety_config = batch_safety_config
        self._batch_hand_motion_hint: bool | None = None
        self._safety_mirror = XArmMirrorView(
            self.model, self.data, self._arms, self._hands, scratch=self._ik
        )
        self._hand_targets = {
            name: tuple(0.0 for _ in binding.qpos)
            for name, binding in self._hands.items()
        }
        self._hand_stationary_samples = dict.fromkeys(self._hands, 3)
        self._bounded_mode = (
            gripper_motion_model(batch_safety_config) == "bounded_at_snapshot"
        )
        hand_joints = [
            joint
            for joint, body in enumerate(self.model.jnt_bodyid)
            if self._bounded_mode
            and any(body in hand.bodies for hand in self._hands.values())
        ]
        self._finger_qpos = self.model.jnt_qposadr[hand_joints]
        self._finger_dofs = self.model.jnt_dofadr[hand_joints]
        self._quiet_reference = self.data.qpos[self._finger_qpos].copy()
        self._quiet_ns = 0
        self._bounded_arm_writes: set[str] = set()
        for arm in arms:
            binding = self._arms[arm.id]
            q = np.asarray(arm.initial_joints, dtype=float)
            if q.shape != (7,) or not np.all(
                (binding.limits[:, 0] <= q) & (q <= binding.limits[:, 1])
            ):
                raise ValueError(
                    f"{arm.id}: expected seven finite initial joints within model limits"
                )
            self.data.qpos[binding.qpos] = q
        mj.mj_forward(self.model, self.data)
        for name, binding in self._arms.items():
            ctrl = self._hold_controls(binding, self.data)
            if ctrl is None:
                raise ValueError(
                    f"{name}: cannot hold initial pose within actuator limits"
                )
            self.data.ctrl[binding.actuators] = ctrl
            self._set_marker(binding, self._pose(binding))
        mj.mj_forward(self.model, self.data)

    def _pose(self, arm: _ArmIndices) -> Pose:
        position = self.data.site_xpos[arm.tcp]
        rotation = Rotation.from_matrix(self.data.site_xmat[arm.tcp].reshape(3, 3))
        return Pose(tuple(position), tuple(rotation.as_quat()))

    @property
    def lifecycle_state(self) -> str:
        return self._lifecycle.state

    def capabilities(self) -> BackendCapabilities:
        command_spaces = (_COMMAND_SPACE,)
        quantities = ["tcp_pose_xyzw", "joint_positions"]
        if self._hands:
            command_spaces += ("opening_fraction",)
            quantities.append("gripper_opening")
        return BackendCapabilities(
            command_spaces,
            tuple(quantities),
            "synchronous_logical",
            "hold_current_joint_positions",
            True,
            "explicit_prepare_from_fresh_measurement",
        )

    def connect(self) -> None:
        self._lifecycle.connect()

    def prepare(self, target_ids=None) -> None:
        if self._batch_safety_config is not None:
            prepare_batch_geometry(self._safety_mirror, self._batch_inspector)
        self._lifecycle.prepare(target_ids)

    def enable(self, target_ids=None) -> None:
        if self._batch_safety_config is None:
            raise ValueError("body.safety is required before enabling xArm control")
        self._lifecycle.enable(target_ids)

    def hold(self, target_ids=None, *, reason: str) -> None:
        selected = self._lifecycle.hold(target_ids, reason=reason)
        for target in selected:
            arm = self._arms[target]
            ctrl = self._hold_controls(arm, self.data)
            if ctrl is None:
                raise RuntimeError(f"{target}: cannot hold the measured joint state")
            self.data.ctrl[arm.actuators] = ctrl

    def stop(self) -> None:
        self._lifecycle.stop()

    def fault(self, reason: str) -> None:
        self._lifecycle.fault(reason)

    def disconnect(self) -> None:
        try:
            if self._display is not None:
                self._display.handle.close()
                self._display = None
        finally:
            try:
                if self._head_capture is not None:
                    self._head_capture.renderer.close()
                    self._head_capture = None
            finally:
                self._lifecycle.disconnect()

    def observe(self) -> dict[str, BodyState]:
        time_ns = round(self.data.time * 1e9)
        return {
            name: BodyState(
                self._pose(arm),
                tuple(self.data.qpos[arm.qpos]),
                observed_time_ns=time_ns,
                available_time_ns=time_ns,
                clock_id=self._clock_id,
                clock_epoch=self._clock_epoch,
                origin="simulated_measurement",
            )
            for name, arm in self._arms.items()
        }

    def _hand_state(self, hand: _GripperIndices, time_ns: int) -> HandState:
        driver = np.asarray(self.data.qpos[hand.qpos], dtype=float)
        opening = float(
            np.clip(1.0 - driver.mean() / XARM_GRIPPER_DRIVER_TRAVEL_RAD, 0, 1)
        )
        positions = self.data.geom_xpos[hand.pads].reshape(2, 2, 3)
        center = float(
            np.mean(
                [
                    np.linalg.norm(positions[0, index] - positions[1, index])
                    for index in (0, 1)
                ]
            )
        )
        jaw = max(0.0, center - XARM_GRIPPER_PAD_THICKNESS_M)
        return HandState(
            opening,
            jaw,
            center,
            tuple(driver),
            observed_time_ns=time_ns,
            available_time_ns=time_ns,
            clock_id=self._clock_id,
            clock_epoch=self._clock_epoch,
        )

    def observe_hands(self) -> dict[str, HandState]:
        """Measure normalized driver travel and geometric pad separation for each gripper."""
        time_ns = round(self.data.time * 1e9)
        return {
            name: self._hand_state(hand, time_ns) for name, hand in self._hands.items()
        }

    def _update_hand_stationarity(self) -> None:
        for name, hand in self._hands.items():
            target = np.asarray(self._hand_targets[name], dtype=float)
            error = np.max(np.abs(self.data.qpos[hand.qpos] - target))
            velocity = np.max(np.abs(self.data.qvel[hand.dofs]))
            if error < 1e-3 and velocity < 1e-2:
                self._hand_stationary_samples[name] = min(
                    3, self._hand_stationary_samples[name] + 1
                )
            else:
                self._hand_stationary_samples[name] = 0

    def _fixed_hand_rejection(self) -> str:
        moving = [
            name
            for name in self._hands
            if self._hand_stationary_samples.get(name, 0) < 3
        ]
        return "batch_hand_in_flight" if moving else ""

    def set_batch_hand_motion_hint(self, moving: bool) -> None:
        """Use a one-shot caller hint for the next arm batch inspection."""
        if not isinstance(moving, bool):
            raise TypeError("hand motion hint must be a boolean")
        self._batch_hand_motion_hint = moving

    def _hands_are_stationary(self) -> bool:
        return bool(self._hands) and all(
            self._hand_stationary_samples.get(name, 0) >= 3 for name in self._hands
        )

    def _arm_batch_safety_config(self, hand_motion_hint: bool | None):
        config = self._batch_safety_config
        if self._bounded_mode:
            if (
                hand_motion_hint is False
                and self._quiet_ns >= 250_000_000
                and self.data.ncon == 0
                and self._finger_qpos.size
            ):
                return config
            return self._config_for_model("full_travel_envelope")
        if (
            hand_motion_hint is not False
            or gripper_motion_model(config) != "full_travel_envelope"
            or not self._hands_are_stationary()
        ):
            return config
        return self._config_for_model("fixed_at_snapshot")

    def _config_for_model(self, model: str):
        config = self._batch_safety_config
        if isinstance(config, Mapping):
            return {**config, "gripper_motion_model": model}
        if isinstance(config, XArmSafetyConfig):
            return replace(config, gripper_motion_model=model)
        raise TypeError("Unsupported xArm batch safety configuration")

    def _observe_settling_step(self) -> None:
        # Sample every integrated step, including passive hinges. The dwell and
        # speed follow the quiet-tail check in measure_finger_displacement.py.
        position = self.data.qpos[self._finger_qpos]
        if (
            self.data.ncon == 0
            and np.all(np.abs(self.data.qvel[self._finger_dofs]) <= 1e-6)
            and np.all(np.abs(position - self._quiet_reference) <= 2.5e-7)
        ):
            self._quiet_ns += _STEP_NS
        else:
            self._quiet_ns = 0
            self._quiet_reference = position

    def _hand_batch_rejection_reason(self) -> str:
        if not self._hands:
            return ""
        model = gripper_motion_model(self._batch_safety_config)
        if model == "unmodeled":
            return "batch_hand_geometry_unmodeled"
        if model not in {
            "fixed_at_snapshot",
            "full_travel_envelope",
            "bounded_at_snapshot",
        }:
            return "batch_hand_geometry_unknown"
        if model == "fixed_at_snapshot":
            return self._fixed_hand_rejection()
        return ""

    def _stationary_arm_batch_approved(self) -> tuple[bool, str]:
        # Hand-only writes still need the arm batch certificate. Stationary current
        # TCP candidates validate the occupied arm configuration without writing arms.
        commands = tuple(
            ArmCommand(arm_id, self._pose(binding))
            for arm_id, binding in self._arms.items()
        )
        preparation = prepare_xarm_batch(
            commands,
            self._safety_mirror,
            self._batch_inspector,
            self._config_for_model("full_travel_envelope")
            if self._bounded_mode
            else self._batch_safety_config,
        )
        return preparation.write_authorized, preparation.reason

    def send_hand(self, target_id: str, command: HandCommand) -> HandSendResult:
        """Apply an opening-fraction command through the upstream actuator mapping."""
        hand = self._hands.get(target_id)
        if hand is None:
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "xarm_gripper_ctrl_count",
                (),
                "unknown_target",
            )
        if self.lifecycle_state != "RUNNING":
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "xarm_gripper_ctrl",
                (),
                "backend_not_running",
            )
        if target_id in self._lifecycle.target_holds:
            reason = self._lifecycle.target_holds[target_id]
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "xarm_gripper_ctrl",
                (),
                f"target_held:{reason}",
            )
        if command.space != "opening_fraction" or len(command.values) != 1:
            raise ValueError("The xArm gripper accepts one opening_fraction command")
        opening = float(command.values[0])
        hand_reason = self._hand_batch_rejection_reason()
        model = gripper_motion_model(self._batch_safety_config)
        current = self._hand_state(hand, round(self.data.time * 1e9)).opening_fraction
        if (
            not hand_reason
            and model == "fixed_at_snapshot"
            and abs(opening - current) > 1e-9
        ):
            hand_reason = "batch_hand_motion_forbidden"
        target_driver = (1.0 - opening) * XARM_GRIPPER_DRIVER_TRAVEL_RAD
        changed = target_driver != self._hand_targets[target_id][0]
        if self._bounded_arm_writes and changed:
            hand_reason = "bounded_arm_command_in_flight"
        if not hand_reason:
            approved, hand_reason = self._stationary_arm_batch_approved()
            if approved:
                hand_reason = ""
        if hand_reason:
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "xarm_gripper_ctrl",
                (),
                hand_reason,
            )
        ctrl = xarm_ctrl_for_opening(opening)
        lower, upper = hand.ctrl_range
        ctrl = float(np.clip(ctrl, lower, upper))
        self.data.ctrl[hand.actuator] = ctrl
        if changed:
            self._quiet_ns = 0
            self._quiet_reference = self.data.qpos[self._finger_qpos]
        self._hand_targets[target_id] = (target_driver, target_driver)
        self._update_hand_stationarity()
        applied = HandCommand(command.space, command.joint_names, (opening,))
        return HandSendResult(
            applied,
            "opening_fraction",
            (opening,),
            "xarm_gripper_ctrl_count",
            (ctrl,),
        )

    def head_camera_calibration(self) -> dict[str, dict]:
        """Return JSON pinhole calibrations for the installed cameras, without GL.

        T_torso_from_optical maps homogeneous CV optical points into torso metres.
        Intrinsics are in pixels, with integer coordinates at pixel centers.
        Resolution is [width, height]. A backend without a rig returns an empty dict.
        """
        if self._head_rig is None:
            return {}
        calibration = {}
        for name in _HEAD_CAMERA_OFFSETS:
            cam_id = self.model.camera(name).id
            width, height = map(int, self.model.cam_resolution[cam_id])
            focal_px = (height / 2) / tan(radians(self.model.cam_fovy[cam_id]) / 2)
            transform = np.eye(4)
            gl_to_torso = self.data.cam_xmat[cam_id].reshape(3, 3)
            transform[:3, :3] = gl_to_torso * (1, -1, -1)
            transform[:3, 3] = self.data.cam_xpos[cam_id]
            calibration[name] = {
                "housing": self._head_rig.housing,
                "view": "virtual_midpoint"
                if name == "head_center"
                else name.removeprefix("head_"),
                "projection": "rectified_pinhole",
                "parent_frame": self._torso_frame,
                "optical_frame": f"{name}/optical",
                "torso_axes": ["forward", "left", "up"],
                "optical_axes": ["right", "down", "forward"],
                "length_unit": "m",
                "T_torso_from_optical": transform.tolist(),
                "resolution": [width, height],
                "pixel_origin": "top_left_pixel_center",
                "intrinsics": {
                    "fx": focal_px,
                    "fy": focal_px,
                    "cx": (width - 1) / 2,
                    "cy": (height - 1) / 2,
                },
            }
        return calibration

    def capture_head_rgb(self) -> dict[str, np.ndarray]:
        """Render the named pinholes from one snapshot of the current physics state.

        Each view owns a contiguous uint8 [height, width, RGB] array. The first
        capture opens the offscreen renderer. A backend without a rig returns {}.
        """
        rig = self._head_rig
        if rig is None:
            return {}
        if self._head_capture is None:
            data = mj.MjData(self.model)
            renderer = mj.Renderer(self.model, height=rig.height, width=rig.width)
            self._head_capture = _HeadCapture(renderer, data)
        capture = self._head_capture
        mj.mj_copyData(capture.data, self.model, self.data)
        images = {}
        for name in _HEAD_CAMERA_OFFSETS:
            capture.renderer.update_scene(capture.data, camera=name)
            rgb = np.empty((rig.height, rig.width, 3), dtype=np.uint8)
            capture.renderer.render(out=rgb)
            images[name] = rgb
        return images

    def _set_marker(self, arm: _ArmIndices, target: Pose) -> None:
        self.data.mocap_pos[arm.marker] = target.position
        self.data.mocap_quat[arm.marker] = _wxyz(target)

    def _hold_controls(self, arm: _ArmIndices, rest: mj.MjData) -> np.ndarray | None:
        # The Menagerie servos implement kp * (ctrl - q) - kd * qvel on unit-gear hinges.
        # Supply the static gravity torque through those force-limited actuators.
        ids = arm.actuators
        torque = rest.qfrc_bias[arm.dofs]
        ctrl = rest.qpos[arm.qpos] + torque / self.model.actuator_gainprm[ids, 0]
        for values, bounds in (
            (torque, self.model.actuator_forcerange[ids]),
            (ctrl, self.model.actuator_ctrlrange[ids]),
        ):
            if np.any((values < bounds[:, 0]) | (values > bounds[:, 1])):
                return None
        return ctrl

    def _write_arm_batch(
        self, arm: _ArmIndices, target: Pose, ctrl: np.ndarray
    ) -> None:
        """Apply one fully prepared write; tests may fault this narrow hook."""
        self.data.ctrl[arm.actuators] = ctrl
        self._set_marker(arm, target)

    def send_batch(self, commands) -> BatchSendResult:
        hand_motion_hint = self._batch_hand_motion_hint
        self._batch_hand_motion_hint = None
        batch_safety_config = self._arm_batch_safety_config(hand_motion_hint)
        items = validated_arm_commands(commands)
        preflight = []
        for command in items:
            arm = self._arms.get(command.target_id)
            reason = ""
            if arm is None:
                reason = "unknown_target"
            elif self.lifecycle_state != "RUNNING":
                reason = "backend_not_running"
            elif command.target_id in self._lifecycle.target_holds:
                reason = (
                    f"target_held:{self._lifecycle.target_holds[command.target_id]}"
                )
            if reason:
                preflight.append((command, reason))
        if preflight:
            failed_reasons = {id(command): reason for command, reason in preflight}
            results = tuple(
                not_sent_arm_result(
                    command,
                    failed_reasons.get(id(command), "batch_preflight_failed"),
                )
                for command in items
            )
            return BatchSendResult(results, False, "batch_preflight_failed")

        hand_reason = self._hand_batch_rejection_reason()
        if hand_reason:
            results = tuple(
                rejected_arm_result(command, hand_reason) for command in items
            )
            return BatchSendResult(results, False, hand_reason)

        preparation = prepare_xarm_batch(
            items,
            self._safety_mirror,
            self._batch_inspector,
            batch_safety_config,
        )
        if not preparation.write_authorized:
            return BatchSendResult(
                preparation.rejections,
                False,
                preparation.reason,
                preparation.evidence,
            )

        mj.mj_copyData(self._ik, self.model, self.data)
        for command in items:
            binding = self._arms[command.target_id]
            self._ik.qpos[binding.qpos] = preparation.joints[command.target_id]
        mj.mj_forward(self.model, self._ik)
        controls: dict[str, np.ndarray] = {}
        for command in items:
            binding = self._arms[command.target_id]
            ctrl = self._hold_controls(binding, self._ik)
            if ctrl is None:
                results = tuple(
                    not_sent_arm_result(item, "gravity_compensation_limit")
                    for item in items
                )
                return BatchSendResult(
                    results,
                    False,
                    "gravity_compensation_limit",
                    preparation.evidence,
                )
            controls[command.target_id] = ctrl

        results: list[ArmCommandResult] = []
        aborted = False
        abort_reason = ""
        for command in items:
            if aborted:
                results.append(not_sent_arm_result(command, abort_reason))
                continue
            binding = self._arms[command.target_id]
            ctrl = controls[command.target_id]
            evidence = {"batch_inspection": preparation.evidence}
            if gripper_motion_model(batch_safety_config) == "bounded_at_snapshot":
                self._bounded_arm_writes.add(command.target_id)
            try:
                self._write_arm_batch(binding, command.target, ctrl)
            except BaseException as exc:  # noqa: BLE001
                reason = type(exc).__name__
                payload = control_exception_payload(exc)
                results.append(
                    ArmCommandResult(
                        command.target_id,
                        command.command_id,
                        "unknown",
                        reason,
                        SendResult(
                            None,
                            _COMMAND_SPACE,
                            tuple(ctrl),
                            reason,
                            evidence=evidence,
                        ),
                        payload,
                        attempted=True,
                    )
                )
                aborted = True
                abort_reason = "batch_aborted_after_unknown_write"
                continue
            if gripper_motion_model(batch_safety_config) == "full_travel_envelope":
                self._bounded_arm_writes.discard(command.target_id)
            sent = SendResult(
                command.target,
                _COMMAND_SPACE,
                tuple(ctrl),
                evidence=evidence,
            )
            results.append(
                ArmCommandResult(
                    command.target_id,
                    command.command_id,
                    "accepted",
                    "",
                    sent,
                    attempted=True,
                )
            )
        return BatchSendResult(
            tuple(results), True, "", {"batch_inspection": preparation.evidence}
        )

    def send(self, target_id: str, target: Pose) -> SendResult:
        batch = self.send_batch((ArmCommand(target_id, target),))
        result = batch.results[0]
        if result.outcome == "unknown" and result.exception is not None:
            interrupt = restore_control_interrupt(result.exception)
            if interrupt is not None:
                raise interrupt
            raise RuntimeError(result.exception["message"])
        assert result.send_result is not None
        return result.send_result

    def advance(self, dt_ns: int) -> None:
        elapsed = index(dt_ns)
        if elapsed < 0:
            raise ValueError("Physics time cannot move backwards")
        if self.lifecycle_state not in {"READY", "ARMED", "RUNNING", "HOLD"}:
            raise ValueError(f"Physics cannot advance while {self.lifecycle_state}")
        steps, self._remainder_ns = divmod(self._remainder_ns + elapsed, _STEP_NS)
        if steps:
            if self._bounded_mode:
                for _ in range(steps):
                    mj.mj_step(self.model, self.data)
                    self._observe_settling_step()
            else:
                mj.mj_step(self.model, self.data, nstep=steps)
            # mj_step integrates qpos after computing derived fields such as site_xpos.
            mj.mj_forward(self.model, self.data)
        self._update_hand_stationarity()

    @property
    def viewer_is_open(self) -> bool:
        return self._display is not None and self._display.handle.is_running()

    def open_viewer(self) -> bool:
        """Open a passive, isolated display. macOS callers must run under mjpython."""
        from mujoco import viewer

        if self.viewer_is_open:
            return True
        model = copy.copy(self.model)
        data = mj.MjData(model)
        mj.mj_copyData(data, model, self.data)
        handle = viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False
        )
        self._display = _Display(handle, data)
        points = np.array(
            [
                point
                for arm in self._arms.values()
                for point in (self.data.xpos[arm.base], self.data.site_xpos[arm.tcp])
            ]
        )
        with handle.lock():
            handle.cam.lookat[:] = points.mean(axis=0)
            handle.cam.distance = max(1.6, 2.2 * np.ptp(points, axis=0).max())
            overlay = handle.user_scn
            if overlay is not None:
                for geom, (name, arm) in zip(overlay.geoms, self._arms.items()):
                    pos = self.data.xpos[arm.base] + (0, 0, 0.13)
                    mj.mjv_initGeom(
                        geom,
                        mj.mjtGeom.mjGEOM_LABEL,
                        np.zeros(3),
                        pos,
                        np.eye(3).ravel(),
                        np.ones(4, dtype=np.float32),
                    )
                    geom.label = name.encode()[:99].decode(errors="ignore")
                    overlay.ngeom += 1
        return self.sync_viewer()

    def sync_viewer(self, *, status_text: str | None = None) -> bool:
        """Show the current physical state and last accepted targets without advancing time."""
        display = self._display
        if display is None or not display.handle.is_running():
            return False
        with display.handle.lock():
            mj.mj_copyData(display.data, self.model, self.data)
            if self._head_rig is not None and self._head_rig.housing:
                external = display.handle.cam.type != mj.mjtCamera.mjCAMERA_FIXED
                display.handle.opt.geomgroup[OVERVIEW_GROUP] = external
                display.handle.opt.sitegroup[OVERVIEW_GROUP] = external
        if status_text:
            display.handle.set_texts(
                (
                    mj.mjtFont.mjFONT_NORMAL,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    status_text,
                    "",
                )
            )
        else:
            display.handle.clear_texts()
        display.handle.sync(state_only=True)
        return display.handle.is_running()

    def close(self) -> None:
        self.disconnect()
