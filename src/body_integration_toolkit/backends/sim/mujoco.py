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
    rejected_arm_result,
    restore_control_interrupt,
    validated_arm_commands,
)
from ..mujoco_quaternion import quaternion_xyzw_from_matrix
from ..xarm_batch import (
    XArmMirrorView,
    gripper_motion_model,
    prepare_batch_geometry,
    prepare_xarm_batch,
    resolve_batch_inspector,
)
from ..xarm_geometry import (
    _collision_geom,
    _joint_lever_bound,
    bounded_gripper_displacement_budget_m,
)
from ..xarm_ik import solve_xarm_tcp_ik
from ..xarm_model import HEAD_CAMERA_OFFSETS as _HEAD_CAMERA_OFFSETS
from ..xarm_model import XARM_STEP_NS
from ..xarm_model import XArmGripperIndices as _GripperIndices
from ..xarm_model import XArmIndices as _ArmIndices
from ..xarm_model import assemble_xarm_body as _assemble
from ..xarm_model import pose_wxyz as _wxyz

if TYPE_CHECKING:
    from mujoco.viewer import Handle


# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)
_STEP_NS = XARM_STEP_NS
_COMMAND_SPACE = "joint_position_rad"
# Completion tolerances for the bounded-certification rollout. The exposure of a
# certified sweep ends when the arm has effectively stopped moving, not when it
# converges to machine precision: any remaining travel toward the target stays
# inside the certified sweep, and residual finger drift past this point is the
# decaying creep tail bounded far below the 20 mm collision margin. A tighter
# 1e-4 criterion never holds within the horizon even for 2 mm teleop steps, so
# it disabled bounded certification entirely without improving coverage.
_BOUNDED_ARRIVAL_POSITION_RAD = 5e-3
_BOUNDED_ARRIVAL_VELOCITY_RAD_S = 2e-2
_BOUNDED_ARRIVAL_HOLD_NS = 20_000_000
_BOUNDED_ENTRY_GATE_CHECKS = (
    "hand_motion_hint_false",
    "no_deferred_hands",
    "hand_settled",
    "no_contacts",
    "finger_geometry_available",
    "finger_speed_within_limit",
)
_BOUNDED_FULL_RETRY_REASONS = frozenset(
    {
        "path_clearance_violation",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
        "tcp_outside_workspace_bounds",
        "ik_no_convergence",
    }
)
# These per-arm receipts mean only that the arm was not independently evaluated
# after another arm's operational batch rejection. Keep the certification retry
# taxonomy separate from the controller's broader rebase taxonomy so a future
# controller-operational reason cannot silently authorize a fallback retry.
_BOUNDED_FULL_RETRY_COMPANION_REASONS = frozenset(
    {
        "batch_rejected_by_other_arm",
        "batch_not_evaluated_after_bounds_reject",
    }
)
_BOUNDED_FULL_RETRY_PER_ARM_REASONS = (
    _BOUNDED_FULL_RETRY_REASONS | _BOUNDED_FULL_RETRY_COMPANION_REASONS
)


def _bounded_rejection_full_retryable(preparation) -> bool:
    if preparation.reason not in _BOUNDED_FULL_RETRY_REASONS:
        return False
    rejections = preparation.rejections
    if not rejections:
        return False
    return all(
        rejection.reason in _BOUNDED_FULL_RETRY_PER_ARM_REASONS
        for rejection in rejections
    )


@dataclass(frozen=True)
class _ArrivalPrediction:
    arrival_ns: int | None
    failure_stage: str = ""
    failure_reason: str = ""


@dataclass(frozen=True)
class _BoundedRolloutDiagnostic:
    valid: bool
    stage: str = ""
    reason: str = ""
    target_id: str | None = None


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
        # Effective compensated servo, measured with scripts/measure_arm_step_response.py.
        # Keep the pinned MJCF, gear, armature and both actuator limits intact.
        for arm_indices in self._arms.values():
            ids, dofs = arm_indices.actuators, arm_indices.dofs
            kp = np.array([6000, 6000, 4000, 4000, 4000, 3200, 3200])
            # At 180 deg/s the effective viscous resistance balances twice
            # the effort limit (drive plus gravity of a statically holdable load).
            damping = np.ceil(2 * self.model.actuator_forcerange[ids, 1] / np.pi)
            self.model.dof_frictionloss[dofs] = 0
            self.model.dof_damping[dofs] = damping
            self.model.actuator_gainprm[ids, 0] = kp
            self.model.actuator_biasprm[ids, 1] = -kp
            self.model.actuator_biasprm[ids, 2] = -(0.033 * kp - damping)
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
        self._last_hand_change_ns: dict[str, int] = cast(
            dict[str, int],
            dict.fromkeys(self._hands, round(self.data.time * 1e9)),
        )
        self._deferred_hands: set[str] = set()
        # None represents an ambiguous write and can only be replaced by a known write.
        self._bounded_arm_writes: dict[str, tuple[float, ...] | None] = {}
        if self._bounded_mode:
            self._bind_finger_speed_gate(batch_safety_config)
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
        quaternion = quaternion_xyzw_from_matrix(
            self.data.site_xmat[arm.tcp].reshape(3, 3)
        )
        return Pose(tuple(position), quaternion)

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
            self._deferred_hands.discard(target)
            if target in self._bounded_arm_writes:
                self._bounded_arm_writes[target] = tuple(self.data.qpos[arm.qpos])

    def stop(self) -> None:
        self._lifecycle.stop()

    def fault(self, reason: str) -> None:
        self._lifecycle.fault(reason)
        self._deferred_hands.clear()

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

    def _bind_finger_speed_gate(self, config) -> None:
        if isinstance(config, Mapping):
            self._settle_time_ns = config.get(
                "settle_time_ns", XArmSafetyConfig.settle_time_ns
            )
            self._bounded_window_ns = config.get(
                "bounded_window_ns", XArmSafetyConfig.bounded_window_ns
            )
            cap = config.get(
                "max_finger_surface_speed_m_s",
                XArmSafetyConfig.max_finger_surface_speed_m_s,
            )
        else:
            self._settle_time_ns = config.settle_time_ns
            self._bounded_window_ns = config.bounded_window_ns
            cap = config.max_finger_surface_speed_m_s
        if (
            type(self._settle_time_ns) is not int
            or self._settle_time_ns < 0
            or type(self._bounded_window_ns) is not int
            or self._bounded_window_ns <= 0
            or (
                cap is not None
                and (isinstance(cap, bool) or not np.isfinite(cap) or cap <= 0)
            )
        ):
            raise ValueError("Invalid bounded gripper settling configuration")
        bodies = {body for hand in self._hands.values() for body in hand.bodies}
        joints = [j for j, body in enumerate(self.model.jnt_bodyid) if body in bodies]
        self._finger_dofs = self.model.jnt_dofadr[joints]
        self._finger_qpos = self.model.jnt_qposadr[joints]
        levers, budgets = [], []
        for geom, body in enumerate(self.model.geom_bodyid):
            if body not in bodies or not _collision_geom(self.model, geom):
                continue
            budget = bounded_gripper_displacement_budget_m(self.model, geom)
            if budget is not None:
                # Sum the speed bounds of the finger hinges only. Arm rigid-body
                # motion does not spend the base-relative displacement budget.
                levers.append(
                    [_joint_lever_bound(self.model, joint, geom) for joint in joints]
                )
                budgets.append(budget)
        self._finger_levers = np.asarray(levers)
        self._finger_budgets = np.asarray(budgets)
        self._finger_speed_limits = self._finger_budgets / (
            self._bounded_window_ns * 1e-9
        )
        if cap is not None:
            self._finger_speed_limits = np.minimum(cap, self._finger_speed_limits)
        # Retain the scalar minimum as diagnostic information; the gate itself
        # compares every geom with its own budget rather than the global minimum.
        self._finger_speed_limit = (
            float(np.min(self._finger_speed_limits))
            if self._finger_speed_limits.size
            else 0.0
        )

    def _bounded_entry_gate(
        self, hand_motion_hint: bool | None
    ) -> tuple[bool, dict[str, Any]]:
        """Measure the bounded-mode entry gate without changing its decision."""
        now_ns = round(self.data.time * 1e9)
        last_change_ns = (
            max(self._last_hand_change_ns.values())
            if self._last_hand_change_ns
            else None
        )
        time_since_change_ns = (
            now_ns - last_change_ns if last_change_ns is not None else None
        )
        geometry_available = bool(self._finger_levers.size)
        measured_at_max_ratio_m_s = None
        limit_at_max_ratio_m_s = None
        max_ratio = None
        speed_within_limit = False
        if geometry_available:
            measured = self._finger_levers @ np.abs(self.data.qvel[self._finger_dofs])
            speed_within_limit = bool(np.all(measured <= self._finger_speed_limits))
            if np.all(np.isfinite(measured)):
                ratios = measured / self._finger_speed_limits
                worst = int(np.argmax(ratios))
                measured_at_max_ratio_m_s = float(measured[worst])
                limit_at_max_ratio_m_s = float(self._finger_speed_limits[worst])
                max_ratio = float(ratios[worst])
        checks = {
            "hand_motion_hint_false": hand_motion_hint is False,
            "no_deferred_hands": not self._deferred_hands,
            "hand_settled": time_since_change_ns is not None
            and time_since_change_ns >= self._settle_time_ns,
            "no_contacts": self.data.ncon == 0,
            "finger_geometry_available": geometry_available,
            "finger_speed_within_limit": speed_within_limit,
        }
        failed_conditions = [
            name for name in _BOUNDED_ENTRY_GATE_CHECKS if not checks[name]
        ]
        eligible = not failed_conditions
        evidence = {
            "hand_motion_hint": hand_motion_hint,
            "deferred_hands": sorted(self._deferred_hands),
            "time_since_last_hand_change_ns": time_since_change_ns,
            "settle_time_ns": self._settle_time_ns,
            "ncon": int(self.data.ncon),
            "finger_speed_gate": {
                "measured_at_max_ratio_m_s": measured_at_max_ratio_m_s,
                "limit_at_max_ratio_m_s": limit_at_max_ratio_m_s,
                "max_ratio": max_ratio,
                "within_limit": speed_within_limit,
            },
            "entry_gate": {
                "selected_full_travel_envelope": not eligible,
                "failed_conditions": failed_conditions,
            },
        }
        return eligible, evidence

    def _arm_batch_safety_selection(self, hand_motion_hint: bool | None):
        config = self._batch_safety_config
        if self._bounded_mode:
            eligible, evidence = self._bounded_entry_gate(hand_motion_hint)
            if eligible:
                return config, evidence
            return self._config_for_model("full_travel_envelope"), evidence
        if (
            hand_motion_hint is not False
            or gripper_motion_model(config) != "full_travel_envelope"
            or not self._hands_are_stationary()
        ):
            return config, None
        return self._config_for_model("fixed_at_snapshot"), None

    def _arm_batch_safety_config(self, hand_motion_hint: bool | None):
        config, _ = self._arm_batch_safety_selection(hand_motion_hint)
        return config

    def _config_for_model(self, model: str):
        config = self._batch_safety_config
        if isinstance(config, Mapping):
            return {**config, "gripper_motion_model": model}
        if isinstance(config, XArmSafetyConfig):
            return replace(config, gripper_motion_model=model)
        raise TypeError("Unsupported xArm batch safety configuration")

    def _bounded_arm_remaining_ns(self) -> int | None:
        """Predict arrival under the live servo controls; None means beyond the deferral horizon or unknown."""
        if not self._bounded_arm_writes:
            return 0
        if any(goal is None for goal in self._bounded_arm_writes.values()):
            return None
        mj.mj_copyData(self._ik, self.model, self.data)
        return self._predict_arm_arrival_ns(
            self._bounded_arm_writes, max(250_000_000, self._bounded_window_ns)
        )

    def _predict_arm_arrival(
        self, goals, horizon_ns: int, *, check_fingers: bool = False
    ) -> _ArrivalPrediction:
        """Roll candidate controls forward and classify any failure narrowly."""
        bindings = [self._arms[name] for name in goals]
        qpos = np.concatenate([arm.qpos for arm in bindings])
        dofs = np.concatenate([arm.dofs for arm in bindings])
        target = np.concatenate(list(goals.values()))
        # UFACTORY specifies 180 deg/s. Distance / maximum speed is only a
        # lower bound; the simulated position servo can take much longer.
        if np.max(np.abs(target - self._ik.qpos[qpos])) > np.pi * horizon_ns * 1e-9:
            return _ArrivalPrediction(
                None, "arrival_rollout", "target_speed_lower_bound_exceeds_window"
            )
        arrival = None
        rollout = self._ik
        positions, velocities = rollout.qpos, rollout.qvel
        if check_fingers:
            finger_reference = self.data.qpos[self._finger_qpos]
        for elapsed in range(0, horizon_ns + 1, _STEP_NS):
            if check_fingers:
                if self._ik.ncon:
                    return _ArrivalPrediction(
                        None, "arrival_rollout", "contact_during_rollout"
                    )
                displacement = self._finger_levers @ np.abs(
                    positions[self._finger_qpos] - finger_reference
                )
                if not (displacement <= self._finger_budgets).all():
                    return _ArrivalPrediction(
                        None,
                        "arrival_rollout",
                        "finger_displacement_budget_exceeded",
                    )
            if (
                np.abs(positions[qpos] - target).max() <= _BOUNDED_ARRIVAL_POSITION_RAD
                and np.abs(velocities[dofs]).max() <= _BOUNDED_ARRIVAL_VELOCITY_RAD_S
            ):
                if not check_fingers:
                    return _ArrivalPrediction(elapsed)
                if arrival is None:
                    arrival = elapsed
            else:
                arrival = None
            if elapsed + _STEP_NS <= horizon_ns:
                mj.mj_step(self.model, self._ik)
        if (
            check_fingers
            and arrival is not None
            and horizon_ns - arrival < _BOUNDED_ARRIVAL_HOLD_NS
        ):
            return _ArrivalPrediction(
                None, "arrival_rollout", "insufficient_stable_hold_within_window"
            )
        if check_fingers and arrival is not None:
            mj.mj_forward(self.model, self._ik)
            if self._ik.ncon:
                return _ArrivalPrediction(
                    None, "arrival_rollout", "contact_at_certified_arrival"
                )
        if arrival is None:
            return _ArrivalPrediction(
                None, "arrival_rollout", "no_stable_arrival_within_window"
            )
        return _ArrivalPrediction(arrival)

    def _predict_arm_arrival_ns(
        self, goals, horizon_ns: int, *, check_fingers: bool = False
    ) -> int | None:
        """Roll the candidate servo controls forward without advancing the live clock."""
        return self._predict_arm_arrival(
            goals, horizon_ns, check_fingers=check_fingers
        ).arrival_ns

    def _controls_for_joints(self, joints) -> dict[str, np.ndarray] | None:
        mj.mj_copyData(self._ik, self.model, self.data)
        for name, goal in joints.items():
            self._ik.qpos[self._arms[name].qpos] = goal
        mj.mj_forward(self.model, self._ik)
        controls = {}
        for name in joints:
            ctrl = self._hold_controls(self._arms[name], self._ik)
            if ctrl is None:
                return None
            controls[name] = ctrl
        return controls

    @staticmethod
    def _rollout_evidence(
        attempted: bool, diagnostic: _BoundedRolloutDiagnostic | None = None
    ) -> dict[str, Any]:
        evidence = {
            "attempted": attempted,
            "failed": bool(
                attempted and diagnostic is not None and not diagnostic.valid
            ),
        }
        if attempted and diagnostic is not None and not diagnostic.valid:
            evidence["stage"] = diagnostic.stage
            evidence["reason"] = diagnostic.reason
            if diagnostic.target_id is not None:
                evidence["target_id"] = diagnostic.target_id
        return evidence

    @staticmethod
    def _bounded_attempt_evidence(preparation) -> dict[str, Any]:
        evidence = {
            "attempted": True,
            "write_authorized": preparation.write_authorized,
        }
        if preparation.reason:
            evidence["reason"] = preparation.reason
        scaling = preparation.evidence.get("motion_scaling")
        if isinstance(scaling, Mapping):
            for key in (
                "certificate",
                "fraction",
                "original_reason",
                "fraction_space",
                "search",
                "iterations",
                "escape_margin_m",
            ):
                if key in scaling:
                    evidence[key] = scaling[key]
        escape = preparation.evidence.get("escape_acceptance")
        if isinstance(escape, Mapping):
            escape_summary = {}
            for key in (
                "kind",
                "comparison",
                "static_certified_clearance_m",
                "tolerance_m",
                "escape_margin_m",
                "path_certified_clearance_m",
                "standard_reason",
            ):
                if key in escape:
                    escape_summary[key] = escape[key]
            if escape_summary:
                evidence["escape_acceptance"] = escape_summary
        return evidence

    def _prepare_full_envelope_fallback(self, items, trigger, bounded_evidence):
        batch_safety_config = self._config_for_model("full_travel_envelope")
        preparation = prepare_xarm_batch(
            items,
            self._safety_mirror,
            self._batch_inspector,
            batch_safety_config,
        )
        if bounded_evidence is not None:
            fallback = {
                "attempted": True,
                "trigger": trigger,
                "write_authorized": preparation.write_authorized,
            }
            if preparation.reason:
                fallback["reason"] = preparation.reason
            bounded_evidence["full_envelope_fallback"] = fallback
        return batch_safety_config, preparation

    def _window_candidate_diagnostic(self, items):
        """Solve and roll out the unscaled endpoint as a diagnostic helper."""
        goals = {}
        for command in items:
            arm = self._arms[command.target_id]
            if not solve_xarm_tcp_ik(
                self.model, self.data, self._ik, arm, command.target
            ):
                return None, _BoundedRolloutDiagnostic(
                    False, "ik", "ik_no_convergence", command.target_id
                )
            goals[command.target_id] = tuple(self._ik.qpos[arm.qpos])
        diagnostic = self._rollout_diagnostic(goals)
        if diagnostic.valid:
            return goals, diagnostic
        return None, diagnostic

    def _rollout_diagnostic(self, goals) -> _BoundedRolloutDiagnostic:
        """Check one joint-goal set's arrival and finger drift on a rollout."""
        controls = self._controls_for_joints(goals)
        if controls is None:
            return _BoundedRolloutDiagnostic(
                False, "gravity_compensation", "gravity_compensation_limit"
            )
        mj.mj_copyData(self._ik, self.model, self.data)
        for name, ctrl in controls.items():
            self._ik.ctrl[self._arms[name].actuators] = ctrl
        prediction = self._predict_arm_arrival(
            goals, self._bounded_window_ns, check_fingers=True
        )
        if prediction.arrival_ns is None:
            return _BoundedRolloutDiagnostic(
                False, prediction.failure_stage, prediction.failure_reason
            )
        return _BoundedRolloutDiagnostic(True)

    def _rollout_validated(self, goals) -> bool:
        return self._rollout_diagnostic(goals).valid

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
        self._deferred_hands.discard(target_id)
        if self._bounded_arm_writes and changed:
            remaining = self._bounded_arm_remaining_ns()
            if remaining is None:
                hand_reason = "bounded_arm_command_in_flight"
            elif remaining:
                self._deferred_hands.add(target_id)
                return HandSendResult(
                    None,
                    "opening_fraction",
                    (),
                    "xarm_gripper_ctrl",
                    (),
                    "bounded_arm_command_deferred",
                    round(self.data.time * 1e9) + remaining,
                )
        if not hand_reason and changed:
            # Only a changed opening can alter future gripper motion. Rewriting
            # the same actuator target is a no-op, so repeating the stationary-arm
            # certificate cannot strengthen or weaken any existing certificate.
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
            self._last_hand_change_ns[target_id] = round(self.data.time * 1e9)
            self._bounded_arm_writes.clear()
        self._hand_targets[target_id] = (target_driver, target_driver)
        if not self._bounded_mode:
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
        batch_safety_config, bounded_evidence = self._arm_batch_safety_selection(
            hand_motion_hint
        )
        if bounded_evidence is not None:
            bounded_evidence["schema_version"] = 2
            bounded_evidence["bounded_attempt"] = {
                "attempted": False,
                "write_authorized": False,
            }
            bounded_evidence["certified_window_candidate"] = self._rollout_evidence(
                False
            )
            bounded_evidence["full_envelope_fallback"] = {
                "attempted": False,
                "trigger": None,
                "write_authorized": False,
            }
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

        if gripper_motion_model(batch_safety_config) == "bounded_at_snapshot":
            preparation = prepare_xarm_batch(
                items,
                self._safety_mirror,
                self._batch_inspector,
                batch_safety_config,
            )
            if bounded_evidence is not None:
                bounded_evidence["bounded_attempt"] = self._bounded_attempt_evidence(
                    preparation
                )
            if preparation.write_authorized:
                certified_rollout = self._rollout_diagnostic(preparation.joints)
                if bounded_evidence is not None:
                    bounded_evidence["certified_window_candidate"] = (
                        self._rollout_evidence(True, certified_rollout)
                    )
                if not certified_rollout.valid:
                    batch_safety_config, preparation = (
                        self._prepare_full_envelope_fallback(
                            items, "certified_rollout_failed", bounded_evidence
                        )
                    )
            elif _bounded_rejection_full_retryable(preparation):
                batch_safety_config, preparation = self._prepare_full_envelope_fallback(
                    items, "bounded_preparation_rejected", bounded_evidence
                )
            else:
                if bounded_evidence is not None:
                    bounded_evidence["full_envelope_fallback"] = {
                        "attempted": False,
                        "trigger": "bounded_preparation_rejected",
                        "write_authorized": False,
                        "skipped_reason": "non_retriable_rejection",
                    }
        elif bounded_evidence is not None:
            batch_safety_config, preparation = self._prepare_full_envelope_fallback(
                items, "entry_gate", bounded_evidence
            )
        else:
            preparation = prepare_xarm_batch(
                items,
                self._safety_mirror,
                self._batch_inspector,
                batch_safety_config,
            )
        if bounded_evidence is not None:
            bounded_evidence["selected_gripper_motion_model"] = gripper_motion_model(
                batch_safety_config
            )
            preparation.evidence["bounded_fallback"] = bounded_evidence
        if not preparation.write_authorized:
            return BatchSendResult(
                preparation.rejections,
                False,
                preparation.reason,
                preparation.evidence,
            )

        controls = self._controls_for_joints(preparation.joints)
        if controls is None:
            results = tuple(
                not_sent_arm_result(item, "gravity_compensation_limit")
                for item in items
            )
            return BatchSendResult(
                results, False, "gravity_compensation_limit", preparation.evidence
            )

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
            executed_target = command.target
            if preparation.executed_targets is not None:
                executed_target = preparation.executed_targets.get(
                    command.target_id, command.target
                )
            try:
                self._write_arm_batch(binding, executed_target, ctrl)
            except BaseException as exc:  # noqa: BLE001
                if (
                    gripper_motion_model(batch_safety_config) == "bounded_at_snapshot"
                    or command.target_id in self._bounded_arm_writes
                ):
                    self._bounded_arm_writes[command.target_id] = None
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
            if gripper_motion_model(batch_safety_config) == "bounded_at_snapshot":
                self._bounded_arm_writes[command.target_id] = preparation.joints[
                    command.target_id
                ]
            else:
                self._bounded_arm_writes.pop(command.target_id, None)
            sent = SendResult(
                executed_target,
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
            mj.mj_step(self.model, self.data, nstep=steps)
            # mj_step integrates qpos after computing derived fields such as site_xpos.
            mj.mj_forward(self.model, self.data)
        if not self._bounded_mode:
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
