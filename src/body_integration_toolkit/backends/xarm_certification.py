"""Batch certification scoped to one xArm snapshot and target set."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import atan2, isfinite, sqrt
from typing import Any, cast

import mujoco
import numpy as np

from ..bodies.hand import XARM_GRIPPER_DRIVER_TRAVEL_RAD
from ..body_safety import (
    XArmBatchInspection,
    XArmBatchTargetInspection,
    XArmSafetyConfig,
)
from ..contracts import Pose
from .mujoco_quaternion import quaternion_xyzw_from_matrix
from .xarm_geometry import (
    XARM_GRIPPER_ENVELOPE_SAMPLES,
    _geom_name,
    _GripperEnvelope,
    _SafetyModelGeometry,
    _SafetyPair,
    _signed_aabb_distance_lower_bound_values,
    _signed_aabb_distance_lower_bounds,
    _world_aabb_axis_bounds_scalar,
    _world_aabbs,
    prepare_safety_geometry,
)
from .xarm_ik import solve_xarm_tcp_ik
from .xarm_model import XArmMirrorModel
from .xarm_workspace import (
    _axis_violation_amounts,
    _outside_distance,
    _workspace_non_worsening,
    certify_workspace_path,
)

# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)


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
                    path = certify_workspace_path(
                        lambda value, arm=arm_id: (
                            self.tcp_poses_at_fraction(value)[arm].position
                        ),
                        context.deltas[arm_id],
                        binding.reach_bound,
                        fraction,
                        bounds,
                        current_position,
                    )
                    self.workspace_path_endpoint_fk_evaluations += int(
                        path["configuration_checks"]
                    )
                    self.workspace_path_interval_evaluations += int(
                        path.get("interval_evaluations", 0)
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
