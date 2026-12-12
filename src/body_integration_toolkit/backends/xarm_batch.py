"""Adapter boundary for geometry-owned batch xArm target inspection."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from inspect import Parameter, signature
from math import isfinite
from typing import Any

import numpy as np

from ..contracts import ArmCommand, ArmCommandResult, Pose
from .batch import rejected_arm_result
from .mujoco_quaternion import quaternion_xyzw_from_matrix

# Rejection reasons caused by swept-path clearance or an operational workspace
# boundary, where executing a shorter prefix of the same motion can still certify.
# Inverse-kinematic non-convergence is included only as a Cartesian boundary
# condition: every scaled candidate is still solved and collision-certified in
# full, while configuration and geometry-contract failures are never scaled.
_SCALABLE_REASONS = frozenset(
    {
        "path_clearance_violation",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
        "tcp_outside_workspace_bounds",
        "ik_no_convergence",
    }
)
_JOINT_SPACE_SCALABLE_REASONS = frozenset(
    {
        "path_clearance_violation",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
    }
)
# Bisection iterations for the largest certifiable motion fraction. Five
# iterations resolve the fraction to 1/32 of the commanded displacement; every
# candidate is verified by a full certification, so correctness never depends
# on the search, only the fraction's optimality does.
_SCALING_ITERATIONS = 5
# Escape certificates may be at most 0.05 mm worse than the already-violating
# static certificate. The path certificate is conservative because broadphase
# AABBs and swept-cell displacement bounds do not exactly reproduce the static
# narrowphase value, so requiring exact equality would reject even zero motion:
# in the trapped keyboard regression its zero-motion lower bound is about
# 40 micrometres below the exact static clearance. This tolerance is 0.25% of
# the 20 mm safety margin, just above that numerical/certification slack. A
# 1/32 prefix of a full 4 mm inward keyboard step is 0.125 mm in TCP space and
# measurably deeper than the static pose, so the tolerance cannot be used as
# permission to penetrate further.
_ESCAPE_CLEARANCE_TOLERANCE_M = 5e-5


def _current_tcp_pose(mirror, arm_id: str) -> Pose:
    """Read one arm's TCP pose straight from the synchronized mirror state."""
    arm = mirror.arms[arm_id]
    position = mirror.data.site_xpos[arm.tcp]
    quaternion = quaternion_xyzw_from_matrix(
        mirror.data.site_xmat[arm.tcp].reshape(3, 3)
    )
    px, py, pz = (float(v) for v in position)
    return Pose((px, py, pz), quaternion)


def _scaled_pose(origin: Pose, target: Pose, fraction: float) -> Pose:
    """Interpolate between two TCP poses in Cartesian space and rotation."""
    p0 = np.asarray(origin.position, dtype=float)
    p1 = np.asarray(target.position, dtype=float)
    sx, sy, sz = (float(v) for v in p0 + fraction * (p1 - p0))
    position = (sx, sy, sz)
    q0 = np.asarray(origin.quaternion_xyzw, dtype=float)
    q1 = np.asarray(target.quaternion_xyzw, dtype=float)
    norm0 = float(np.linalg.norm(q0))
    norm1 = float(np.linalg.norm(q1))
    if norm0 == 0.0 or norm1 == 0.0:
        raise ValueError("orientation quaternion must be nonzero")
    q0 = q0 / norm0
    q1 = q1 / norm1
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if np.array_equal(q0, q1):
        interpolated = q0
    elif dot > 0.9995:
        interpolated = q0 + fraction * (q1 - q0)
    else:
        theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
        sin_theta = float(np.sin(theta))
        interpolated = (
            np.sin((1.0 - fraction) * theta) / sin_theta * q0
            + np.sin(fraction * theta) / sin_theta * q1
        )
    interpolated = interpolated / np.linalg.norm(interpolated)
    qx, qy, qz, qw = (float(v) for v in interpolated)
    return Pose(position, (qx, qy, qz, qw))


@dataclass
class XArmMirrorView:
    """Structural mirror facade exposed by the live MuJoCo backend."""

    model: Any
    data: Any
    arms: Any
    grippers: Any
    scratch: Any = None
    _safety_geometry: Any = None

    @property
    def _ik(self):
        """Expose the scratch layout used by the geometry-owned mirror implementation."""
        return self.scratch


@dataclass(frozen=True)
class XArmBatchPreparation:
    """Validated geometry output used before any xArm write."""

    write_authorized: bool
    reason: str
    evidence: dict[str, Any]
    joints: dict[str, tuple[float, ...]]
    rejections: tuple[ArmCommandResult, ...]
    executed_targets: Mapping[str, Any] | None = None


def gripper_motion_model(safety_config) -> str:
    """Read the geometry-owned hand-motion model without depending on its class."""
    if isinstance(safety_config, Mapping):
        value = safety_config.get("gripper_motion_model")
    else:
        value = getattr(safety_config, "gripper_motion_model", None)
    return value if isinstance(value, str) else "unknown"


def resolve_batch_inspector(explicit=None):
    """Resolve the geometry-owned inspector without hiding its absence."""
    if explicit is not None:
        if not callable(explicit):
            raise TypeError("batch_inspector must be callable")
        return explicit
    try:
        from . import xarm_certification
    except ImportError:
        return None
    inspector = getattr(xarm_certification, "inspect_xarm_batch", None)
    return inspector if callable(inspector) else None


def prepare_batch_geometry(mirror, inspector) -> None:
    """Precompute geometry for the built-in inspector before enabling motion."""
    if inspector is None:
        return
    from . import xarm_certification

    if inspector is getattr(xarm_certification, "inspect_xarm_batch", None):
        from .xarm_geometry import prepare_safety_geometry

        prepare_safety_geometry(mirror)


def _field(container: Any, name: str, default: Any = None) -> Any:
    if isinstance(container, dict):
        return container.get(name, default)
    return getattr(container, name, default)


def _failure(
    commands: tuple[ArmCommand, ...],
    reason: str,
    evidence: dict[str, Any],
) -> XArmBatchPreparation:
    return XArmBatchPreparation(
        False,
        reason,
        evidence,
        {},
        tuple(
            rejected_arm_result(command, reason, evidence=evidence)
            for command in commands
        ),
    )


def _inspection_clear(raw) -> bool:
    """Return whether one raw inspector result is a complete clear verdict."""
    clear = _field(raw, "status") == "clear" and not _field(raw, "reason", "")
    if clear:
        arms = _field(raw, "arms") or {}
        clear = not any(_field(entry, "reason", "") for entry in arms.values())
    return bool(clear)


def _supports_margin_override(inspector) -> bool:
    """Check the optional production-inspector keyword without invoking it."""
    try:
        parameters = signature(inspector).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "clearance_margin_override_m"
        or parameter.kind is Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _supports_ik_seeds(inspector) -> bool:
    """Check the optional production-inspector keyword without invoking it."""
    try:
        parameters = signature(inspector).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "ik_seeds" or parameter.kind is Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _optional_inspection(
    inspector,
    mirror,
    targets,
    safety_config,
    *,
    margin_override_m: float | None = None,
    ik_seeds=None,
):
    """Inspect one optional escape candidate, failing closed on inspector errors."""
    if margin_override_m is not None and not _supports_margin_override(inspector):
        return None
    kwargs = {}
    if margin_override_m is not None:
        kwargs["clearance_margin_override_m"] = margin_override_m
    if ik_seeds is not None and _supports_ik_seeds(inspector):
        kwargs["ik_seeds"] = ik_seeds
    try:
        return inspector(mirror, targets, safety_config, **kwargs)
    except Exception:  # noqa: BLE001 - an optional candidate is simply not certified.
        return None


def _static_reference_from_inspection(static_raw):
    """Extract the exact aggregate static clearance from one zero-motion verdict."""
    if static_raw is None or _field(static_raw, "reason", "") != (
        "path_clearance_violation"
    ):
        return None
    evidence = dict(_field(static_raw, "evidence", {}) or {})
    value = evidence.get("minimum_certified_clearance_m")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        return None
    return float(value), evidence


def _static_escape_reference(inspector, mirror, currents, safety_config):
    """Return the exact aggregate static clearance when the current pose violates."""
    static_raw = _optional_inspection(inspector, mirror, currents, safety_config)
    return _static_reference_from_inspection(static_raw)


def _joint_prefix_search(
    session,
    *,
    margin_override_m: float | None = None,
) -> tuple[float, Any | None]:
    """Run the session-owned nested bisection, with failure meaning no certificate."""
    try:
        return session.search_joint_prefix(
            iterations=_SCALING_ITERATIONS,
            clearance_margin_override_m=margin_override_m,
        )
    except Exception:  # noqa: BLE001 - an uncertified candidate is simply not executed.
        return 0.0, None


def _successful_ik_seeds(raw) -> dict[str, tuple[float, ...]]:
    seeds = {}
    arms = _field(raw, "arms", {}) or {}
    if not isinstance(arms, Mapping):
        return seeds
    for arm_id, entry in arms.items():
        try:
            values = tuple(
                float(v) for v in (_field(entry, "joint_positions", ()) or ())
            )
        except Exception:  # noqa: BLE001 - malformed custom evidence provides no seed.
            values = ()
        if len(values) == 7 and np.all(np.isfinite(values)):
            seeds[arm_id] = values
    return seeds


def _certified_fraction_search(
    inspector,
    mirror,
    currents,
    targets,
    safety_config,
    *,
    margin_override_m: float | None = None,
    initial_inspection=None,
) -> tuple[float, Any | None]:
    """Find the largest bisection fraction certified by one inspection mode."""
    low, high = 0.0, 1.0
    fraction = 0.0
    certified_raw = None
    ik_seeds = (
        _successful_ik_seeds(initial_inspection)
        if initial_inspection is not None
        else {}
    )
    for _ in range(_SCALING_ITERATIONS):
        mid = 0.5 * (low + high)
        scaled_targets = {
            arm_id: _scaled_pose(currents[arm_id], targets[arm_id], mid)
            for arm_id in targets
        }
        candidate = _optional_inspection(
            inspector,
            mirror,
            scaled_targets,
            safety_config,
            margin_override_m=margin_override_m,
            ik_seeds=ik_seeds,
        )
        if candidate is not None:
            ik_seeds.update(_successful_ik_seeds(candidate))
        if candidate is not None and _inspection_clear(candidate):
            fraction = mid
            certified_raw = candidate
            low = mid
        else:
            high = mid
    return fraction, certified_raw


def prepare_xarm_batch(
    commands: tuple[ArmCommand, ...],
    mirror,
    inspector,
    safety_config,
) -> XArmBatchPreparation:
    """Invoke the geometry inspector once and validate its complete contract."""
    base_evidence: dict[str, Any] = {
        "implementation": "shared_xarm_batch_geometry",
        "inspected_targets": [command.target_id for command in commands],
    }
    if inspector is None:
        return _failure(
            commands,
            "batch_geometry_unavailable",
            {
                **base_evidence,
                "detail": "backends.xarm_certification.inspect_xarm_batch missing",
            },
        )
    if safety_config is None:
        return _failure(
            commands,
            "batch_safety_unavailable",
            {**base_evidence, "detail": "body.safety is missing"},
        )
    try:
        body_safety = importlib.import_module("body_integration_toolkit.body_safety")
    except ImportError:
        safety_type = None
    else:
        safety_type = getattr(body_safety, "XArmSafetyConfig", None)
    production_inspector = resolve_batch_inspector()
    if (
        safety_type is not None
        and inspector is production_inspector
        and not isinstance(safety_config, safety_type)
    ):
        return _failure(
            commands,
            "batch_safety_invalid",
            {
                **base_evidence,
                "detail": "batch safety config is not an XArmSafetyConfig",
            },
        )
    targets = {command.target_id: command.target for command in commands}
    certification_session = None
    try:
        if inspector is production_inspector:
            from . import xarm_certification

            raw, certification_session = (
                xarm_certification.inspect_xarm_batch_with_session(
                    mirror, targets, safety_config
                )
            )
        else:
            raw = inspector(mirror, targets, safety_config)
    except Exception as exc:  # noqa: BLE001 - geometry failure must fail closed.
        return _failure(
            commands,
            "batch_geometry_error",
            {
                **base_evidence,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )

    scaling: dict[str, Any] | None = None
    escape: dict[str, Any] | None = None
    if _field(raw, "reason", "") in _SCALABLE_REASONS:
        # The full motion failed its clearance certificate. Execute the largest
        # certifiable prefix instead of discarding the whole command: every
        # candidate fraction is verified by a complete inspection, so the
        # executed motion is always certified, never approximate.
        currents = {arm_id: _current_tcp_pose(mirror, arm_id) for arm_id in targets}
        original_evidence = dict(_field(raw, "evidence", {}) or {})
        original_reason = _field(raw, "reason", "")
        use_joint_space = (
            original_reason in _JOINT_SPACE_SCALABLE_REASONS
            and certification_session is not None
            and certification_session.has_joint_endpoints()
        )
        if use_joint_space:
            assert certification_session is not None
            try:
                zero_motion = certification_session.inspect_zero_motion()
            except Exception:  # noqa: BLE001 - no static reference is certified.
                zero_motion = None
            static_reference = _static_reference_from_inspection(zero_motion)
        else:
            static_reference = _static_escape_reference(
                inspector, mirror, currents, safety_config
            )
        if static_reference is None:
            if use_joint_space:
                fraction, scaled_raw = _joint_prefix_search(certification_session)
            else:
                fraction, scaled_raw = _certified_fraction_search(
                    inspector,
                    mirror,
                    currents,
                    targets,
                    safety_config,
                    initial_inspection=raw,
                )
            certificate = "margin_certified"
            escape_margin = None
        else:
            # In violation, the aggregate comparison is the only sound one exposed
            # by the sweep inspector: it certifies one worst clearance over all
            # collision pairs, not a per-pair map. Re-certifying the path with the
            # effective margin set just below that aggregate static minimum proves
            # that every pair on every swept cell stays no worse within tolerance.
            static_clearance, static_evidence = static_reference
            escape_margin = static_clearance - _ESCAPE_CLEARANCE_TOLERANCE_M
            if use_joint_space:
                assert certification_session is not None
                try:
                    full_escape = certification_session.inspect_prefix(
                        1.0, clearance_margin_override_m=escape_margin
                    )
                except Exception:  # noqa: BLE001 - the full escape is not certified.
                    full_escape = None
            else:
                full_escape = _optional_inspection(
                    inspector,
                    mirror,
                    targets,
                    safety_config,
                    margin_override_m=escape_margin,
                )
            if full_escape is not None and _inspection_clear(full_escape):
                fraction, scaled_raw = 1.0, full_escape
            elif use_joint_space:
                fraction, scaled_raw = _joint_prefix_search(
                    certification_session, margin_override_m=escape_margin
                )
            else:
                fraction, scaled_raw = _certified_fraction_search(
                    inspector,
                    mirror,
                    currents,
                    targets,
                    safety_config,
                    margin_override_m=escape_margin,
                    initial_inspection=raw,
                )
            certificate = "escape_non_worsening"
            if scaled_raw is not None:
                escape = {
                    "kind": "non_worsening",
                    "comparison": "aggregate_minimum",
                    "static_certified_clearance_m": static_clearance,
                    "tolerance_m": _ESCAPE_CLEARANCE_TOLERANCE_M,
                    "escape_margin_m": escape_margin,
                    "static_collision_pair": static_evidence.get("collision_pair"),
                    "standard_reason": original_reason,
                    "standard_collision_pair": original_evidence.get("collision_pair"),
                }
        fraction_space = "joint_linear" if use_joint_space else "cartesian_tcp"
        scaling = {
            "original_reason": original_reason,
            "original_evidence": original_evidence,
            "fraction": fraction,
            "iterations": _SCALING_ITERATIONS,
            "search": "bisection_joint_interpolation"
            if use_joint_space
            else "bisection_tcp_interpolation",
            "fraction_space": fraction_space,
            "certificate": certificate,
        }
        if use_joint_space:
            assert certification_session is not None
            scaling["certification_workload"] = certification_session.workload()
            scaling["nested_certification"] = {
                "session": "single_mirror_snapshot_target_endpoint",
                "cache_scope": "current_batch_only",
            }
        if escape_margin is not None:
            scaling["escape_margin_m"] = escape_margin
        if scaled_raw is not None:
            raw = scaled_raw

    try:
        status = _field(raw, "status")
        batch_reason = _field(raw, "reason", "") or ""
        batch_evidence = dict(_field(raw, "evidence", {}) or {})
        arms = _field(raw, "arms")
        if not isinstance(status, str) or not status:
            raise ValueError("batch status missing")
        if not isinstance(arms, Mapping) or set(arms) != set(targets):
            raise ValueError("batch arm coverage mismatch")
        reasons: dict[str, str] = {}
        arm_evidence = {}
        joints = {}
        for arm_id in targets:
            entry = arms[arm_id]
            reason = _field(entry, "reason", "") or ""
            evidence = dict(_field(entry, "evidence", {}) or {})
            values = tuple(
                float(v) for v in (_field(entry, "joint_positions", ()) or ())
            )
            if not isinstance(reason, str) or not isinstance(batch_reason, str):
                raise TypeError("invalid batch inspection reason")
            reasons[arm_id] = reason
            arm_evidence[arm_id] = evidence
            joints[arm_id] = values
    except Exception as exc:  # noqa: BLE001 - invalid geometry evidence must fail closed.
        return _failure(
            commands,
            "batch_geometry_invalid",
            {
                **base_evidence,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )

    evidence = {
        **base_evidence,
        "batch": batch_evidence,
        "batch_status": status,
        "arms": arm_evidence,
    }
    if scaling is not None:
        evidence["motion_scaling"] = scaling
    clear = status == "clear" and not batch_reason and not any(reasons.values())
    if clear:
        if escape is None:
            evidence["acceptance"] = {"kind": "margin_certified"}
        else:
            escape["path_certified_clearance_m"] = batch_evidence.get(
                "minimum_certified_clearance_m"
            )
            evidence["escape_acceptance"] = escape
            evidence["acceptance"] = {
                "kind": "escape_non_worsening",
                "margin_certified": False,
            }
    if clear:
        for arm_id, values in joints.items():
            if len(values) != 7 or not np.all(np.isfinite(values)):
                return _failure(
                    commands,
                    "batch_geometry_invalid",
                    {
                        **evidence,
                        "error": {
                            "type": "ValueError",
                            "message": f"{arm_id}: clear batch needs seven finite joints",
                        },
                    },
                )
        executed = None
        if scaling is not None:
            scaling_fraction = float(scaling["fraction"])
            if scaling.get("fraction_space") == "joint_linear":
                assert certification_session is not None
                executed = certification_session.tcp_poses_at_fraction(scaling_fraction)
                if set(executed) != set(targets):
                    return _failure(
                        commands,
                        "batch_geometry_invalid",
                        {
                            **evidence,
                            "error": {
                                "type": "ValueError",
                                "message": "joint-space prefix forward kinematics incomplete",
                            },
                        },
                    )
            else:
                executed = {
                    arm_id: _scaled_pose(
                        currents[arm_id], targets[arm_id], scaling_fraction
                    )
                    for arm_id in targets
                }
        return XArmBatchPreparation(True, "", evidence, joints, (), executed)

    reason = batch_reason or ("" if status == "clear" else status) or "batch_rejected"
    rejections = []
    for command in commands:
        arm_reason = reasons[command.target_id] or reason
        rejections.append(
            rejected_arm_result(
                command,
                arm_reason,
                evidence={
                    "collision_guard": {
                        "decision": "reject",
                        "prediction": evidence,
                    }
                },
            )
        )
    return XArmBatchPreparation(False, reason, evidence, {}, tuple(rejections))
