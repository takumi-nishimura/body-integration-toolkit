"""Workspace limits and adaptive certification of inward joint paths."""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt
from typing import Any

import numpy as np

from ..body_safety import AxisAlignedBounds

_WORKSPACE_ESCAPE_TOLERANCE_M = 1e-12
_WORKSPACE_PATH_MAX_DEPTH = 8
# Each mixed second derivative of the revolute chain has at most two unit
# cross-product terms acting on a moment arm no longer than the chain reach;
# diagonal derivatives have one. The factor therefore conservatively covers
# the ordered-pair expansion and floating-point evaluation.
_WORKSPACE_PATH_ACCELERATION_MARGIN = 2.0
_WORKSPACE_PATH_ENDPOINT_ROUNDOFF_M = 1e-15


def _axis_violation_amounts(
    bounds: AxisAlignedBounds, position: tuple[float, float, float]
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
    bounds: AxisAlignedBounds,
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


def certify_workspace_path(
    position_for_fraction: Callable[[float], tuple[float, float, float]],
    delta: np.ndarray,
    reach_bound: float,
    fraction: float,
    bounds: AxisAlignedBounds,
    current_position: tuple[float, float, float],
) -> dict[str, Any]:
    """Certify non-worsening workspace violation along one joint-linear prefix.

    The certificate uses exact forward kinematics at adaptive interval endpoints.
    Within an interval it compares the linearly interpolated endpoint margins
    with a conservative second-derivative bound for the TCP path. Subdivision
    is fail-closed: an unresolved interval rejects the candidate rather than
    treating endpoint improvement as proof of path improvement.
    """
    current_amounts = _axis_violation_amounts(bounds, current_position)
    lower = tuple(
        lo - amounts[0] - _WORKSPACE_ESCAPE_TOLERANCE_M
        for lo, amounts in zip(bounds.minimum, current_amounts, strict=True)
    )
    upper = tuple(
        hi + amounts[1] + _WORKSPACE_ESCAPE_TOLERANCE_M
        for hi, amounts in zip(bounds.maximum, current_amounts, strict=True)
    )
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
        * float(reach_bound)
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
        return position_for_fraction(float(value))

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
        return certify_interval(middle, end, middle_position, end_position, depth + 1)

    start_position = position_at(0.0)
    end_position = position_at(fraction)
    result = certify_interval(0.0, float(fraction), start_position, end_position, 0)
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
