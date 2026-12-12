"""Observation freshness and tracking supervision shared by all control paths."""

from __future__ import annotations

from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import BodyState, Pose


def measurement_status(
    state: BodyState | None,
    reference_ns: int,
    clock_id: str,
    clock_epoch: int,
    limits: dict,
) -> dict:
    result = {
        "status": "ok",
        "reason": "",
        "fresh": True,
        "age_ns": None,
        "observed_time_ns": None,
        "available_time_ns": None,
        "clock_id": None,
        "clock_epoch": None,
    }
    if state is None:
        result.update(status="missing", reason="missing_measurement", fresh=False)
        return result
    result.update(
        observed_time_ns=state.observed_time_ns,
        available_time_ns=state.available_time_ns,
        clock_id=state.clock_id,
        clock_epoch=state.clock_epoch,
    )
    if state.validity != "valid":
        result.update(
            status="invalid",
            reason=state.reason or "invalid_measurement",
            fresh=False,
        )
    elif state.origin not in {"measured", "simulated_measurement"}:
        result.update(
            status="invalid_origin",
            reason="measurement_origin_invalid",
            fresh=False,
        )
    elif state.observed_time_ns is None or state.available_time_ns is None:
        result.update(
            status="unknown_time", reason="measurement_time_unknown", fresh=False
        )
    elif not state.clock_id:
        result.update(
            status="unknown_clock", reason="measurement_clock_unknown", fresh=False
        )
    elif state.clock_id != clock_id:
        result.update(
            status="foreign_clock", reason="foreign_measurement_clock", fresh=False
        )
    elif state.clock_epoch is None:
        result.update(
            status="unknown_epoch", reason="measurement_epoch_unknown", fresh=False
        )
    elif state.clock_epoch != clock_epoch:
        result.update(
            status="epoch_mismatch", reason="measurement_epoch_mismatch", fresh=False
        )
    elif state.observed_time_ns > reference_ns:
        result.update(status="future", reason="future_measurement", fresh=False)
    elif state.available_time_ns > reference_ns:
        result.update(
            status="not_yet_available",
            reason="measurement_not_yet_available",
            fresh=False,
        )
    else:
        age = reference_ns - state.observed_time_ns
        result["age_ns"] = age
        if age > limits["max_measurement_age_ns"]:
            result.update(status="stale", reason="stale_measurement", fresh=False)
    return result


def _pose_error(reference: Pose, measured: Pose) -> tuple[float, float]:
    position = float(
        np.linalg.norm(np.asarray(measured.position) - np.asarray(reference.position))
    )
    rotation = cast(
        Rotation,
        Rotation.from_quat(measured.quaternion_xyzw)
        * Rotation.from_quat(reference.quaternion_xyzw).inv(),
    )
    return position, float(rotation.magnitude())


def tracking_payload(
    status: dict,
    reference: Pose | None,
    reference_command_id: int | None,
    measured: BodyState | None,
    limits: dict,
) -> dict:
    payload = {
        **status,
        "reference_command_id": reference_command_id,
        "position_error_m": None,
        "orientation_error_rad": None,
        "max_position_error_m": limits["max_position_error_m"],
        "max_orientation_error_rad": limits["max_orientation_error_rad"],
    }
    if reference is not None and measured is not None and status["fresh"]:
        position, orientation = _pose_error(reference, measured.pose)
        payload.update(
            position_error_m=position,
            orientation_error_rad=orientation,
        )
    return payload


def tracking_violation(tracking: dict) -> str:
    position = tracking["position_error_m"]
    orientation = tracking["orientation_error_rad"]
    if position is not None and position > tracking["max_position_error_m"]:
        return "tracking_position_error"
    if orientation is not None and orientation > tracking["max_orientation_error_rad"]:
        return "tracking_orientation_error"
    return ""
