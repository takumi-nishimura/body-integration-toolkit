"""Device-free control and recording shared by direct and dora execution."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns, sleep
from typing import Any, cast

import numpy as np
from scipy.spatial.transform import Rotation

from .backends.base import raise_or_note_cleanup
from .body_safety import RETRIABLE_REJECTION_REASONS
from .backends.batch import control_exception_payload, restore_control_interrupt
from .backends.mock import MockBackend
from .bodies.assets import BodyAssets, ensure_body_assets
from .bodies.hand import (
    XARM_GRIPPER_OPENING_CONVENTION,
    XARM_GRIPPER_OPENING_UNIT,
    trigger_input,
)
from .capture import capture_head_views, capture_manifest, configured_capture_every
from .contracts import (
    ArmCommand,
    ArmCommandResult,
    BatchSendResult,
    BodyBackend,
    BodyState,
    Pose,
    SendResult,
)
from .controllers.base import Controller
from .controllers.operation_feel import OperationFeelConfig, OperationFeelShaper
from .controllers.tracking_admittance import TrackingAdmittance
from .controllers.weighted_fusion import Decision, Sample, WeightedFusion
from .provenance import DataflowCapture, controller_identity, make_manifest
from .recording import SessionError, SessionWriter
from .scenario import Experiment, retarget
from .trials import (
    TRIAL_BOUNDARY,
    episode_end_record,
    episode_summary,
    session_end_record,
)


_TRACKING_ADMITTANCE_EXIT_HOLD_NS = 100_000_000
_TRACKING_ADMITTANCE_PROGRESS_TIMEOUT_NS = 200_000_000


class ControlExecutionError(RuntimeError):
    """A logged backend or lifecycle fault made the session unsafe to continue."""

    def __init__(self, fault: dict):
        operation = fault.get("operation", "control")
        message = fault.get("message", "unknown backend fault")
        super().__init__(f"{operation} failed: {message}")
        self.fault = fault


def samples_for_controller(raw: dict) -> dict[str, Sample]:
    samples = {}
    fields = (
        "operator_id",
        "source_epoch",
        "sequence",
        "session_time_ns",
        "available_time_ns",
    )
    for who, record in raw.items():
        pose = record["pose"]
        samples[who] = Sample(
            **{key: record[key] for key in fields},
            pose=Pose(**pose) if pose is not None else None,
        )
    return samples


def open_backend(
    ex: Experiment,
    backend: str,
    assets: Path | BodyAssets,
    *,
    clock_id: str = "simulation_tick",
    clock_epoch: int = 0,
) -> BodyBackend:
    if backend == "mock":
        return MockBackend(ex.body.arms, clock_id=clock_id, clock_epoch=clock_epoch)
    if backend != "mujoco" or set(ex.body.model_ids.values()) != {"xarm7"}:
        raise ValueError("Expected a configured mock or xArm7 MuJoCo backend")
    model = ex.body.models["xarm7"]
    if model["joint_names"] != [f"joint{i}" for i in range(1, 8)]:
        raise ValueError("The xArm7 joint order must be joint1 through joint7")
    if (model["base_frame"], model["tcp_frame"]) != ("link_base", "attachment_site"):
        raise ValueError("The xArm7 frame mapping must match the loaded model")
    for part in ex.body.camera_mounts:
        if part.model_ref != "lite6":
            raise ValueError(f"Unsupported camera mount model: {part.model_ref}")
        neck = ex.body.models[part.model_ref]
        if neck["joint_names"] != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("The Lite 6 joint order must be joint1 through joint6")
        if (neck["base_frame"], neck["tcp_frame"]) != ("link_base", "attachment_site"):
            raise ValueError("The Lite 6 frame mapping must match the loaded model")

    from .backends.sim.mujoco import MujocoBackend

    return MujocoBackend(
        ex.body.arms,
        assets,
        head_rig=ex.head_camera,
        camera_mounts=ex.body.camera_mounts,
        frame_model=ex.body.frame_model,
        torso_frame=ex.body.root_frame,
        clock_id=clock_id,
        clock_epoch=clock_epoch,
        **(
            {"batch_safety_config": getattr(ex.body, "safety")}
            if getattr(ex.body, "safety", None) is not None
            else {}
        ),
    )


def _mark_backend_fault(
    body: BodyBackend, exc: BaseException
) -> list[tuple[str, BaseException]]:
    try:
        if body.lifecycle_state != "FAULT":
            body.fault(f"{type(exc).__name__}: {exc}")
    except BaseException as fault_exc:  # noqa: BLE001
        return [("fault marking", fault_exc)]
    return []


def _cleanup_backend(body: BodyBackend) -> list[tuple[str, BaseException]]:
    cleanup_errors: list[tuple[str, BaseException]] = []
    if body.lifecycle_state not in {"STOPPED", "DISCONNECTED"}:
        try:
            body.stop()
        except BaseException as exc:  # noqa: BLE001
            cleanup_errors.append(("stop", exc))
    try:
        body.disconnect()
    except BaseException as exc:  # noqa: BLE001
        cleanup_errors.append(("disconnect", exc))
    return cleanup_errors


@contextmanager
def backend_lifecycle(body: BodyBackend) -> Generator[BodyBackend]:
    """Connect and prepare a backend, then stop and disconnect it on every exit."""
    primary: BaseException | None = None
    fault_errors: list[tuple[str, BaseException]] = []
    try:
        try:
            body.connect()
            body.prepare()
            yield body
        except BaseException as exc:
            primary = exc
            fault_errors = _mark_backend_fault(body, exc)
            raise
    finally:
        raise_or_note_cleanup(fault_errors + _cleanup_backend(body), primary)


@contextmanager
def recorded_control_session(
    body: BodyBackend,
    output: Path,
    manifest: dict,
    *,
    sealed_files: dict[str, bytes] | None = None,
    configure: Callable[[BodyBackend], None] | None = None,
    queue_capacity: int = 256,
) -> Generator[tuple[BodyBackend, SessionWriter, Callable[[], None]], None, None]:
    """Own backend and recording shutdown order for one control session.

    The manifest is completed after connect/prepare so it can include measured
    initial state. Backend stop and disconnect are settled inside the writer's
    context, so their failure invalidates the receipt instead of following a
    premature complete receipt.
    """
    primary: BaseException | None = None
    fault_errors: list[tuple[str, BaseException]] = []
    cleaned = False

    def close_with_primary(primary_error: BaseException | None) -> None:
        nonlocal cleaned
        if cleaned:
            return
        cleanup_errors = _cleanup_backend(body)
        cleaned = True
        raise_or_note_cleanup(fault_errors + cleanup_errors, primary_error)

    def close_backend() -> None:
        """Stop and disconnect once, before the recording receipt is finalized."""
        close_with_primary(None)

    try:
        try:
            body.connect()
            body.prepare()
            manifest["backend_capabilities"] = asdict(body.capabilities())
            manifest["lifecycle_contract"] = [
                "connect",
                "prepare",
                "record",
                "enable",
                "hold_on_fault",
                "explicit_prepare",
                "stop",
                "disconnect",
            ]
            manifest["initial_state"] = {
                arm: asdict(state) for arm, state in body.observe().items()
            }
            initial_hands = _hand_states(body)
            if initial_hands:
                manifest["initial_hands"] = {
                    arm: asdict(state) for arm, state in initial_hands.items()
                }
            if configure is not None:
                configure(body)
            with SessionWriter(
                output,
                manifest,
                sealed_files=sealed_files,
                queue_capacity=queue_capacity,
            ) as writer:
                try:
                    yield body, writer, close_backend
                except BaseException as exc:
                    primary = exc
                    fault_errors = _mark_backend_fault(body, exc)
                    raise
                finally:
                    close_with_primary(primary)
        except BaseException as exc:
            if primary is None:
                primary = exc
                fault_errors = _mark_backend_fault(body, exc)
            raise
    finally:
        close_with_primary(primary)


def rearm_requested(frame: dict, arm: str, *, held: bool = False) -> bool:
    return any(
        event["kind"] == "rearm"
        and arm in event["targets"]
        and (event.get("target_selection") != "held" or held)
        for event in frame.get("events", [])
    )


def decide(
    controller: Controller,
    arm: str,
    frame: dict,
    mapped: dict,
    measured: Pose | None,
    *,
    rearm: bool | None = None,
    rebased_operators: set[str] | None = None,
) -> Decision:
    if rearm is None:
        rearm = rearm_requested(frame, arm)
    if rearm:
        controller.reset()
    for operator in sorted(rebased_operators or ()):
        controller.note_input_rebase(operator)
    return controller.propose(
        frame["time_ns"],
        samples_for_controller(mapped[arm]),
        frame["weights"][arm],
        measured,
        decision_ns=frame["decision_ns"],
    )


def raise_if_control_fault(record: dict) -> None:
    fault = record.get("control_fault")
    if fault is None:
        return
    stop_failure = fault.get("stop_failure")
    interrupt = restore_control_interrupt(
        {
            "message": "control interrupted",
            **fault,
            "type": fault.get("exception_type"),
        }
    )
    if interrupt is not None:
        if stop_failure is not None:
            interrupt.add_note(stop_failure["message"])
        raise interrupt
    if stop_failure is not None:
        interrupt = restore_control_interrupt(stop_failure)
        if interrupt is not None:
            target_id = fault.get("target_id")
            result = (
                record.get("targets", {}).get(target_id, {}).get("command_result")
                if fault.get("operation") == "send"
                else None
            )
            message = fault["message"]
            if result is not None:
                reason = result["reason"]
                interrupt.add_note(f"{target_id}: {result['outcome']}: {reason}")
                if message != reason:
                    interrupt.add_note(message)
            else:
                interrupt.add_note(f"{fault['operation']}: {message}")
            raise interrupt
    raise ControlExecutionError(fault)


def _fault(operation: str, exc: BaseException, frame: dict, arm: str | None) -> dict:
    return _fault_from_payload(operation, control_exception_payload(exc), frame, arm)


def _fault_from_payload(
    operation: str, payload: dict, frame: dict, arm: str | None
) -> dict:
    return {
        **{key: value for key, value in payload.items() if key != "type"},
        "operation": operation,
        "target_id": arm,
        "exception_type": payload["type"],
        "episode_id": frame.get("episode_id"),
        "tick": frame.get("tick"),
        "time_ns": frame.get("time_ns"),
    }


def _measurement_status(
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


def _tracking_payload(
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


def _tracking_violation(tracking: dict) -> str:
    position = tracking["position_error_m"]
    orientation = tracking["orientation_error_rad"]
    if position is not None and position > tracking["max_position_error_m"]:
        return "tracking_position_error"
    if orientation is not None and orientation > tracking["max_orientation_error_rad"]:
        return "tracking_orientation_error"
    return ""


def _not_sent(frame: dict, arm: str, reason: str, command_id: int | None) -> dict:
    return {
        "command_id": command_id,
        "target_id": arm,
        "attempt_tick": frame["tick"],
        "time_ns": frame["time_ns"],
        "decision_ns": frame["decision_ns"],
        "attempted": False,
        "outcome": "not_sent",
        "reason": reason,
        "accepted_target": None,
        "command_space": None,
        "sent_values": None,
        "sent_time_ns": None,
        "exception": None,
    }


def _send_payload(
    frame: dict,
    arm: str,
    command_id: int,
    result: SendResult | None,
    outcome: str,
    reason: str,
    exception: Mapping | None,
    *,
    attempted: bool = True,
) -> dict:
    fields = asdict(result) if result is not None else {}
    accepted = fields.get("accepted_target")
    payload = {
        "command_id": command_id,
        "target_id": arm,
        "attempt_tick": frame["tick"],
        "time_ns": frame["time_ns"],
        "decision_ns": frame["decision_ns"],
        "attempted": attempted,
        "outcome": outcome,
        "reason": reason,
        "accepted_target": accepted,
        "command_space": fields.get("command_space"),
        "sent_values": fields.get("sent_values"),
        "sent_time_ns": frame["decision_ns"] if outcome == "accepted" else None,
        "exception": exception,
    }
    if fields.get("evidence"):
        payload["evidence"] = fields["evidence"]
    return payload


def _hand_request(
    samples: dict,
    arm: str,
    previous: float | None,
    observed,
) -> tuple[dict, str | None]:
    """Extract one absolute opening request while preserving explicit units and intent."""
    found = []
    for who, sample in samples.get(arm, {}).items():
        if "gripper" in sample:
            found.append((who, sample["gripper"]))
    if len(found) > 1:
        raise ValueError(f"{arm}: multiple gripper opening inputs")
    if found:
        who, payload = found[0]
        if not isinstance(payload, dict):
            raise ValueError(f"{arm}: gripper input must be a mapping")
        opening = payload.get("opening_fraction")
        if (
            not isinstance(opening, int | float)
            or isinstance(opening, bool)
            or not np.isfinite(opening)
            or not 0 <= opening <= 1
        ):
            raise ValueError(f"{arm}: opening_fraction must be finite within [0, 1]")
        if payload.get("unit", XARM_GRIPPER_OPENING_UNIT) != XARM_GRIPPER_OPENING_UNIT:
            raise ValueError(f"{arm}: unsupported gripper opening unit")
        if (
            payload.get("convention", XARM_GRIPPER_OPENING_CONVENTION)
            != XARM_GRIPPER_OPENING_CONVENTION
        ):
            raise ValueError(f"{arm}: unsupported gripper opening convention")
        intent = payload.get("intent", "hold")
        if intent not in {"open", "close", "hold"}:
            raise ValueError(f"{arm}: unsupported gripper intent")
        return {
            "opening_fraction": float(opening),
            "unit": XARM_GRIPPER_OPENING_UNIT,
            "convention": XARM_GRIPPER_OPENING_CONVENTION,
            "intent": intent,
            "rate_fraction_per_s": payload.get("rate_fraction_per_s"),
            "keys": payload.get("keys"),
            "input_present": True,
            "source": {"operator_id": who, "stream_id": f"{who}/{arm}"},
        }, who
    if previous is not None:
        opening = previous
    elif observed is not None:
        opening = observed.opening_fraction
    else:
        opening = 1.0
    return {
        "opening_fraction": float(opening),
        "unit": XARM_GRIPPER_OPENING_UNIT,
        "convention": XARM_GRIPPER_OPENING_CONVENTION,
        "intent": "hold",
        "rate_fraction_per_s": None,
        "keys": None,
        "input_present": False,
        "source": None,
    }, None


def _hand_result_payload(
    frame: dict,
    arm: str,
    result,
    outcome: str,
    reason: str,
    exception: dict | None = None,
) -> dict:
    fields = asdict(result) if result is not None else {}
    return {
        "target_id": arm,
        "attempt_tick": frame["tick"],
        "time_ns": frame["time_ns"],
        "decision_ns": frame["decision_ns"],
        "attempted": result is not None or outcome != "not_sent",
        "outcome": outcome,
        "reason": reason,
        "command_space": fields.get("command_space"),
        "sent_values": fields.get("sent_values"),
        "actuator_space": fields.get("actuator_space"),
        "actuator_values": fields.get("actuator_values"),
        "sent_time_ns": frame["decision_ns"] if outcome == "accepted" else None,
        **(
            {"retry_at_physics_ns": result.retry_at_physics_ns}
            if outcome == "deferred"
            else {}
        ),
        "exception": exception,
    }


def _hand_states(body: BodyBackend) -> dict:
    observer = getattr(body, "observe_hands", None)
    if not callable(observer):
        return {}
    return observer()


def _legacy_command(result: dict) -> dict | None:
    if not result["attempted"] or result["outcome"] == "unknown":
        return None
    return {
        key: result[key]
        for key in (
            "accepted_target",
            "command_space",
            "sent_values",
            "reason",
            "command_id",
            "sent_time_ns",
            "outcome",
            "target_id",
            "attempt_tick",
        )
    }


def _state_fields(state: BodyState | None) -> dict:
    return {
        "observed": asdict(state) if state is not None else None,
        "observed_time_ns": state.observed_time_ns if state is not None else None,
        "available_time_ns": state.available_time_ns if state is not None else None,
        "clock_id": state.clock_id if state is not None else None,
    }


class ControlEpisode:
    """Run one trial through fusion, supervision, command accounting and recovery."""

    def __init__(
        self,
        ex: Experiment,
        control: dict,
        controller_type: type[Controller] = WeightedFusion,
        *,
        clock_id: str = "synthetic_session",
        clock_epoch: int = 0,
        decision_observer: Callable[[dict, str, Decision], None] | None = None,
    ):
        self.controllers = {arm: controller_type(**control) for arm in ex.arm_ids}
        self._decision_observer = decision_observer
        self._profiles = ex.input_profiles
        self._frame_context = ex.frame_context()
        self._period = ex.config["period_ns"]
        self._tracking = ex.tracking
        self._clock_id = clock_id
        self._clock_epoch = clock_epoch
        self._target_states = dict.fromkeys(ex.arm_ids, "RUNNING")
        self._hold_reasons: dict[str, str] = {}
        self._accepted_targets: dict[str, Pose] = {}
        self._accepted_command_ids: dict[str, int] = {}
        self._operation_feel = OperationFeelShaper(
            OperationFeelConfig.from_mapping(ex.config.get("operation_feel", {}))
        )
        self._tracking_admittance = TrackingAdmittance(
            position_error_m=self._tracking["admittance_position_error_m"],
            exit_position_error_m=self._tracking["admittance_exit_position_error_m"],
            exit_hold_ticks=max(
                1, round(_TRACKING_ADMITTANCE_EXIT_HOLD_NS / self._period)
            ),
            progress_timeout_ticks=max(
                1, round(_TRACKING_ADMITTANCE_PROGRESS_TIMEOUT_NS / self._period)
            ),
        )
        self._hand_models = {
            arm.id: arm.gripper for arm in ex.body.arms if arm.gripper is not None
        }
        self._hand_requested: dict[str, float] = {}
        self.commands = self.rejected = self.unknown = self.hold_ticks = 0

    def _declare_fault(
        self, body: BodyBackend, fault: dict, current: dict | None
    ) -> dict:
        if current is None:
            try:
                body.fault(f"{fault['operation']}: {fault['message']}")
            except Exception:  # noqa: BLE001, S110
                pass
            return fault
        return current

    def _mark_hold(
        self,
        body: BodyBackend,
        arm: str,
        reason: str,
        *,
        deferred: list[tuple[str, str]] | None = None,
    ) -> dict | None:
        if self._hold_reasons.get(arm):
            self._target_states[arm] = "HOLD"
            return None
        self._target_states[arm] = "HOLD"
        self._hold_reasons[arm] = reason
        self.controllers[arm].hold(reason)
        if deferred is not None:
            deferred.append((arm, reason))
            return None
        try:
            body.hold((arm,), reason=reason)
        except Exception as exc:  # noqa: BLE001
            return {
                "operation": "hold",
                "target_id": arm,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
        return None

    def _flush_deferred_holds(
        self,
        frame: dict,
        body: BodyBackend,
        deferred: list[tuple[str, str]],
    ) -> dict | None:
        fault: dict | None = None
        for arm, reason in deferred:
            try:
                body.hold((arm,), reason=reason)
            except Exception as exc:  # noqa: BLE001
                fault = self._declare_fault(
                    body,
                    {
                        "operation": "hold",
                        "target_id": arm,
                        "exception_type": type(exc).__name__,
                        "message": str(exc),
                        "episode_id": frame.get("episode_id"),
                        "tick": frame.get("tick"),
                        "time_ns": frame.get("time_ns"),
                    },
                    fault,
                )
                break
        return fault

    def _rearm(self, body: BodyBackend, arm: str) -> None:
        body.prepare((arm,))
        self.controllers[arm].reset()
        self._tracking_admittance.reset(arm)
        self._target_states[arm] = "RUNNING"
        self._hold_reasons.pop(arm, None)
        self._accepted_targets.pop(arm, None)
        self._accepted_command_ids.pop(arm, None)

    @staticmethod
    def _build_tick_record(
        frame: dict,
        mapped: dict,
        targets: dict[str, dict],
        hands: dict[str, dict],
        received_ns: int,
        finish_ns: int,
        host_send_intervals: dict[str, list[int]],
        fault: dict | None,
        backend_lifecycle_state: str,
    ) -> dict:
        record_frame = {
            key: value for key, value in frame.items() if key != "mapped_samples"
        }
        record = {
            **record_frame,
            "raw_inputs": frame["samples"],
            "samples": mapped,
            "targets": targets,
            "host_receive_ns": received_ns,
            "host_finish_ns": finish_ns,
            "host_send_intervals_ns": host_send_intervals,
            "control_fault": fault,
            "backend_lifecycle_state": backend_lifecycle_state,
        }
        if hands:
            record["hands"] = hands
        return record

    def _accumulate_tick_results(self, targets: dict[str, dict]) -> None:
        values = targets.values()
        self.hold_ticks += int(
            any(
                (t["decision"] or {}).get("status") == "HOLD"
                or t["lifecycle"]["state_after"] in {"HOLD", "FAULT"}
                for t in values
            )
        )
        for target in values:
            result = target["command_result"]
            self.commands += int(result["attempted"])
            self.rejected += int(result["outcome"] == "rejected")
            self.unknown += int(result["outcome"] == "unknown")

    def _rearm_for_frame(
        self,
        frame: dict,
        body: BodyBackend,
        arm: str,
        measurement: dict,
        rearm: bool,
    ) -> tuple[str, dict | None]:
        rearm_status = "not_requested"
        fault: dict | None = None
        if rearm:
            if measurement["fresh"]:
                try:
                    self._rearm(body, arm)
                    rearm_status = "accepted"
                except BaseException as exc:  # noqa: BLE001
                    fault = self._declare_fault(
                        body, _fault("prepare", exc, frame, arm), fault
                    )
                    rearm_status = "backend_prepare_failed"
            else:
                rearm_status = f"rejected_{measurement['reason']}"
        return rearm_status, fault

    def _decide_arm(
        self,
        frame: dict,
        body: BodyBackend,
        arm: str,
        controller: Controller,
        mapped: dict,
        measured: Pose | None,
        new_rebases: set,
        deferred_holds: list[tuple[str, str]],
    ) -> tuple[Decision | None, dict, dict | None]:
        decision = None
        result = _not_sent(frame, arm, "control_fault", None)
        fault: dict | None = None
        try:
            decision = decide(
                controller,
                arm,
                frame,
                mapped,
                measured,
                rearm=False,
                rebased_operators={
                    operator for target, operator, _ in new_rebases if target == arm
                },
            )
        except BaseException as exc:  # noqa: BLE001
            fault = self._declare_fault(body, _fault("decide", exc, frame, arm), fault)
        else:
            if self._decision_observer is not None:
                self._decision_observer(frame, arm, decision)
            result = _not_sent(
                frame,
                arm,
                decision.reason or decision.status.lower(),
                decision.command_id,
            )
            if decision.status == "HOLD" and decision.reason:
                hold_fault = self._mark_hold(
                    body, arm, decision.reason, deferred=deferred_holds
                )
                if hold_fault is not None:
                    fault = self._declare_fault(
                        body,
                        {
                            **hold_fault,
                            "episode_id": frame.get("episode_id"),
                            "tick": frame.get("tick"),
                            "time_ns": frame.get("time_ns"),
                        },
                        fault,
                    )
        return decision, result, fault

    def _prepare_arm_candidate(
        self,
        frame: dict,
        body: BodyBackend,
        arm: str,
        controller: Controller,
        mapped: dict,
        state: BodyState | None,
        new_rebases: set,
        deferred_holds: list[tuple[str, str]],
    ) -> tuple[dict, dict | None, tuple[str, Controller, Decision] | None]:
        fault: dict | None = None
        measurement = _measurement_status(
            state,
            frame["decision_ns"],
            self._clock_id,
            self._clock_epoch,
            self._tracking,
        )
        state_before = self._target_states[arm]
        rearm = rearm_requested(frame, arm, held=bool(self._hold_reasons.get(arm)))
        rearm_status, fault = self._rearm_for_frame(
            frame, body, arm, measurement, rearm
        )

        reference = self._accepted_targets.get(arm)
        reference_id = self._accepted_command_ids.get(arm)
        tracking = _tracking_payload(
            measurement,
            reference,
            reference_id,
            state,
            self._tracking,
        )
        progress_timeout = False
        if fault is None:
            reason = ""
            if not measurement["fresh"]:
                reason = measurement["reason"]
            else:
                reason = _tracking_violation(tracking)
                if (
                    not reason
                    and state is not None
                    and self._tracking_admittance.observe_measurement(arm, state.pose)
                ):
                    reason = "tracking_progress_error"
                    progress_timeout = True
            if reason:
                hold_fault = self._mark_hold(body, arm, reason, deferred=deferred_holds)
                if hold_fault is not None:
                    fault = self._declare_fault(
                        body,
                        {
                            **hold_fault,
                            "episode_id": frame.get("episode_id"),
                            "tick": frame.get("tick"),
                            "time_ns": frame.get("time_ns"),
                        },
                        fault,
                    )
        hold_before = self._hold_reasons.get(arm, "")
        decision = None
        result = _not_sent(frame, arm, "control_fault", None)
        if fault is None:
            decision, result, fault = self._decide_arm(
                frame,
                body,
                arm,
                controller,
                mapped,
                state.pose if state is not None and measurement["fresh"] else None,
                new_rebases,
                deferred_holds,
            )

        candidate = None
        if fault is None and decision is not None and decision.command_id is not None:
            candidate = (arm, controller, decision)

        lifecycle = {
            "state_before": state_before,
            "state_after": self._target_states[arm],
            "hold_reason": self._hold_reasons.get(arm, ""),
            "rearm_requested": rearm,
            "rearm": rearm_status,
            "controller_hold_before": hold_before,
        }
        target = {
            **_state_fields(state),
            "decision": asdict(decision) if decision is not None else None,
            "command": _legacy_command(result),
            "command_result": result,
            "tracking": tracking,
            "lifecycle": lifecycle,
            "after": None,
            "after_time_ns": None,
        }
        if progress_timeout:
            evidence = self._tracking_admittance.progress_evidence(arm)
            if evidence is not None:
                target["tracking_admittance"] = evidence
        return target, fault, candidate

    @staticmethod
    def _abandon_candidates(
        frame: dict,
        targets: dict[str, dict],
        candidates: list[tuple[str, Controller, Decision]],
        reason: str,
    ) -> None:
        for arm, controller, decision in candidates:
            command_id = decision.command_id
            if command_id is None:
                continue
            controller.acknowledge(command_id, None, outcome="not_sent", reason=reason)
            targets[arm]["command_result"] = _not_sent(frame, arm, reason, command_id)

    def _batch_arm_fault(
        self,
        frame: dict,
        arm: str,
        result: ArmCommandResult,
    ) -> dict:
        payload = {
            "type": "BatchCommandUnknown",
            "message": result.reason or "unknown batch write",
            **(result.exception or {}),
        }
        return _fault_from_payload("send", payload, frame, arm)

    def _batch_transport_failure(
        self,
        frame: dict,
        body: BodyBackend,
        fault: dict | None,
        exc: BaseException,
        commands: tuple[ArmCommand, ...],
        targets: dict[str, dict],
        candidate_by_arm: dict[str, tuple[str, Controller, Decision]],
    ) -> dict | None:
        payload = {"type": type(exc).__name__, "message": str(exc)}
        for command in commands:
            assert command.command_id is not None
            arm, controller, _decision = candidate_by_arm[command.target_id]
            controller.acknowledge(
                command.command_id,
                None,
                outcome="unknown",
                reason=payload["type"],
            )
            self._target_states[arm] = "FAULT"
            targets[arm]["command_result"] = _send_payload(
                frame,
                arm,
                command.command_id,
                None,
                "unknown",
                payload["type"],
                payload,
                attempted=True,
            )
            targets[arm]["command"] = _legacy_command(targets[arm]["command_result"])
        return self._declare_fault(body, _fault("send_batch", exc, frame, None), fault)

    def _submit_candidate_batch(
        self,
        frame: dict,
        body: BodyBackend,
        candidates: list[tuple[str, Controller, Decision]],
        targets: dict[str, dict],
        host_send_intervals: dict[str, list[int]],
        mapped: dict,
        hands_before: dict,
        measured_before: dict[str, BodyState],
    ) -> tuple[bool, dict | None]:
        fault: dict | None = None
        invalid = next(
            (
                (arm, decision)
                for arm, _controller, decision in candidates
                if decision.limited_target is None
            ),
            None,
        )
        if invalid is not None:
            arm, _decision = invalid
            fault = self._declare_fault(
                body,
                {
                    "operation": "decide",
                    "target_id": arm,
                    "exception_type": "ValueError",
                    "message": "Command without target",
                    "episode_id": frame.get("episode_id"),
                    "tick": frame.get("tick"),
                    "time_ns": frame.get("time_ns"),
                },
                fault,
            )
            self._abandon_candidates(frame, targets, candidates, "control_fault")
            return False, fault

        runnable: list[tuple[str, Controller, Decision]] = []
        for arm, controller, decision in candidates:
            assert decision.command_id is not None
            if (
                self._target_states[arm] == "RUNNING"
                and body.lifecycle_state == "RUNNING"
            ):
                runnable.append((arm, controller, decision))
                continue
            reason = (
                "target_not_running"
                if self._target_states[arm] != "RUNNING"
                else "backend_not_running"
            )
            controller.acknowledge(
                decision.command_id,
                None,
                outcome="not_sent",
                reason=reason,
            )
            targets[arm]["command_result"] = _not_sent(
                frame, arm, reason, decision.command_id
            )
            hold_fault = self._mark_hold(body, arm, f"send_not_sent:{reason}")
            if hold_fault is not None:
                fault = self._declare_fault(
                    body,
                    {
                        **hold_fault,
                        "episode_id": frame.get("episode_id"),
                        "tick": frame.get("tick"),
                        "time_ns": frame.get("time_ns"),
                    },
                    fault,
                )
        if fault is not None:
            self._abandon_candidates(frame, targets, runnable, "control_fault")
            return False, fault
        if not runnable:
            return True, None

        shaped_targets: dict[str, Pose] = {}
        shaped_evidence: dict[str, dict[str, Any]] = {}
        admittance_evidence: dict[str, dict[str, Any]] = {}
        for arm, _controller, decision in runnable:
            try:
                assert decision.limited_target is not None
                shaped = self._operation_feel.shape(
                    arm,
                    decision.reference,
                    decision.limited_target,
                    time_ns=decision.time_ns,
                    period_ns=self._period,
                )
                measured_state = measured_before.get(arm)
                measured_pose = (
                    measured_state.pose
                    if decision.mode == "previous_target" and measured_state is not None
                    else None
                )
                admitted = self._tracking_admittance.shape(
                    arm, shaped.target, measured_pose, reference=decision.reference
                )
            except BaseException as exc:  # noqa: BLE001
                fault = self._declare_fault(
                    body, _fault("operation_feel", exc, frame, arm), fault
                )
                break
            shaped_targets[arm] = admitted.target
            if shaped.evidence is not None:
                shaped_evidence[arm] = shaped.evidence
            if admitted.evidence is not None:
                admittance_evidence[arm] = admitted.evidence
        if fault is not None:
            self._abandon_candidates(frame, targets, runnable, "control_fault")
            return False, fault
        for arm, evidence in shaped_evidence.items():
            targets[arm]["operation_feel"] = evidence
        for arm, evidence in admittance_evidence.items():
            targets[arm]["tracking_admittance"] = evidence

        fault = self._note_batch_hand_motion(frame, body, mapped, hands_before, fault)
        if fault is not None:
            self._abandon_candidates(frame, targets, runnable, "control_fault")
            return False, fault

        commands = tuple(
            ArmCommand(arm, shaped_targets[arm], decision.command_id)
            for arm, _controller, decision in runnable
        )
        candidate_by_arm = {
            arm: (arm, controller, decision) for arm, controller, decision in runnable
        }
        call_ns = monotonic_ns()
        batch: BatchSendResult | None = None
        batch_error: BaseException | None = None
        try:
            batch = body.send_batch(commands)
        except BaseException as exc:  # noqa: BLE001
            batch_error = exc
        end_ns = monotonic_ns()
        for command in commands:
            host_send_intervals[command.target_id] = [call_ns, end_ns]
        if batch_error is not None:
            return False, self._batch_transport_failure(
                frame,
                body,
                fault,
                batch_error,
                commands,
                targets,
                candidate_by_arm,
            )

        try:
            if not isinstance(batch, BatchSendResult):
                raise TypeError("send_batch must return a BatchSendResult")
            by_target = batch.by_target()
            expected = {command.target_id for command in commands}
            if set(by_target) != expected:
                raise ValueError("send_batch result target coverage mismatch")
            for command in commands:
                result = by_target[command.target_id]
                if result.command_id != command.command_id:
                    raise ValueError("send_batch command_id correlation mismatch")
            if not batch.write_authorized and any(
                result.attempted or result.outcome == "accepted"
                for result in batch.results
            ):
                raise ValueError("unauthorized batch cannot contain an attempted write")
        except BaseException as exc:  # noqa: BLE001
            return False, self._batch_transport_failure(
                frame,
                body,
                fault,
                exc,
                commands,
                targets,
                candidate_by_arm,
            )

        assert batch is not None
        by_target = batch.by_target()
        holds: list[tuple[str, str]] = []
        unknown_faults: list[tuple[str, ArmCommandResult]] = []
        for command in commands:
            assert command.command_id is not None
            arm, controller, decision = candidate_by_arm[command.target_id]
            result = by_target[arm]
            sent = result.send_result
            accepted = sent.accepted_target if sent is not None else None
            reason = result.reason or (sent.reason if sent is not None else "")
            result_evidence = sent.evidence if sent is not None else {}
            self._operation_feel.observe_result(
                arm,
                reference=decision.reference,
                input_target=decision.limited_target,
                accepted_target=accepted if result.outcome == "accepted" else None,
                outcome=result.outcome,
                reason=reason,
                evidence=result_evidence,
                command_id=command.command_id,
            )
            self._tracking_admittance.observe_result(
                arm,
                outcome=result.outcome,
                reason=reason,
                evidence=result_evidence,
                measured_position_error_m=targets[arm]["tracking"].get(
                    "position_error_m"
                ),
                reference=decision.reference,
                input_target=decision.limited_target,
            )
            controller.acknowledge(
                command.command_id,
                accepted if result.outcome == "accepted" else None,
                outcome=result.outcome,
                reason=reason,
            )
            targets[arm]["command_result"] = _send_payload(
                frame,
                arm,
                command.command_id,
                sent,
                result.outcome,
                reason,
                result.exception,
                attempted=result.attempted,
            )
            targets[arm]["command"] = _legacy_command(targets[arm]["command_result"])
            if result.outcome == "accepted":
                assert accepted is not None
                self._accepted_targets[arm] = accepted
                self._accepted_command_ids[arm] = command.command_id
            elif result.outcome == "rejected":
                if reason not in RETRIABLE_REJECTION_REASONS:
                    holds.append((arm, f"send_rejected:{reason}"))
            elif result.outcome == "not_sent":
                holds.append((arm, f"send_not_sent:{reason}"))
            else:
                unknown_faults.append((arm, result))

        if body.lifecycle_state == "FAULT":
            for arm in self._target_states:
                self._target_states[arm] = "FAULT"
            if batch.preflight_failure is not None:
                fault = _fault_from_payload(
                    "send_batch", batch.preflight_failure, frame, None
                )
            elif unknown_faults:
                arm, result = unknown_faults[0]
                fault = self._batch_arm_fault(frame, arm, result)
            else:
                failed = next(
                    (
                        result
                        for result in batch.results
                        if result.outcome != "accepted"
                    ),
                    None,
                )
                if failed is not None and failed.exception is not None:
                    fault = self._batch_arm_fault(frame, failed.target_id, failed)
                else:
                    reason = batch.reason or (
                        failed.reason if failed is not None else ""
                    )
                    fault = _fault(
                        "send",
                        RuntimeError(
                            reason or "backend entered FAULT during send_batch"
                        ),
                        frame,
                        failed.target_id if failed is not None else None,
                    )
            if batch.stop_failure is not None:
                fault["stop_failure"] = batch.stop_failure
            return False, fault

        for arm, reason in holds:
            hold_fault = self._mark_hold(body, arm, reason)
            if hold_fault is not None:
                fault = self._declare_fault(
                    body,
                    {
                        **hold_fault,
                        "episode_id": frame.get("episode_id"),
                        "tick": frame.get("tick"),
                        "time_ns": frame.get("time_ns"),
                    },
                    fault,
                )
        for arm, result in unknown_faults:
            self._target_states[arm] = "FAULT"
            fault = self._declare_fault(
                body, self._batch_arm_fault(frame, arm, result), fault
            )
        if unknown_faults:
            for arm, _controller, _decision in candidates:
                self._target_states[arm] = "FAULT"
        return batch.write_authorized and fault is None, fault

    def _missing_entry(
        self, frame: dict, arm: str, reason: str, body: BodyBackend
    ) -> dict:
        return {
            **_state_fields(None),
            "decision": None,
            "command": None,
            "command_result": _not_sent(frame, arm, reason, None),
            "tracking": {"status": "missing", "reason": reason, "fresh": False},
            "lifecycle": {
                "state_before": self._target_states[arm],
                "state_after": "FAULT"
                if body.lifecycle_state == "FAULT"
                else self._target_states[arm],
                "hold_reason": self._hold_reasons.get(arm, ""),
                "rearm_requested": rearm_requested(frame, arm),
                "rearm": "not_attempted",
                "controller_hold_before": self._hold_reasons.get(arm, ""),
            },
            "after": None,
            "after_time_ns": None,
        }

    def _hand_motion_expected(self, mapped: dict, hands_before: dict) -> bool:
        """Conservatively predict whether this frame will command gripper motion."""
        for arm in self._hand_models:
            observed = hands_before.get(arm)
            try:
                request, _ = _hand_request(
                    mapped,
                    arm,
                    self._hand_requested.get(arm),
                    observed,
                )
            except Exception:  # noqa: BLE001 - an invalid request is not proof of rest
                return True
            if request["intent"] in {"open", "close"}:
                return True
            reference = self._hand_requested.get(arm)
            if reference is None and observed is not None:
                reference = observed.opening_fraction
            if (
                reference is None
                or abs(request["opening_fraction"] - reference) > 1e-12
            ):
                return True
        return False

    def _note_batch_hand_motion(
        self,
        frame: dict,
        body: BodyBackend,
        mapped: dict,
        hands_before: dict,
        fault: dict | None,
    ) -> dict | None:
        if fault is not None:
            return fault
        hint_method = getattr(body, "set_batch_hand_motion_hint", None)
        if not callable(hint_method):
            return None
        moving = self._hand_motion_expected(mapped, hands_before)
        try:
            hint_method(moving)
        except BaseException as exc:  # noqa: BLE001
            return self._declare_fault(
                body, _fault("batch_hand_motion_hint", exc, frame, None), fault
            )
        return None

    def _map_frame_inputs(self, frame: dict) -> tuple[dict, set]:
        applied_rebases = set(self._frame_context.applied_rebases)
        mapped = frame.get("mapped_samples")
        if mapped is None:
            mapped = retarget(
                frame["samples"],
                self._profiles,
                self._frame_context,
                decision_ns=frame["decision_ns"],
                time_ns=frame["time_ns"],
                events=frame.get("events", []),
            )
            new_rebases = set(self._frame_context.applied_rebases) - applied_rebases
        else:
            new_rebases = {tuple(item) for item in frame.get("applied_rebases", [])}
        return mapped, new_rebases

    def _observe_before_decision(
        self, frame: dict, body: BodyBackend
    ) -> tuple[dict[str, BodyState], dict, dict | None]:
        fault = None
        before: dict[str, BodyState] = {}
        try:
            before = body.observe()
        except BaseException as exc:  # noqa: BLE001
            fault = self._declare_fault(
                body,
                {**_fault("observe", exc, frame, None), "phase": "before_decision"},
                None,
            )
        hands_before = {}
        if fault is None and self._hand_models:
            try:
                hands_before = _hand_states(body)
            except BaseException as exc:  # noqa: BLE001
                fault = self._declare_fault(
                    body,
                    {
                        **_fault("observe_hands", exc, frame, None),
                        "phase": "before_decision",
                    },
                    None,
                )
        return before, hands_before, fault

    def _process_hands(
        self,
        frame: dict,
        body: BodyBackend,
        mapped: dict,
        hands_before: dict,
        fault: dict | None,
        hand_block_reason: str | None = None,
    ) -> tuple[dict[str, dict], dict | None]:
        hands: dict[str, dict] = {}
        if self._hand_models:
            sender = getattr(body, "send_hand", None)
            for arm, model in self._hand_models.items():
                observed_before = hands_before.get(arm)
                if fault is None:
                    try:
                        request, _ = _hand_request(
                            mapped,
                            arm,
                            self._hand_requested.get(arm),
                            observed_before,
                        )
                    except BaseException as exc:  # noqa: BLE001
                        fault = self._declare_fault(
                            body, _fault("hand_request", exc, frame, arm), fault
                        )
                        request = {
                            "opening_fraction": self._hand_requested.get(arm, 1.0),
                            "unit": XARM_GRIPPER_OPENING_UNIT,
                            "convention": XARM_GRIPPER_OPENING_CONVENTION,
                            "intent": "hold",
                            "rate_fraction_per_s": None,
                            "keys": None,
                            "input_present": False,
                            "source": None,
                        }
                else:
                    opening = self._hand_requested.get(
                        arm,
                        observed_before.opening_fraction
                        if observed_before is not None
                        else 1.0,
                    )
                    request = {
                        "opening_fraction": opening,
                        "unit": XARM_GRIPPER_OPENING_UNIT,
                        "convention": XARM_GRIPPER_OPENING_CONVENTION,
                        "intent": "hold",
                        "rate_fraction_per_s": None,
                        "keys": None,
                        "input_present": False,
                        "source": None,
                    }
                opening = float(str(request["opening_fraction"]))
                self._hand_requested[arm] = opening
                result_payload = {
                    "target_id": arm,
                    "attempt_tick": frame["tick"],
                    "time_ns": frame["time_ns"],
                    "decision_ns": frame["decision_ns"],
                    "attempted": False,
                    "outcome": "not_sent",
                    "reason": "control_fault"
                    if fault is not None
                    else hand_block_reason or "backend_missing_hand_control",
                    "command_space": None,
                    "sent_values": None,
                    "actuator_space": None,
                    "actuator_values": None,
                    "sent_time_ns": None,
                    "exception": None,
                }
                if fault is None and hand_block_reason is None and callable(sender):
                    try:
                        sent = sender(arm, trigger_input(opening))
                    except BaseException as exc:  # noqa: BLE001
                        exception = {"type": type(exc).__name__, "message": str(exc)}
                        result_payload = _hand_result_payload(
                            frame, arm, None, "unknown", exception["type"], exception
                        )
                        fault = self._declare_fault(
                            body, _fault("send_hand", exc, frame, arm), fault
                        )
                    else:
                        outcome = (
                            "accepted"
                            if sent.accepted_command is not None
                            else "rejected"
                        )
                        if sent.retry_at_physics_ns is not None:
                            outcome = "deferred"
                        result_payload = _hand_result_payload(
                            frame, arm, sent, outcome, sent.reason
                        )
                elif fault is None:
                    result_payload["attempted"] = False
                hands[arm] = {
                    "target_id": arm,
                    "model": model,
                    "requested": request,
                    "command_result": result_payload,
                    "observed_before": asdict(observed_before)
                    if observed_before is not None
                    else None,
                    "observed_after": None,
                    "units": {
                        "jaw_opening": "m",
                        "pad_center_distance": "m",
                        "driver_position": "rad",
                        "opening_fraction": XARM_GRIPPER_OPENING_UNIT,
                        "actuator": "xarm_gripper_ctrl_count",
                    },
                }
        return hands, fault

    def _advance_and_observe_after(
        self, frame: dict, body: BodyBackend, fault: dict | None
    ) -> tuple[dict[str, BodyState], dict, dict | None]:
        after: dict[str, BodyState] = {}
        if fault is None:
            try:
                body.advance(self._period)
            except BaseException as exc:  # noqa: BLE001
                fault = self._declare_fault(
                    body, _fault("advance", exc, frame, None), fault
                )
        if fault is None:
            try:
                after = body.observe()
            except BaseException as exc:  # noqa: BLE001
                fault = self._declare_fault(
                    body,
                    {**_fault("observe", exc, frame, None), "phase": "after_advance"},
                    fault,
                )
        hands_after = {}
        if fault is None and self._hand_models:
            try:
                hands_after = _hand_states(body)
            except BaseException as exc:  # noqa: BLE001
                fault = self._declare_fault(
                    body,
                    {
                        **_fault("observe_hands", exc, frame, None),
                        "phase": "after_advance",
                    },
                    fault,
                )
        return after, hands_after, fault

    def _apply_after_observations(
        self,
        frame: dict,
        body: BodyBackend,
        targets: dict[str, dict],
        hands: dict[str, dict],
        after: dict[str, BodyState],
        hands_after: dict,
        fault: dict | None,
    ) -> dict | None:
        for arm, state in hands_after.items():
            if arm in hands:
                hands[arm]["observed_after"] = asdict(state)
        if fault is None:
            for arm, state in after.items():
                if arm not in targets:
                    continue
                target = targets[arm]
                target["after"] = asdict(state)
                target["after_time_ns"] = state.observed_time_ns
                after_measurement = _measurement_status(
                    state,
                    frame["time_ns"] + self._period,
                    self._clock_id,
                    self._clock_epoch,
                    self._tracking,
                )
                reference = self._accepted_targets.get(arm)
                after_tracking = _tracking_payload(
                    after_measurement,
                    reference,
                    self._accepted_command_ids.get(arm),
                    state,
                    self._tracking,
                )
                target["tracking"].update(
                    after_measurement_status=after_measurement["status"],
                    after_position_error_m=after_tracking["position_error_m"],
                    after_orientation_error_rad=after_tracking["orientation_error_rad"],
                )
                violation = _tracking_violation(after_tracking)
                if violation:
                    hold_fault = self._mark_hold(body, arm, violation)
                    target["lifecycle"]["state_after"] = self._target_states[arm]
                    target["lifecycle"]["hold_reason"] = self._hold_reasons.get(arm, "")
                    if hold_fault is not None:
                        fault = self._declare_fault(
                            body,
                            {
                                **hold_fault,
                                "episode_id": frame.get("episode_id"),
                                "tick": frame.get("tick"),
                                "time_ns": frame.get("time_ns"),
                            },
                            fault,
                        )
        return fault

    def _synchronize_target_lifecycle_records(self, targets: dict[str, dict]) -> None:
        for target in targets.values():
            if target["lifecycle"]["state_after"] != self._target_states.get(
                target["command_result"]["target_id"],
                target["lifecycle"]["state_after"],
            ):
                arm = target["command_result"]["target_id"]
                target["lifecycle"]["state_after"] = self._target_states[arm]
                target["lifecycle"]["hold_reason"] = self._hold_reasons.get(arm, "")

    def step(self, frame: dict, body: BodyBackend) -> dict:
        received = monotonic_ns()
        mapped, new_rebases = self._map_frame_inputs(frame)
        targets: dict[str, dict] = {}
        host_send_intervals: dict[str, list[int]] = {}

        before, hands_before, fault = self._observe_before_decision(frame, body)
        deferred_holds: list[tuple[str, str]] = []
        candidates: list[tuple[str, Controller, Decision]] = []
        for arm, controller in self.controllers.items():
            if fault is not None:
                targets[arm] = self._missing_entry(
                    frame, arm, "backend_observe_failed", body
                )
                continue
            state = before.get(arm)
            targets[arm], fault, candidate = self._prepare_arm_candidate(
                frame,
                body,
                arm,
                controller,
                mapped,
                state,
                new_rebases,
                deferred_holds,
            )
            if candidate is not None:
                candidates.append(candidate)

        if fault is None:
            fault = self._flush_deferred_holds(frame, body, deferred_holds)
        hand_block_reason = None
        if fault is None:
            write_authorized, fault = self._submit_candidate_batch(
                frame,
                body,
                candidates,
                targets,
                host_send_intervals,
                mapped,
                hands_before,
                before,
            )
            if not write_authorized and fault is None:
                hand_block_reason = next(
                    (
                        target["command_result"]["reason"]
                        for target in targets.values()
                        if target["command_result"]["outcome"] == "rejected"
                        and target["command_result"]["reason"]
                    ),
                    "arm_batch_rejected",
                )
        else:
            self._abandon_candidates(frame, targets, candidates, "control_fault")

        hands, fault = self._process_hands(
            frame, body, mapped, hands_before, fault, hand_block_reason
        )
        after, hands_after, fault = self._advance_and_observe_after(frame, body, fault)
        fault = self._apply_after_observations(
            frame, body, targets, hands, after, hands_after, fault
        )
        self._synchronize_target_lifecycle_records(targets)

        record = self._build_tick_record(
            frame,
            mapped,
            targets,
            hands,
            received,
            monotonic_ns(),
            host_send_intervals,
            fault,
            body.lifecycle_state,
        )
        self._accumulate_tick_results(targets)
        return record

    def outcome(self) -> dict:
        outcome = "completed"
        if self.unknown:
            outcome = "ambiguous"
        elif self.hold_ticks or self.rejected:
            outcome = "held_or_rejected"
        return {
            "control_outcome": outcome,
            "hold_ticks": self.hold_ticks,
            "rejected_commands": self.rejected,
            "unknown_commands": self.unknown,
        }


def viewer_status(record: dict) -> str:
    lines = [
        f"{record['episode_id']}   tick {record['tick']}   t={record['time_ns'] / 1e9:.2f} s"
    ]
    for arm, target in record["targets"].items():
        decision = target["decision"]
        lines.append(f"{arm}   {decision['status']}")
        for who, weight in decision["weights"].items():
            delta = decision["inputs"].get(who, {}).get("delta_position_m")
            displacement = (
                "unavailable"
                if delta is None
                else ", ".join(f"{1000 * v:+.2f}" for v in delta)
            )
            lines.append(f"  {who}  w={weight:.2f}  dp=({displacement}) mm")
    return "\n".join(lines)


def run_session(
    ex: Experiment,
    episodes: list[dict],
    inputs: Iterable[dict],
    output: Path,
    *,
    backend: str = "mock",
    assets: Path = Path("models"),
    view: bool = False,
    mode: str | None = None,
    transport: str = "direct",
    replay_of: str | None = None,
    dataflow: Path | DataflowCapture | None = None,
    controller_type: type[Controller] = WeightedFusion,
    capture_every: int | None = None,
    capture_schedule: Iterable[tuple[str, int]] | None = None,
    recorded_boundaries: bool = False,
) -> dict:
    if view and backend != "mujoco":
        raise ValueError("The live viewer uses the MuJoCo backend")
    control = dict(ex.control_parameters)
    if mode is not None:
        control["mode"] = mode
    capture_every = configured_capture_every(ex.config, capture_every)
    recorded_capture_ticks = None if capture_schedule is None else set(capture_schedule)
    period = ex.config["period_ns"]
    # A live recording can finish before its configured time limit. A recorded
    # input stream instead owns the boundary that its source session reached.
    steps = (
        ex.config["ticks_per_episode"]
        if ex.input_source == "synthetic" and not recorded_boundaries
        else None
    )
    terminal = None
    if recorded_boundaries:
        recorded = list(inputs)
        if recorded and recorded[-1].get("type") == "session_end":
            terminal = recorded[-1]
        stream = iter(recorded)
    else:
        stream = iter(inputs)
    terminal_episodes = {
        item.get("episode_id"): item
        for item in (terminal or {}).get("episodes", [])
        if isinstance(item, dict)
    }
    pending_item: dict | None = None
    has_pending = False

    def pop() -> dict | None:
        nonlocal pending_item, has_pending
        if has_pending:
            item = pending_item
            pending_item = None
            has_pending = False
            return item
        return next(stream, None)

    def peek() -> dict | None:
        nonlocal pending_item, has_pending
        if not has_pending:
            pending_item = next(stream, None)
            has_pending = True
        return pending_item

    def take(episode: str, *kinds: str) -> dict:
        item = pop()
        if (
            item is None
            or item.get("type") not in kinds
            or item.get("episode_id") != episode
        ):
            raise SessionError(
                f"Input stream discontinuity: expected {' or '.join(kinds)} for {episode}"
            )
        return item

    def source_boundary(frame: dict, tick_count: int) -> tuple[str, str]:
        if not recorded_boundaries:
            return "completed", "input_end"
        status = frame.get("trial_status", "completed")
        reason = frame.get("end_reason", "input_end")
        if status not in {"completed", "stopped", "not_started"}:
            raise SessionError(f"Unsupported recorded trial status: {status}")
        if frame.get("ticks") is not None and frame["ticks"] != tick_count:
            raise SessionError(
                f"Recorded boundary tick count mismatch: {frame['ticks']} != {tick_count}"
            )
        if status == "not_started" and tick_count:
            raise SessionError("A not-started recorded trial cannot contain ticks")
        return status, reason

    def session_stop_from(status: str, reason: str) -> str:
        suffix = "_before_start"
        if status == "not_started" and reason.endswith(suffix):
            return reason[: -len(suffix)]
        return reason

    capture = dataflow if isinstance(dataflow, DataflowCapture) else None
    body_assets: Path | BodyAssets = assets
    if backend == "mujoco":
        body_assets = ensure_body_assets(assets, ex.body, ex.head_camera)
    manifest = make_manifest(
        ex,
        backend,
        transport,
        control,
        episodes,
        body_assets,
        replay_of,
        dataflow,
    )
    manifest["fusion_controller"] = controller_identity(controller_type)
    manifest["operation_feel"] = OperationFeelConfig.from_mapping(
        ex.config.get("operation_feel", {})
    ).evidence()
    manifest["camera_capture"] = capture_manifest(capture_every, snapshot_key=None)
    manifest["trial_boundary"] = dict(TRIAL_BOUNDARY)
    ticks = commands = rejected = rgb_sets = 0
    episode_summaries = []
    sync_viewer: Callable | None = None

    def configure(active: BodyBackend) -> None:
        nonlocal sync_viewer
        if backend == "mujoco":
            from .backends.sim.mujoco import MujocoBackend

            assert isinstance(active, MujocoBackend)
            if ex.head_camera is not None:
                manifest["camera_calibration"] = active.head_camera_calibration()
            if view:
                if not active.open_viewer():
                    raise RuntimeError("MuJoCo viewer could not open")
                sync_viewer = active.sync_viewer

    configured_ticks = ex.config.get("ticks_per_episode")
    finite_records = (
        len(episodes) * (configured_ticks + 2) + 1
        if type(configured_ticks) is int
        else 0
    )
    # Short accelerated demos can buffer a burst. Longer runs still have a fixed limit.
    record_capacity = min(1024, max(256, finite_records + 8))
    with recorded_control_session(
        open_backend(
            ex,
            backend,
            body_assets,
            clock_id=manifest["clock_id"],
            clock_epoch=manifest["clock_epoch"],
        ),
        output,
        manifest,
        sealed_files=capture.sealed_files if capture else None,
        configure=configure,
        queue_capacity=record_capacity,
    ) as (body, log, close_backend):
        body.enable()
        deadline = monotonic_ns()
        next_display_ns = deadline
        input_finished = False
        session_stop_reason = None
        for episode in episodes:
            episode_id = episode["id"]
            if recorded_boundaries:
                upcoming = peek()
                if upcoming is None or upcoming.get("type") == "session_end":
                    input_finished = True
                    session_stop_reason = session_stop_reason or (terminal or {}).get(
                        "end_reason", "input_end"
                    )
                    break
            start = take(episode_id, "episode_start")
            trial = ControlEpisode(
                ex,
                control,
                controller_type,
                clock_id=manifest["clock_id"],
                clock_epoch=manifest["clock_epoch"],
            )
            start_record = {
                **start,
                "metadata": {
                    **episode.get("metadata", {}),
                    **start.get("metadata", {}),
                },
                "initial_state": {k: asdict(v) for k, v in body.observe().items()},
            }
            episode_hands = _hand_states(body)
            if episode_hands:
                start_record["initial_hands"] = {
                    k: asdict(v) for k, v in episode_hands.items()
                }
            log.append(start_record)
            tick = 0
            while True:
                frame = take(episode_id, "tick", "annotation", "episode_end")
                if frame["type"] == "annotation":
                    log.append(frame)
                    continue
                if frame["type"] == "episode_end":
                    if steps is not None and tick != steps:
                        raise SessionError(
                            f"Expected {steps} ticks in {episode_id}, received {tick}"
                        )
                    trial_status, end_reason = source_boundary(frame, tick)
                    log.append(
                        episode_end_record(
                            frame,
                            trial.outcome(),
                            trial_status=trial_status,
                            end_reason=end_reason,
                            ticks=tick,
                        )
                    )
                    episode_summaries.append(
                        episode_summary(
                            episode_id,
                            trial_status=trial_status,
                            end_reason=end_reason,
                            ticks=tick,
                            commands=trial.commands,
                            rejected=trial.rejected,
                        )
                    )
                    if recorded_boundaries and trial_status != "completed":
                        input_finished = True
                        session_stop_reason = session_stop_from(
                            trial_status, end_reason
                        )
                    break
                if steps is not None and tick >= steps:
                    raise SessionError(
                        f"Extra tick after {steps} ticks in {episode_id}"
                    )
                if frame["tick"] != tick or frame["time_ns"] != ticks * period:
                    raise SessionError(
                        f"Missing or out-of-order tick in {episode_id}: {tick}"
                    )
                images = {}
                capture_due = (
                    (episode_id, tick) in recorded_capture_ticks
                    if recorded_capture_ticks is not None
                    else capture_every is not None and tick % capture_every == 0
                )
                if capture_due:
                    capture_start = monotonic_ns()
                    images, refs = capture_head_views(
                        body,
                        episode_id=episode_id,
                        tick=tick,
                        frame=frame,
                        clock_id=manifest["clock_id"],
                    )
                    capture_end = monotonic_ns()
                    if refs:
                        if "head_center" not in refs:
                            raise ValueError(
                                "The standard capture set needs head_center"
                            )
                        frame = {
                            **frame,
                            "camera_frames": refs,
                            "head_image": refs["head_center"],
                            "host_capture_interval_ns": [
                                capture_start,
                                capture_end,
                            ],
                        }
                        rgb_sets += 1
                record = trial.step(frame, body)
                log.append(record, rgb_images=images)
                raise_if_control_fault(record)
                ticks += 1
                if sync_viewer is not None:
                    now = monotonic_ns()
                    if now >= next_display_ns or tick == 0 or tick + 1 == steps:
                        if not sync_viewer(status_text=viewer_status(record)):
                            raise KeyboardInterrupt("Viewer closed")
                        next_display_ns = now + 1_000_000_000 // 30
                    deadline += period
                    sleep(max(0, deadline - monotonic_ns()) / 1e9)
                tick += 1
            commands += trial.commands
            rejected += trial.rejected
            if input_finished:
                break

        missing = episodes[len(episode_summaries) :]
        inferred_status = (
            "stopped"
            if input_finished
            or missing
            or any(e["trial_status"] != "completed" for e in episode_summaries)
            else "complete"
        )
        inferred_reason = (
            session_stop_reason or (terminal or {}).get("end_reason") or "input_end"
        )
        session_status = (
            (terminal or {}).get("session_status", inferred_status)
            if recorded_boundaries
            else inferred_status
        )
        session_reason = (
            (terminal or {}).get("end_reason", inferred_reason)
            if recorded_boundaries
            else inferred_reason
        )
        for episode in missing:
            episode_id = episode["id"]
            recorded_summary = terminal_episodes.get(episode_id, {})
            status = recorded_summary.get("trial_status", "not_started")
            end_reason = recorded_summary.get("end_reason", session_reason)
            recorded_ticks = recorded_summary.get("ticks", 0)
            if status != "not_started" or recorded_ticks != 0:
                raise SessionError(
                    f"Recorded session end contradicts missing input for {episode_id}"
                )
            episode_summaries.append(
                episode_summary(
                    episode_id,
                    trial_status="not_started",
                    end_reason=end_reason,
                    ticks=0,
                )
            )
        trailing = pop()
        if trailing is not None:
            if trailing.get("type") != "session_end" or trailing is not terminal:
                raise SessionError("Unexpected packets after final episode")
            if pop() is not None:
                raise SessionError("Unexpected packets after session end")
        log.append(
            session_end_record(
                episode_summaries,
                session_status=session_status,
                end_reason=session_reason,
            )
        )
        close_backend()
    return {
        "session": str(output),
        "episodes": len(episodes),
        "ticks": ticks,
        "commands": commands,
        "rejected": rejected,
        "backend": backend,
        "rgb_sets": rgb_sets,
    }
