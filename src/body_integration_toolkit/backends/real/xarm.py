"""Real UFACTORY xArm backend adapter behind the common BodyBackend contract.

The adapter converts between the toolkit conventions (metres, radians, xyzw
quaternions in the body root frame) and the xArm SDK conventions (millimetres,
roll/pitch/yaw in degrees or radians, expressed in each arm's base frame).
The SDK TCP offset must be zero so that the SDK pose is the flange frame that
the body model names ``attachment_site``.

Starting a process never moves hardware. Constructing the backend opens no
connection, ``connect`` requires explicit per-arm connection settings and an
installed SDK, and ``prepare`` additionally requires ``enable_motion`` before
any motion is enabled on the controller.

Physical operation requires the pre-send guard. It mirrors the configured MJCF
body from joint feedback, inspects arm candidates together, and sends validated
joint targets in servo motion mode. Missing or stale feedback blocks dispatch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import import_module
from math import degrees, radians
from pathlib import Path
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, Protocol

from scipy.spatial.transform import Rotation

from ...bodies.assets import BodyAssets
from ...bodies.head_camera import HeadCameraRig
from ...contracts import Arm, ArmCommand, ArmCommandResult, BatchSendResult, CameraMount
from ...geometry import compose, inverse
from ..base import (
    BackendCapabilities,
    BackendLifecycle,
    BodyState,
    Pose,
    SendResult,
    raise_or_note_cleanup,
)
from ..batch import (
    control_exception_payload,
    not_sent_arm_result,
    rejected_arm_result,
    restore_control_interrupt,
    validated_arm_commands,
)
from ..xarm_batch import (
    XArmBatchPreparation,
    gripper_motion_model,
    prepare_batch_geometry,
    prepare_xarm_batch,
    resolve_batch_inspector,
)

if TYPE_CHECKING:
    from ..xarm_model import XArmMirrorModel

XARM_LENGTH_UNIT = "mm"
XARM_ANGLE_UNITS = ("deg", "rad")
# xArm controller modes: 1 is servo motion, 7 is online Cartesian trajectory.
XARM_CONTROL_MODES = {"servo_cartesian": 1, "online_cartesian": 7}
XARM_STATE_MOTION = 0
XARM_STATE_STOP = 4
# SDK roll/pitch/yaw compose as R = Rz(yaw) Ry(pitch) Rx(roll), i.e. extrinsic xyz.
_XARM_EULER = "xyz"


class XArmConnectionRefused(RuntimeError):
    """The backend refuses to talk to hardware without explicit configuration."""


class XArmMotionDisabled(RuntimeError):
    """Motion was requested for an arm whose configuration does not allow it."""


class XArmSdkError(RuntimeError):
    """An SDK call returned a nonzero code or malformed data."""


class XArmCollisionGuardUnavailable(RuntimeError):
    """The pre-send collision guard was not explicitly disabled but cannot run."""


def mm_to_m(value: float) -> float:
    return float(value) / 1000.0


def m_to_mm(value: float) -> float:
    return float(value) * 1000.0


def deg_to_rad(value: float) -> float:
    return radians(float(value))


def rad_to_deg(value: float) -> float:
    return degrees(float(value))


def _six(values: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(v) for v in values)
    if len(values) != 6:
        raise ValueError("An xArm pose needs x, y, z, roll, pitch and yaw")
    return values


def xarm_pose_to_pose(values: Iterable[float], *, angle_unit: str = "deg") -> Pose:
    """Convert an SDK ``[x, y, z, roll, pitch, yaw]`` pose to a metre/xyzw Pose."""
    x, y, z, *rpy = _six(values)
    angles = rpy if _angle_unit(angle_unit) == "rad" else [deg_to_rad(a) for a in rpy]
    rotation = Rotation.from_euler(_XARM_EULER, angles)
    return Pose(
        (mm_to_m(x), mm_to_m(y), mm_to_m(z)), tuple(rotation.as_quat().tolist())
    )


def pose_to_xarm_pose(pose: Pose, *, angle_unit: str = "deg") -> tuple[float, ...]:
    """Convert a metre/xyzw Pose to an SDK ``[x, y, z, roll, pitch, yaw]`` pose."""
    rpy = Rotation.from_quat(pose.quaternion_xyzw).as_euler(_XARM_EULER)
    angles = (
        tuple(float(a) for a in rpy)
        if _angle_unit(angle_unit) == "rad"
        else tuple(rad_to_deg(a) for a in rpy)
    )
    return (*(m_to_mm(p) for p in pose.position), *angles)


def xarm_joints_to_rad(
    values: Iterable[float], *, angle_unit: str = "deg"
) -> tuple[float, ...]:
    if _angle_unit(angle_unit) == "rad":
        return tuple(float(v) for v in values)
    return tuple(deg_to_rad(v) for v in values)


def xarm_joints_from_rad(
    values: Iterable[float], *, angle_unit: str = "deg"
) -> tuple[float, ...]:
    values = tuple(float(v) for v in values)
    if len(values) != 7:
        raise ValueError("An xArm joint command needs seven joint positions")
    if _angle_unit(angle_unit) == "rad":
        return values
    return tuple(rad_to_deg(v) for v in values)


def base_pose_to_body(mount: Pose, base_pose: Pose) -> Pose:
    """Express a pose measured in an arm base frame in the body root frame."""
    return compose(mount, base_pose)


def body_pose_to_base(mount: Pose, body_pose: Pose) -> Pose:
    """Express a body-root target in the base frame of the arm mounted at mount."""
    return compose(inverse(mount), body_pose)


def _angle_unit(value: str) -> str:
    if value not in XARM_ANGLE_UNITS:
        raise ValueError(f"Unknown xArm angle unit {value!r}")
    return value


@dataclass(frozen=True)
class XArmCollisionGuardConfig:
    """Pre-send mirror inspection settings for real xArm hardware.

    Feedback age is measured from the oldest per-arm receive completion on the
    host clock because the asynchronous xArm SDK observations carry no
    measurement timestamp. The default admits roughly two ordinary 20 ms
    control periods with slack.
    """

    enabled: bool = True
    feedback_max_age_ns: int = 50_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("collision guard enabled must be a boolean")
        if isinstance(self.feedback_max_age_ns, bool) or not isinstance(
            self.feedback_max_age_ns, int
        ):
            raise TypeError("feedback_max_age_ns must be an integer")
        if self.feedback_max_age_ns <= 0:
            raise ValueError("feedback_max_age_ns must be positive")


@dataclass(frozen=True)
class XArmBackendConfig:
    """Explicit connection and convention settings for one physical xArm."""

    arm_id: str
    ip: str
    control_mode: str = "servo_cartesian"
    angle_unit: str = "deg"
    enable_motion: bool = False

    def __post_init__(self) -> None:
        for name in ("arm_id", "ip"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"xArm {name} must be a nonempty string")
        if self.control_mode not in XARM_CONTROL_MODES:
            raise ValueError(f"Unsupported xArm control mode {self.control_mode!r}")
        _angle_unit(self.angle_unit)
        if not isinstance(self.enable_motion, bool):
            raise TypeError("enable_motion must be a boolean")

    @property
    def is_radian(self) -> bool:
        return self.angle_unit == "rad"

    @property
    def command_space(self) -> str:
        return f"xarm_base_pose_mm_rpy_{self.angle_unit}"


def xarm_configs_from_options(
    options: Mapping[str, Any] | None,
) -> dict[str, XArmBackendConfig]:
    """Read ``{"arms": {arm_id: {"ip": ..., ...}}}`` connection settings."""
    if not options:
        return {}
    if unknown := set(options) - {"arms", "collision_guard"}:
        raise ValueError(f"Unknown xArm backend options: {sorted(unknown)}")
    arms = options.get("arms") or {}
    if not isinstance(arms, Mapping):
        raise TypeError("xArm backend option 'arms' must be a mapping")
    configs = {}
    for arm_id, settings in arms.items():
        if not isinstance(settings, Mapping):
            raise TypeError(f"xArm settings for {arm_id!r} must be a mapping")
        configs[arm_id] = XArmBackendConfig(arm_id=arm_id, **settings)
    return configs


def xarm_collision_guard_from_options(
    options: Mapping[str, Any] | None,
) -> XArmCollisionGuardConfig:
    """Read the optional ``collision_guard`` backend option mapping."""
    if not options:
        return XArmCollisionGuardConfig()
    if unknown := set(options) - {"arms", "collision_guard"}:
        raise ValueError(f"Unknown xArm backend options: {sorted(unknown)}")
    settings = options.get("collision_guard")
    if settings is None:
        return XArmCollisionGuardConfig()
    if not isinstance(settings, Mapping):
        raise TypeError("xArm backend option 'collision_guard' must be a mapping")
    if unknown := set(settings) - {"enabled", "feedback_max_age_ns"}:
        raise ValueError(f"Unknown xArm collision guard options: {sorted(unknown)}")
    return XArmCollisionGuardConfig(**settings)


def _coerce_collision_guard(
    value: XArmCollisionGuardConfig | Mapping[str, Any] | None,
) -> XArmCollisionGuardConfig:
    if value is None:
        return XArmCollisionGuardConfig()
    if isinstance(value, XArmCollisionGuardConfig):
        return value
    if isinstance(value, Mapping):
        if unknown := set(value) - {"enabled", "feedback_max_age_ns"}:
            raise ValueError(f"Unknown xArm collision guard options: {sorted(unknown)}")
        return XArmCollisionGuardConfig(**value)
    raise TypeError("collision_guard must be an XArmCollisionGuardConfig or mapping")


class XArmSdk(Protocol):
    """The subset of ``xarm.wrapper.XArmAPI`` used by this adapter."""

    def get_position(self, is_radian: bool | None = None) -> Any: ...
    def get_servo_angle(self, servo_id: Any = None, is_radian: Any = None) -> Any: ...
    def motion_enable(self, enable: bool = True) -> Any: ...
    def set_mode(self, mode: int = 0) -> Any: ...
    def set_state(self, state: int = 0) -> Any: ...
    def set_servo_angle_j(self, angles: list[float], *, is_radian: bool) -> int: ...
    def set_servo_cartesian(self, mvpose: Any, *args: Any, **kwargs: Any) -> Any: ...
    def set_position(self, *args: Any, **kwargs: Any) -> Any: ...
    def disconnect(self) -> Any: ...


SdkFactory = Callable[[XArmBackendConfig], XArmSdk]


def default_sdk_factory(config: XArmBackendConfig) -> XArmSdk:
    """Open the official SDK; refuse clearly when it is not installed."""
    try:
        api = import_module("xarm.wrapper").XArmAPI
    except (ImportError, AttributeError) as exc:
        raise XArmConnectionRefused(
            "The xArm SDK (xarm-python-sdk) is not installed; "
            "refusing to connect to real hardware"
        ) from exc
    return api(config.ip, is_radian=config.is_radian)


def _checked(call: str, code: Any) -> None:
    if code != 0:
        raise XArmSdkError(f"xArm {call} returned code {code!r}")


def _checked_values(call: str, result: Any) -> list[float]:
    try:
        code, values = result
    except (TypeError, ValueError) as exc:
        raise XArmSdkError(f"xArm {call} returned malformed data") from exc
    _checked(call, code)
    try:
        return [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise XArmSdkError(f"xArm {call} returned malformed data") from exc


class XArmHardwareBackend:
    """One or more physical xArms, each an independently configured instance."""

    def __init__(
        self,
        arms: Sequence[Arm],
        configs: Mapping[str, XArmBackendConfig] | Iterable[XArmBackendConfig] = (),
        *,
        sdk_factory: SdkFactory | None = None,
        asset_dir: Path | BodyAssets | None = None,
        head_rig: HeadCameraRig | None = None,
        camera_mounts: Sequence[CameraMount] = (),
        frame_model: str | None = None,
        collision_guard: XArmCollisionGuardConfig | Mapping[str, Any] | None = None,
        time_source: Callable[[], int] | None = None,
        batch_inspector=None,
        batch_safety_config=None,
    ) -> None:
        if not arms or len({arm.id for arm in arms}) != len(arms):
            raise ValueError("Expected arms with distinct, nonempty IDs")
        self._arms = {arm.id: arm for arm in arms}
        self._configs: dict[str, XArmBackendConfig] = {}
        if isinstance(configs, Mapping):
            entries = configs.items()
            keyed = True
        else:
            entries = enumerate(configs)
            keyed = False
        for key, config in entries:
            if not isinstance(config, XArmBackendConfig):
                raise TypeError("Expected an XArmBackendConfig for each arm")
            if keyed and key != config.arm_id:
                raise ValueError(f"xArm config key {key!r} names {config.arm_id!r}")
            if config.arm_id not in self._arms:
                raise ValueError(f"xArm config for unknown arm {config.arm_id!r}")
            if config.arm_id in self._configs:
                raise ValueError(f"Duplicate xArm config for {config.arm_id!r}")
            self._configs[config.arm_id] = config
        self._sdk_factory = sdk_factory or default_sdk_factory
        self._sdks: dict[str, XArmSdk] = {}
        self._closed = False
        self._stop_required = False
        self._stopped_arms: set[str] = set()
        self._lifecycle = BackendLifecycle(tuple(self._arms))
        self._collision_guard = _coerce_collision_guard(collision_guard)
        if (
            self._sdk_factory is default_sdk_factory
            and not self._collision_guard.enabled
        ):
            raise XArmCollisionGuardUnavailable(
                "Physical xArm operation requires the collision guard"
            )
        self._batch_inspector = resolve_batch_inspector(batch_inspector)
        self._batch_safety_config = batch_safety_config
        self._time_source = time_source or monotonic_ns
        if not callable(self._time_source):
            raise TypeError("time_source must be callable")
        self._feedback_received_ns: int | None = None
        self._mirror: XArmMirrorModel | None = None
        if self._collision_guard.enabled:
            if asset_dir is None:
                raise XArmCollisionGuardUnavailable(
                    "The real xArm collision guard needs the MJCF body assets; "
                    "pass asset_dir"
                )
            try:
                from ..xarm_model import XArmMirrorModel as Mirror
            except ImportError as exc:
                if exc.name and exc.name.split(".", 1)[0] != "mujoco":
                    raise
                raise XArmCollisionGuardUnavailable(
                    "The real xArm collision guard requires MuJoCo body-model "
                    "support; install the sim extra"
                ) from exc
            self._mirror = Mirror(
                arms,
                asset_dir,
                head_rig=head_rig,
                camera_mounts=camera_mounts,
                frame_model=frame_model,
            )

    @property
    def lifecycle_state(self) -> str:
        return self._lifecycle.state

    @property
    def configs(self) -> dict[str, XArmBackendConfig]:
        return dict(self._configs)

    @property
    def collision_guard(self) -> XArmCollisionGuardConfig:
        return self._collision_guard

    @property
    def collision_guard_active(self) -> bool:
        return self._mirror is not None

    def _write_command_space(self, config: XArmBackendConfig) -> str:
        if self._mirror is not None:
            return f"xarm_joint_positions_{config.angle_unit}"
        return config.command_space

    def capabilities(self) -> BackendCapabilities:
        spaces = tuple(
            dict.fromkeys(
                self._write_command_space(config) for config in self._configs.values()
            )
        )
        return BackendCapabilities(
            spaces or ("xarm_base_pose_mm_rpy_deg",),
            ("tcp_pose_xyzw", "joint_positions"),
            "asynchronous_untimed",
            "sdk_state_stop",
            True,
            "explicit_prepare_from_fresh_measurement",
        )

    def connect(self) -> None:
        if self._closed:
            raise RuntimeError("A disconnected backend cannot be reopened")
        if self.lifecycle_state != "DISCONNECTED":
            self._lifecycle.connect()
            return
        if missing := sorted(set(self._arms) - set(self._configs)):
            raise XArmConnectionRefused(
                "Refusing to connect real xArm hardware without explicit "
                f"connection settings for {missing}"
            )
        opened: dict[str, XArmSdk] = {}
        try:
            for arm_id, config in self._configs.items():
                sdk = self._sdk_factory(config)
                opened[arm_id] = sdk
                _checked_values(
                    "get_position", sdk.get_position(is_radian=config.is_radian)
                )
        except BaseException as exc:
            self._disconnect_sdks(opened, primary_error=exc)
            raise
        self._sdks = opened
        self._lifecycle.connect()

    def prepare(self, target_ids=None) -> None:
        if self._mirror is not None and self._batch_safety_config is None:
            raise XArmCollisionGuardUnavailable(
                "The real xArm collision guard requires body.safety"
            )
        if self._mirror is not None:
            prepare_batch_geometry(self._mirror, self._batch_inspector)
        if target_ids is None and self.lifecycle_state in {"READY", "HOLD", "FAULT"}:
            if blocked := sorted(
                arm for arm, config in self._configs.items() if not config.enable_motion
            ):
                raise XArmMotionDisabled(
                    f"enable_motion is false for {blocked}; refusing to arm hardware"
                )
            # An interrupted prepare can leave an SDK armed before lifecycle changes.
            self._stop_required = True
            self._stopped_arms.clear()
            try:
                for arm_id, sdk in self._sdks.items():
                    config = self._configs[arm_id]
                    _checked("motion_enable", sdk.motion_enable(True))
                    _checked(
                        "set_mode",
                        sdk.set_mode(XARM_CONTROL_MODES[config.control_mode]),
                    )
                    _checked("set_state", sdk.set_state(XARM_STATE_MOTION))
            except BaseException as exc:
                try:
                    self._stop_all()
                except BaseException as stop_exc:
                    raise_or_note_cleanup(
                        [("stop after prepare failure", stop_exc)], exc
                    )
                    raise exc from stop_exc
                raise
        self._lifecycle.prepare(target_ids)

    def enable(self, target_ids=None) -> None:
        self._lifecycle.enable(target_ids)

    def hold(self, target_ids=None, *, reason: str) -> None:
        # Servo and online modes keep the last accepted target while no new
        # command is sent; the lifecycle rejects sends to held targets.
        self._lifecycle.hold(target_ids, reason=reason)

    def _stop_all(self) -> None:
        errors: list[str] = []
        interrupt: BaseException | None = None
        self._stop_required = bool(self._sdks.keys() - self._stopped_arms)
        for arm_id, sdk in self._sdks.items():
            if arm_id in self._stopped_arms:
                continue
            try:
                _checked("set_state", sdk.set_state(XARM_STATE_STOP))
            except BaseException as exc:  # noqa: BLE001 - stop every arm first.
                errors.append(f"{arm_id}: {type(exc).__name__}: {exc}")
                errors.extend(
                    f"{arm_id}: {note}" for note in getattr(exc, "__notes__", ())
                )
                if interrupt is None and not isinstance(exc, Exception):
                    interrupt = exc
            else:
                self._stopped_arms.add(arm_id)
        if interrupt is not None:
            interrupt.add_note("xArm stop failed: " + "; ".join(errors))
            raise interrupt
        if errors:
            raise XArmSdkError("xArm stop failed: " + "; ".join(errors))
        self._stop_required = False

    def stop(self) -> None:
        try:
            self._stop_all()
        except BaseException as exc:
            self._lifecycle.fault(f"stop failed: {exc}")
            raise
        self._lifecycle.stop()

    def fault(self, reason: str) -> None:
        self._lifecycle.fault(reason)
        self._stop_all()

    @staticmethod
    def _disconnect_sdks(
        sdks: Mapping[str, XArmSdk], *, primary_error: BaseException | None = None
    ) -> None:
        selected_error = primary_error
        release_failures: list[str] = []
        for arm_id, sdk in sdks.items():
            try:
                sdk.disconnect()
            except BaseException as exc:  # noqa: BLE001 - release every SDK first.
                release_failures.append(
                    f"xArm {arm_id} disconnect failed: {type(exc).__name__}: {exc}"
                )
                release_failures.extend(getattr(exc, "__notes__", ()))
                if selected_error is None or (
                    isinstance(selected_error, Exception)
                    and not isinstance(exc, Exception)
                ):
                    selected_error = exc
        if selected_error is None:
            return
        if primary_error is not None and selected_error is not primary_error:
            selected_error.add_note(
                f"Earlier xArm failure: {type(primary_error).__name__}: {primary_error}"
            )
            for note in getattr(primary_error, "__notes__", ()):
                selected_error.add_note(note)
        for failure in release_failures:
            if failure not in getattr(selected_error, "__notes__", ()):
                selected_error.add_note(failure)
        if selected_error is not primary_error:
            raise selected_error

    def disconnect(self) -> None:
        primary_error: BaseException | None = None
        try:
            if self._stop_required:
                self.stop()
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            sdks, self._sdks = self._sdks, {}
            self._closed = True
            self._stop_required = False
            try:
                self._disconnect_sdks(sdks, primary_error=primary_error)
            finally:
                self._lifecycle.disconnect()

    def _host_time_ns(self) -> int:
        value = self._time_source()
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("time_source must return integer nanoseconds")
        return value

    def _measure_states(self) -> tuple[dict[str, BodyState], dict[str, int]]:
        states = {}
        received_times = {}
        for arm_id, sdk in self._sdks.items():
            config = self._configs[arm_id]
            pose = xarm_pose_to_pose(
                _checked_values(
                    "get_position", sdk.get_position(is_radian=config.is_radian)
                ),
                angle_unit=config.angle_unit,
            )
            joint_feedback = sdk.get_servo_angle(is_radian=config.is_radian)
            # This is the host receipt time, not the sensor measurement time.
            received_times[arm_id] = self._host_time_ns()
            joints = xarm_joints_to_rad(
                _checked_values("get_servo_angle", joint_feedback),
                angle_unit=config.angle_unit,
            )
            states[arm_id] = BodyState(
                base_pose_to_body(self._arms[arm_id].mount, pose), joints
            )
        return states, received_times

    def _record_feedback(
        self, states: Mapping[str, BodyState], received_times: Mapping[str, int]
    ) -> None:
        if self._mirror is None:
            return
        try:
            self._mirror.synchronize(
                {
                    arm_id: tuple(state.joint_positions)
                    for arm_id, state in states.items()
                }
            )
        except (TypeError, ValueError) as exc:
            raise XArmSdkError(
                f"xArm joint feedback cannot synchronize the collision mirror: {exc}"
            ) from exc
        self._feedback_received_ns = min(received_times.values())

    def observe(self) -> dict[str, BodyState]:
        if not self._sdks:
            raise RuntimeError("Cannot observe a disconnected xArm backend")
        states, received_times = self._measure_states()
        self._record_feedback(states, received_times)
        return states

    def _collision_feedback_status(self) -> tuple[dict[str, Any], str | None]:
        """Check freshness of the mirror against the host monotonic clock."""
        evidence: dict[str, Any] = {
            "implementation": "mujoco_mjcf_mirror",
            "feedback_time_basis": "oldest_host_monotonic_receive_ns",
            "feedback_max_age_ns": self._collision_guard.feedback_max_age_ns,
            "prediction_scope": "all_commanded_arms_in_one_predicted_body_configuration",
        }
        if self._mirror is not None and self._mirror.grippers:
            evidence["gripper_state_source"] = "unmeasured_mjcf_mirror_state"
        try:
            now_ns = self._host_time_ns()
        except Exception as exc:  # noqa: BLE001 - fail closed when freshness is unknowable.
            evidence.update(
                {
                    "decision": "reject",
                    "feedback_received": self._feedback_received_ns is not None,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
            return evidence, "collision_feedback_clock_error"

        received_ns = self._feedback_received_ns
        evidence["feedback_received"] = received_ns is not None
        if received_ns is None:
            evidence["decision"] = "reject"
            return evidence, "collision_feedback_missing"
        age_ns = now_ns - received_ns
        evidence["feedback_age_ns"] = age_ns
        if age_ns < 0:
            evidence["decision"] = "reject"
            evidence["error"] = {
                "type": "ClockRegression",
                "message": "feedback receive time is later than the current host time",
            }
            return evidence, "collision_feedback_clock_error"
        if age_ns > self._collision_guard.feedback_max_age_ns:
            evidence["decision"] = "reject"
            return evidence, "collision_feedback_stale"
        evidence["decision"] = "pass"
        return evidence, None

    def _guard_rejection(
        self, command: ArmCommand, reason: str, evidence: dict[str, Any]
    ) -> ArmCommandResult:
        return ArmCommandResult(
            command.target_id,
            command.command_id,
            "rejected",
            reason,
            SendResult(
                None,
                self._write_command_space(self._configs[command.target_id]),
                (),
                reason,
                evidence={"collision_guard": evidence},
            ),
            attempted=False,
        )

    def _write_batch_command(
        self,
        command: ArmCommand,
        values: tuple[float, ...],
        *,
        joint_command: bool,
    ) -> int:
        """Invoke one SDK write; tests may fault this narrow hardware boundary."""
        config = self._configs[command.target_id]
        sdk = self._sdks[command.target_id]
        if joint_command:
            return sdk.set_servo_angle_j(list(values), is_radian=config.is_radian)
        if config.control_mode == "servo_cartesian":
            return sdk.set_servo_cartesian(list(values), is_radian=config.is_radian)
        return sdk.set_position(*values, is_radian=config.is_radian, wait=False)

    def _abort_batch(
        self,
        results: list[ArmCommandResult],
        failed: ArmCommandResult,
        remaining: tuple[ArmCommand, ...],
        *,
        abort_reason: str,
        evidence: dict[str, Any],
        skipped_evidence: dict[str, Any] | None = None,
    ) -> BatchSendResult:
        results.append(failed)
        results.extend(
            not_sent_arm_result(item, abort_reason, evidence=skipped_evidence)
            for item in remaining
        )
        return BatchSendResult(
            tuple(results),
            True,
            failed.reason,
            evidence,
            stop_failure=self._stop_after_batch_failure(
                f"{failed.target_id}: {failed.reason}"
            ),
        )

    def _stop_after_batch_failure(
        self, reason: str
    ) -> dict[str, str | int | None] | None:
        try:
            self.fault(reason)
        except BaseException as exc:  # noqa: BLE001 - defer until receipts are recorded.
            return control_exception_payload(exc)
        return None

    def _hand_batch_rejection_reason(self) -> str:
        if not any(arm.gripper is not None for arm in self._arms.values()):
            return ""
        model = gripper_motion_model(self._batch_safety_config)
        if model == "unmodeled":
            return "batch_hand_geometry_unmodeled"
        if model == "bounded_at_snapshot":
            return "batch_hand_feedback_missing"
        if model not in {"fixed_at_snapshot", "full_travel_envelope"}:
            return "batch_hand_geometry_unknown"
        if model == "fixed_at_snapshot":
            # The current real facade has no gripper feedback channel, so it cannot
            # establish fresh stationary evidence for a fixed hand snapshot.
            return "batch_hand_feedback_missing"
        return ""

    def _prepare_batch(
        self, items: tuple[ArmCommand, ...]
    ) -> BatchSendResult | tuple[XArmBatchPreparation | None, dict[str, Any]]:
        preflight = []
        for command in items:
            config = self._configs.get(command.target_id)
            reason = ""
            if command.target_id not in self._arms:
                reason = "unknown_target"
            elif self.lifecycle_state != "RUNNING" or config is None:
                reason = "backend_not_running"
            elif command.target_id in self._lifecycle.target_holds:
                reason = (
                    f"target_held:{self._lifecycle.target_holds[command.target_id]}"
                )
            elif (
                self._mirror is not None
                and XARM_CONTROL_MODES[config.control_mode]
                != XARM_CONTROL_MODES["servo_cartesian"]
            ):
                reason = "sdk_joint_route_unavailable"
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
        if hand_reason and self._mirror is not None:
            results = tuple(
                rejected_arm_result(command, hand_reason) for command in items
            )
            return BatchSendResult(results, False, hand_reason)

        guard_evidence: dict[str, Any] = {"implementation": "collision_guard_disabled"}
        preparation = None
        if self._mirror is not None:
            guard_evidence, feedback_reason = self._collision_feedback_status()
            if feedback_reason is not None:
                rejected = tuple(
                    self._guard_rejection(command, feedback_reason, guard_evidence)
                    for command in items
                )
                return BatchSendResult(rejected, False, feedback_reason, guard_evidence)
            preparation = prepare_xarm_batch(
                items,
                self._mirror,
                self._batch_inspector,
                self._batch_safety_config,
            )
            guard_evidence = {
                **guard_evidence,
                "prediction": preparation.evidence,
            }
            if not preparation.write_authorized:
                rejected = tuple(
                    self._guard_rejection(command, rejection.reason, guard_evidence)
                    for command, rejection in zip(
                        items, preparation.rejections, strict=True
                    )
                )
                return BatchSendResult(
                    rejected, False, preparation.reason, guard_evidence
                )
        return preparation, guard_evidence

    def _fail_batch_preflight(
        self, items: tuple[ArmCommand, ...], exc: BaseException
    ) -> BatchSendResult:
        reason = type(exc).__name__
        return BatchSendResult(
            tuple(not_sent_arm_result(command, reason) for command in items),
            False,
            reason,
            preflight_failure=control_exception_payload(exc),
            stop_failure=self._stop_after_batch_failure(f"batch preflight: {reason}"),
        )

    def send_batch(self, commands) -> BatchSendResult:
        items = validated_arm_commands(commands)
        try:
            preflight = self._prepare_batch(items)
        except BaseException as exc:  # noqa: BLE001 - no command reached an SDK.
            return self._fail_batch_preflight(items, exc)
        if isinstance(preflight, BatchSendResult):
            return preflight
        preparation, guard_evidence = preflight

        results: list[ArmCommandResult] = []
        for index, command in enumerate(items):
            config = self._configs[command.target_id]
            dispatch_guard = guard_evidence
            feedback_reason = None
            joint_command = self._mirror is not None
            values: tuple[float, ...] | None = None
            try:
                if joint_command:
                    assert preparation is not None
                    values = xarm_joints_from_rad(
                        preparation.joints[command.target_id],
                        angle_unit=config.angle_unit,
                    )
                else:
                    values = pose_to_xarm_pose(
                        body_pose_to_base(
                            self._arms[command.target_id].mount, command.target
                        ),
                        angle_unit=config.angle_unit,
                    )
                if preparation is not None:
                    dispatch_guard, feedback_reason = self._collision_feedback_status()
                    dispatch_guard["prediction"] = preparation.evidence
            except BaseException as exc:  # noqa: BLE001
                # Converted values mean dispatch reached the freshness recheck.
                if values is not None and not results:
                    return self._fail_batch_preflight(items, exc)
                reason = type(exc).__name__
                evidence = {"collision_guard": dispatch_guard} if dispatch_guard else {}
                return self._abort_batch(
                    results,
                    ArmCommandResult(
                        command.target_id,
                        command.command_id,
                        "rejected",
                        reason,
                        SendResult(
                            None,
                            self._write_command_space(config),
                            (),
                            reason,
                            evidence=evidence,
                        ),
                        control_exception_payload(exc),
                        attempted=False,
                    ),
                    items[index + 1 :],
                    abort_reason="batch_aborted_after_rejected_write",
                    evidence=evidence,
                )
            evidence = {"collision_guard": dispatch_guard} if dispatch_guard else {}
            if feedback_reason is not None:
                if not results:
                    rejected = tuple(
                        self._guard_rejection(item, feedback_reason, dispatch_guard)
                        for item in items
                    )
                    return BatchSendResult(
                        rejected, False, feedback_reason, dispatch_guard
                    )
                return self._abort_batch(
                    results,
                    self._guard_rejection(command, feedback_reason, dispatch_guard),
                    items[index + 1 :],
                    abort_reason=feedback_reason,
                    evidence=evidence,
                    skipped_evidence=evidence,
                )
            try:
                code = self._write_batch_command(
                    command, values, joint_command=joint_command
                )
            except BaseException as exc:  # noqa: BLE001
                reason = type(exc).__name__
                return self._abort_batch(
                    results,
                    ArmCommandResult(
                        command.target_id,
                        command.command_id,
                        "unknown",
                        reason,
                        SendResult(
                            None,
                            self._write_command_space(config),
                            values,
                            reason,
                            evidence=evidence,
                        ),
                        control_exception_payload(exc),
                        attempted=True,
                    ),
                    items[index + 1 :],
                    abort_reason="batch_aborted_after_unknown_write",
                    evidence=evidence,
                )
            if code != 0:
                reason = f"sdk_error:{code}"
                return self._abort_batch(
                    results,
                    ArmCommandResult(
                        command.target_id,
                        command.command_id,
                        "rejected",
                        reason,
                        SendResult(
                            None,
                            self._write_command_space(config),
                            values,
                            reason,
                            evidence=evidence,
                        ),
                        attempted=True,
                    ),
                    items[index + 1 :],
                    abort_reason="batch_aborted_after_rejected_write",
                    evidence=evidence,
                )
            executed_target = command.target
            if preparation is not None and preparation.executed_targets is not None:
                executed_target = preparation.executed_targets.get(
                    command.target_id, command.target
                )
            results.append(
                ArmCommandResult(
                    command.target_id,
                    command.command_id,
                    "accepted",
                    "",
                    SendResult(
                        executed_target,
                        self._write_command_space(config),
                        values,
                        evidence=evidence,
                    ),
                    attempted=True,
                )
            )
        return BatchSendResult(
            tuple(results), True, "", {"collision_guard": guard_evidence}
        )

    def send(self, target_id: str, target: Pose) -> SendResult:
        batch = self.send_batch((ArmCommand(target_id, target),))
        result = batch.results[0]
        stop = batch.stop_failure
        failure = batch.preflight_failure or result.exception
        if failure is not None:
            interrupt = restore_control_interrupt(failure)
            if interrupt is not None:
                if stop is not None:
                    interrupt.add_note(str(stop["message"]))
                raise interrupt
        if (
            stop is not None
            and (interrupt := restore_control_interrupt(stop)) is not None
        ):
            detail = result.reason
            if failure is not None:
                detail = f"{failure['type']}: {failure['message']}"
            interrupt.add_note(f"{result.target_id}: {result.outcome}: {detail}")
            raise interrupt
        if failure is not None and (
            batch.preflight_failure is not None or result.outcome == "unknown"
        ):
            error = RuntimeError(failure["message"])
            if stop is not None:
                error.add_note(str(stop["message"]))
            raise error
        assert result.send_result is not None
        if stop is not None:
            return replace(
                result.send_result,
                reason=f"{result.reason}; stop_failed:{stop['message']}",
            )
        return result.send_result

    def advance(self, dt_ns: int) -> None:
        """Real time cannot be advanced; only validate the logical request."""
        if dt_ns < 0:
            raise ValueError("Time cannot move backwards")
        if self.lifecycle_state not in {"READY", "ARMED", "RUNNING", "HOLD"}:
            raise ValueError(f"Cannot advance while {self.lifecycle_state}")

    def close(self) -> None:
        self.disconnect()
