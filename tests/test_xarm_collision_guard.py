"""Mock-SDK tests for the real xArm pre-send collision guard."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from math import degrees
from pathlib import Path
from typing import Any

import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.backends import open_backend
from body_integration_toolkit.backends.real import xarm
from body_integration_toolkit.backends.real.xarm import (
    XARM_STATE_STOP,
    XArmBackendConfig,
    XArmCollisionGuardConfig,
    XArmCollisionGuardUnavailable,
    XArmHardwareBackend,
)
from body_integration_toolkit.backends.server import BackendNodeSession
from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.body_safety import AxisAlignedBounds
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.runtime import ControlEpisode, raise_if_control_fault
from body_integration_toolkit.scenario import Experiment, frames
from body_integration_toolkit.transport import arrow_packet, decode_arrow_packet
from body_integration_toolkit.workflow.backend_client import RemoteBodyBackend
from body_integration_toolkit.workflow.body_server import WorkflowBodyServer
from body_integration_toolkit.workflow.control import WorkflowControlRunner
from tests.xarm_fixtures import checked_single_target_batch_inspector

mujoco = pytest.importorskip("mujoco")
XArmMirrorModel = import_module(
    "body_integration_toolkit.backends.xarm_model"
).XArmMirrorModel
MujocoBackend = import_module(
    "body_integration_toolkit.backends.sim.mujoco"
).MujocoBackend


ROOT = Path(__file__).resolve().parents[1]
DUAL_BODY = ROOT / "configs" / "bodies" / "dual_xarm7.yaml"
MODELS = ROOT / "models"
FEEDBACK_MAX_AGE_NS = 10_000_000
_START_NS = 1_000_000_000


def _sdk_tcp_values(joint_positions: tuple[float, ...]) -> tuple[float, ...]:
    """Return the SDK flange pose for joints in the upstream no-hand model."""
    model = mujoco.MjModel.from_xml_path(str(MODELS / "xarm7" / "xarm7_nohand.xml"))
    data = mujoco.MjData(model)
    data.qpos[:] = joint_positions
    mujoco.mj_forward(model, data)
    site = model.site("attachment_site").id
    base = model.body("link_base").id
    base_rotation = data.xmat[base].reshape(3, 3)
    relative_position = base_rotation.T @ (data.site_xpos[site] - data.xpos[base])
    relative_rotation = base_rotation.T @ data.site_xmat[site].reshape(3, 3)
    rpy = Rotation.from_matrix(relative_rotation).as_euler("xyz")
    return (*(float(v) * 1000.0 for v in relative_position), *rpy)


class GuardedFakeXArm:
    """SDK fake whose feedback is kinematically consistent with the body."""

    def __init__(
        self,
        config: XArmBackendConfig,
        joint_positions: tuple[float, ...],
        *,
        send_code: int = 0,
    ) -> None:
        self.config = config
        self.calls: list[tuple[Any, ...]] = []
        self.send_code = send_code
        self._joints_rad = joint_positions
        self._tcp_rad = _sdk_tcp_values(joint_positions)

    def get_position(self, is_radian=None):
        self.calls.append(("get_position", is_radian))
        pose = list(self._tcp_rad)
        if not is_radian:
            pose[3:] = [degrees(value) for value in pose[3:]]
        return 0, pose

    def get_servo_angle(self, servo_id=None, is_radian=None):
        self.calls.append(("get_servo_angle", is_radian))
        if is_radian:
            return 0, list(self._joints_rad)
        return 0, [degrees(value) for value in self._joints_rad]

    def motion_enable(self, enable=True):
        self.calls.append(("motion_enable", enable))
        return 0

    def set_mode(self, mode=0):
        self.calls.append(("set_mode", mode))
        return 0

    def set_state(self, state=0):
        self.calls.append(("set_state", state))
        return 0

    def set_servo_angle_j(self, angles, *, is_radian):
        self.calls.append(
            ("set_servo_angle_j", tuple(angles), {"is_radian": is_radian})
        )
        return self.send_code

    def set_servo_cartesian(self, mvpose, *args, **kwargs):
        self.calls.append(("set_servo_cartesian", tuple(mvpose), kwargs))
        return self.send_code

    def set_position(self, *args, **kwargs):
        self.calls.append(("set_position", args, kwargs))
        return self.send_code

    def disconnect(self):
        self.calls.append(("disconnect",))


def _factory(opened: dict[str, GuardedFakeXArm], joints: dict[str, tuple[float, ...]]):
    def factory(config: XArmBackendConfig) -> GuardedFakeXArm:
        opened[config.arm_id] = GuardedFakeXArm(config, joints[config.arm_id])
        return opened[config.arm_id]

    return factory


def _make_backend(
    opened: dict[str, GuardedFakeXArm],
    now: list[int],
    *,
    collision_guard: XArmCollisionGuardConfig | None = None,
    time_source=None,
    production_geometry: bool = False,
) -> tuple[XArmHardwareBackend, Any]:
    body = load_body(DUAL_BODY)
    assert body.safety is not None
    joints = {arm.id: arm.initial_joints for arm in body.arms}
    configs = {
        arm.id: XArmBackendConfig(arm.id, f"192.0.2.{index}", enable_motion=True)
        for index, arm in enumerate(body.arms, start=10)
    }
    backend = XArmHardwareBackend(
        body.arms,
        configs,
        sdk_factory=_factory(opened, joints),
        asset_dir=MODELS,
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        collision_guard=collision_guard
        or XArmCollisionGuardConfig(feedback_max_age_ns=FEEDBACK_MAX_AGE_NS),
        time_source=time_source or (lambda: now[0]),
        batch_inspector=None
        if production_geometry
        else checked_single_target_batch_inspector,
        batch_safety_config=(
            replace(body.safety, gripper_motion_model="full_travel_envelope")
            if production_geometry
            else {
                "test": "checked-single-target",
                "gripper_motion_model": "full_travel_envelope",
            }
        ),
    )
    return backend, body


def _running(backend: XArmHardwareBackend) -> None:
    backend.connect()
    backend.prepare()
    backend.enable()


def _nominal_mirror() -> XArmMirrorModel:
    body = load_body(DUAL_BODY)
    return XArmMirrorModel(
        body.arms,
        MODELS,
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
    )


def _nominal_tcp(arm_id: str) -> Pose:
    pose = _nominal_mirror().tcp_pose(arm_id)
    x, y, z = (float(v) for v in pose.position)
    qx, qy, qz, qw = (float(v) for v in pose.quaternion_xyzw)
    return Pose((x, y, z), (qx, qy, qz, qw))


def _clear_tcp_target(arm_id: str) -> Pose:
    pose = _nominal_tcp(arm_id)
    x, y, z = pose.position
    return Pose((x + 0.01, y, z), pose.quaternion_xyzw)


def _writes(sdk: GuardedFakeXArm) -> list[tuple[Any, ...]]:
    return [
        call
        for call in sdk.calls
        if call[0] in {"set_servo_angle_j", "set_servo_cartesian", "set_position"}
    ]


def test_missing_feedback_rejects_before_hardware_then_first_observe_allows_send():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend, _ = _make_backend(opened, now)
    _running(backend)
    target = _clear_tcp_target("left_arm")

    missing = backend.send("left_arm", target)

    assert missing.accepted_target is None
    assert missing.sent_values == ()
    assert missing.reason == "collision_feedback_missing"
    guard = missing.evidence["collision_guard"]
    assert guard["decision"] == "reject"
    assert guard["feedback_received"] is False
    assert guard["feedback_max_age_ns"] == FEEDBACK_MAX_AGE_NS
    assert _writes(opened["left_arm"]) == []

    backend.observe()
    accepted = backend.send("left_arm", target)

    assert accepted.accepted_target == target
    assert accepted.reason == ""
    assert accepted.evidence["collision_guard"]["decision"] == "pass"
    assert len(_writes(opened["left_arm"])) == 1
    backend.close()


def test_feedback_age_uses_the_oldest_per_arm_receive_completion():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]

    def advancing_clock() -> int:
        value = now[0]
        now[0] += 1_000_000
        return value

    backend, _ = _make_backend(opened, now, time_source=advancing_clock)
    _running(backend)
    backend.observe()

    result = backend.send("left_arm", _clear_tcp_target("left_arm"))

    assert result.accepted_target is not None
    guard = result.evidence["collision_guard"]
    assert guard["feedback_time_basis"] == "oldest_host_monotonic_receive_ns"
    assert guard["feedback_age_ns"] == 3_000_000
    backend.close()


def test_stale_feedback_rejects_before_hardware_and_fresh_observe_recovers():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend, _ = _make_backend(opened, now)
    _running(backend)
    backend.observe()
    target = _clear_tcp_target("left_arm")
    now[0] += FEEDBACK_MAX_AGE_NS + 1

    stale = backend.send("left_arm", target)

    assert stale.accepted_target is None
    assert stale.sent_values == ()
    assert stale.reason == "collision_feedback_stale"
    guard = stale.evidence["collision_guard"]
    assert guard["feedback_received"] is True
    assert guard["feedback_age_ns"] == FEEDBACK_MAX_AGE_NS + 1
    assert guard["feedback_max_age_ns"] == FEEDBACK_MAX_AGE_NS
    assert _writes(opened["left_arm"]) == []

    backend.observe()
    accepted = backend.send("left_arm", target)
    assert accepted.accepted_target == target
    assert len(_writes(opened["left_arm"])) == 1
    backend.close()


def test_arm_arm_collision_is_rejected_before_hardware_with_contact_evidence():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend, _ = _make_backend(opened, now)
    _running(backend)
    backend.observe()
    nominal = _nominal_tcp("left_arm")
    target = Pose(
        (nominal.position[0], 0.0, nominal.position[2]), nominal.quaternion_xyzw
    )

    result = backend.send("left_arm", target)

    assert result.accepted_target is None
    assert result.sent_values == ()
    assert result.reason == "ik_target_in_collision"
    prediction = result.evidence["collision_guard"]["prediction"]
    assert prediction["batch_status"] == "ik_target_in_collision"
    arm_prediction = prediction["arms"]["left_arm"]
    assert arm_prediction["outcome"] == "ik_target_in_collision"
    assert arm_prediction["distance_convention"] == "negative_distance_is_penetration_m"
    contacts = arm_prediction["contacts"]
    assert any(
        (
            contact["body1"].startswith("left_arm/")
            and contact["body2"].startswith("right_arm/")
        )
        or (
            contact["body1"].startswith("right_arm/")
            and contact["body2"].startswith("left_arm/")
        )
        for contact in contacts
    )
    assert all(contact["distance_m"] < 0.0 for contact in contacts)
    assert _writes(opened["left_arm"]) == []
    assert _writes(opened["right_arm"]) == []
    backend.close()


def test_arm_frame_collision_is_rejected_before_hardware_with_frame_evidence():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend, _ = _make_backend(opened, now)
    _running(backend)
    backend.observe()
    nominal = _nominal_tcp("left_arm")
    target = Pose((0.0, 0.0, 1.1), nominal.quaternion_xyzw)

    result = backend.send("left_arm", target)

    assert result.accepted_target is None
    assert result.reason == "ik_target_in_collision"
    contacts = result.evidence["collision_guard"]["prediction"]["arms"]["left_arm"][
        "contacts"
    ]
    assert any(
        contact["geom1"].startswith("frame/") or contact["geom2"].startswith("frame/")
        for contact in contacts
    )
    assert any(
        contact["body1"] == "world" or contact["body2"] == "world"
        for contact in contacts
    )
    assert _writes(opened["left_arm"]) == []
    backend.close()


def test_gripper_internal_contact_does_not_block_collision_free_target():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend, _ = _make_backend(opened, now)
    _running(backend)
    backend.observe()
    mirror = backend._mirror
    assert mirror is not None
    prefix = "left_arm/gripper"
    joints = [
        "left_driver_joint",
        "right_driver_joint",
        "left_finger_joint",
        "right_finger_joint",
    ]
    addresses = mirror.model.jnt_qposadr[
        [mirror.model.joint(f"{prefix}/{name}").id for name in joints]
    ]
    mirror.data.qpos[addresses] = (0.4, 0.4, -0.5, -0.5)
    mujoco.mj_forward(mirror.model, mirror.data)
    assert mirror.data.ncon > 0

    target = _clear_tcp_target("left_arm")
    result = backend.send("left_arm", target)

    assert result.accepted_target == target
    assert result.reason == ""
    assert result.evidence["collision_guard"]["prediction"]["batch_status"] == "clear"
    assert len(_writes(opened["left_arm"])) == 1
    backend.close()


def test_collision_free_target_reaches_hardware_with_guard_pass_evidence():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend, _ = _make_backend(opened, now)
    _running(backend)
    backend.observe()
    target = _clear_tcp_target("right_arm")

    result = backend.send("right_arm", target)

    assert result.accepted_target == target
    assert result.reason == ""
    assert result.sent_values
    guard = result.evidence["collision_guard"]
    assert guard["implementation"] == "mujoco_mjcf_mirror"
    assert guard["decision"] == "pass"
    assert guard["feedback_age_ns"] == 0
    assert guard["prediction"]["batch_status"] == "clear"
    assert guard["gripper_state_source"] == "unmeasured_mjcf_mirror_state"
    assert len(guard["prediction"]["arms"]["right_arm"]["joint_positions_rad"]) == 7
    assert len(_writes(opened["right_arm"])) == 1
    assert _writes(opened["left_arm"]) == []
    backend.close()


def test_registry_constructs_real_backend_with_collision_guard_enabled_by_default():
    options = {
        "arms": {
            "left_arm": {"ip": "192.0.2.10", "enable_motion": True},
            "right_arm": {"ip": "192.0.2.11", "enable_motion": True},
        }
    }

    guarded = open_backend(DUAL_BODY, "real/xarm", MODELS, options=options)

    assert isinstance(guarded, XArmHardwareBackend)
    assert guarded.collision_guard.enabled
    assert guarded.collision_guard.feedback_max_age_ns == 50_000_000
    assert guarded.collision_guard_active

    with pytest.raises(
        XArmCollisionGuardUnavailable, match="requires the collision guard"
    ):
        open_backend(
            DUAL_BODY,
            "real/xarm",
            MODELS,
            options={**options, "collision_guard": {"enabled": False}},
        )


def test_sim_and_real_backends_report_the_same_target_guard_outcomes():
    body = load_body(DUAL_BODY)
    assert body.safety is not None
    sim = MujocoBackend(
        body.arms,
        MODELS,
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        batch_inspector=None,
        batch_safety_config=replace(
            body.safety, gripper_motion_model="full_travel_envelope"
        ),
    )
    sim.connect()
    sim.prepare()
    sim.enable()
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    real, _ = _make_backend(opened, now, production_geometry=True)
    _running(real)
    sim_geometry = sim._safety_mirror._safety_geometry
    assert real._mirror is not None
    real_geometry = real._mirror._safety_geometry
    assert sim_geometry is not None and real_geometry is not None
    real.observe()

    nominal = _nominal_tcp("left_arm")
    targets = {
        "clear": _clear_tcp_target("left_arm"),
        "arm_arm_collision": Pose(
            (nominal.position[0], 0.0, nominal.position[2]), nominal.quaternion_xyzw
        ),
        "arm_frame_collision": Pose((0.0, 0.0, 1.1), nominal.quaternion_xyzw),
    }

    outcomes = {}
    scaling_fractions = {}
    scaling_reasons = {}
    for label, target in targets.items():
        sim_result = sim.send("left_arm", target)
        real_result = real.send("left_arm", target)
        outcomes[label] = (sim_result.reason, real_result.reason)
        assert real_result.reason == sim_result.reason
        scaling = sim_result.evidence.get("batch_inspection", {}).get("motion_scaling")
        if scaling is not None:
            scaling_fractions[label] = scaling["fraction"]
            scaling_reasons[label] = scaling["original_reason"]

    assert sim._safety_mirror._safety_geometry is sim_geometry
    assert real._mirror._safety_geometry is real_geometry
    # Collision and workspace-boundary outcomes are not hard rejections: both
    # backends execute the largest certifiable prefix of the motion.
    assert outcomes == {
        "clear": ("", ""),
        "arm_arm_collision": ("", ""),
        "arm_frame_collision": ("", ""),
    }
    assert scaling_reasons["arm_frame_collision"] == "tcp_outside_workspace_bounds"
    for label in ("arm_arm_collision", "arm_frame_collision"):
        assert 0.0 < scaling_fractions[label] < 1.0
    sim.close()
    real.close()


def _batch_commands(backend) -> tuple:
    from body_integration_toolkit.contracts import ArmCommand

    commands = []
    for index, arm in enumerate(("left_arm", "right_arm"), start=1):
        pose = backend.observe()[arm].pose
        x, y, z = pose.position
        target = Pose((x + 0.01, y, z), pose.quaternion_xyzw)
        commands.append(ArmCommand(arm, target, index))
    return tuple(commands)


def _multi_write_backend(opened, now):
    backend, _ = _make_backend(opened, now, production_geometry=True)
    _running(backend)
    backend.observe()
    return backend


def test_real_clear_batch_uses_validated_joint_solution_for_both_arms():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)

    batch = backend.send_batch(_batch_commands(backend))

    assert batch.write_authorized
    assert [result.outcome for result in batch.results] == ["accepted", "accepted"]
    for result in batch.results:
        assert result.send_result is not None
        assert result.send_result.command_space == "xarm_joint_positions_deg"
        assert len(result.send_result.sent_values) == 7
        writes = _writes(opened[result.target_id])
        assert len(writes) == 1 and writes[0][0] == "set_servo_angle_j"
    backend.close()


def test_feedback_expiring_during_geometry_blocks_the_entire_batch():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    inspect = backend._batch_inspector

    def slow_inspect(*args):
        result = inspect(*args)
        now[0] += FEEDBACK_MAX_AGE_NS + 1
        return result

    backend._batch_inspector = slow_inspect
    batch = backend.send_batch(_batch_commands(backend))

    assert not batch.write_authorized
    assert batch.reason == "collision_feedback_stale"
    for result in batch.results:
        assert result.outcome == "rejected" and not result.attempted
        assert result.send_result is not None
        guard = result.send_result.evidence["collision_guard"]
        assert guard["decision"] == "reject"
        assert guard["feedback_age_ns"] == FEEDBACK_MAX_AGE_NS + 1
        assert "prediction" in guard
    assert all(_writes(sdk) == [] for sdk in opened.values())
    assert backend.lifecycle_state == "RUNNING"
    backend.close()


def test_feedback_age_includes_state_construction_after_joint_read(monkeypatch):
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    commands = _batch_commands(backend)
    make_state = xarm.BodyState
    delayed = False

    def slow_state(*args):
        nonlocal delayed
        if not delayed:
            now[0] += FEEDBACK_MAX_AGE_NS + 1
            delayed = True
        return make_state(*args)

    monkeypatch.setattr(xarm, "BodyState", slow_state)
    backend.observe()
    batch = backend.send_batch(commands)

    assert not batch.write_authorized
    assert batch.reason == "collision_feedback_stale"
    assert all(
        result.outcome == "rejected" and not result.attempted
        for result in batch.results
    )
    assert all(_writes(sdk) == [] for sdk in opened.values())
    backend.close()


def test_feedback_expiring_after_first_sdk_write_stops_partial_batch(monkeypatch):
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    write = opened["left_arm"].set_servo_angle_j

    def slow_write(angles, *, is_radian):
        code = write(angles, is_radian=is_radian)
        now[0] += FEEDBACK_MAX_AGE_NS + 1
        return code

    monkeypatch.setattr(opened["left_arm"], "set_servo_angle_j", slow_write)
    batch = backend.send_batch(_batch_commands(backend))

    assert batch.write_authorized
    assert batch.reason == "collision_feedback_stale"
    left, right = batch.results
    assert left.outcome == "accepted" and left.attempted
    assert right.outcome == "rejected" and not right.attempted
    assert left.send_result is not None and right.send_result is not None
    assert left.send_result.evidence["collision_guard"]["decision"] == "pass"
    stale_guard = right.send_result.evidence["collision_guard"]
    assert stale_guard["decision"] == "reject"
    assert stale_guard["feedback_age_ns"] == FEEDBACK_MAX_AGE_NS + 1
    assert batch.evidence["collision_guard"] == stale_guard
    assert len(_writes(opened["left_arm"])) == 1
    assert _writes(opened["right_arm"]) == []
    assert backend.lifecycle_state == "FAULT"
    assert all(("set_state", XARM_STATE_STOP) in sdk.calls for sdk in opened.values())
    backend.close()


@pytest.mark.parametrize("interrupted_arm", [None, "left_arm", "right_arm"])
def test_runtime_preserves_partial_batch_fault_and_arm_receipts(
    monkeypatch, interrupted_arm
):
    ex = Experiment.load(ROOT / "configs" / "experiments" / "dual_xarm7_demo.yaml")
    episode = ex.select("equal")[0]
    trial = ControlEpisode(
        ex, dict(ex.control_parameters), clock_id=ex.session_clock_id, clock_epoch=0
    )
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    observe = backend.observe
    mark_fault = backend.fault
    fault_calls = []

    def timed_observe():
        # Provide session-clock evidence to runtime without changing the guard clock.
        return {
            arm: replace(
                state,
                observed_time_ns=0,
                available_time_ns=0,
                clock_id=ex.session_clock_id,
                clock_epoch=0,
            )
            for arm, state in observe().items()
        }

    def record_fault(reason):
        fault_calls.append(reason)
        mark_fault(reason)

    def unexpected_hold(*args, **kwargs):
        pytest.fail("runtime requested a hold after the backend faulted")

    monkeypatch.setattr(backend, "observe", timed_observe)
    monkeypatch.setattr(backend, "fault", record_fault)
    monkeypatch.setattr(backend, "hold", unexpected_hold)
    write = opened["left_arm"].set_servo_angle_j

    def slow_write(angles, *, is_radian):
        code = write(angles, is_radian=is_radian)
        now[0] += FEEDBACK_MAX_AGE_NS + 1
        return code

    monkeypatch.setattr(opened["left_arm"], "set_servo_angle_j", slow_write)
    if interrupted_arm is not None:
        sdk = opened[interrupted_arm]
        set_state = sdk.set_state

        def interrupt_stop_once(state):
            result = set_state(state)
            if state == XARM_STATE_STOP:
                monkeypatch.setattr(sdk, "set_state", set_state)
                raise KeyboardInterrupt("injected stop interrupt")
            return result

        monkeypatch.setattr(sdk, "set_state", interrupt_stop_once)

    record = trial.step(next(frames(ex, episode)), backend)

    assert record["control_fault"]["operation"] == "send"
    assert record["control_fault"]["message"] == "collision_feedback_stale"
    left = record["targets"]["left_arm"]["command_result"]
    right = record["targets"]["right_arm"]["command_result"]
    assert left["outcome"] == "accepted" and left["attempted"]
    assert right["outcome"] == "rejected" and not right["attempted"]
    assert right["reason"] == "collision_feedback_stale"
    assert fault_calls == ["right_arm: collision_feedback_stale"]
    assert all(
        target["lifecycle"]["state_after"] == "FAULT"
        for target in record["targets"].values()
    )
    assert len(_writes(opened["left_arm"])) == 1 and not _writes(opened["right_arm"])
    assert backend.lifecycle_state == "FAULT"
    assert all(
        sdk.calls.count(("set_state", XARM_STATE_STOP)) == 1 for sdk in opened.values()
    )
    if interrupted_arm is not None:
        stop_failure = record["control_fault"]["stop_failure"]
        assert stop_failure["type"] == "KeyboardInterrupt"
        assert "injected stop interrupt" in stop_failure["message"]
        assert interrupted_arm in stop_failure["message"]
        with pytest.raises(KeyboardInterrupt, match="injected stop interrupt"):
            raise_if_control_fault(record)
    backend.close()
    for arm, sdk in opened.items():
        assert sdk.calls.count(("set_state", XARM_STATE_STOP)) == (
            2 if arm == interrupted_arm else 1
        )


class StopRequested(KeyboardInterrupt):
    pass


@pytest.mark.parametrize("boundary", ["direct", "dora"])
@pytest.mark.parametrize(
    ("failure", "stop_interrupt", "outcome", "attempted", "reason"),
    [
        (
            "sdk_code",
            KeyboardInterrupt("injected stop"),
            "rejected",
            True,
            "sdk_error:19",
        ),
        ("sdk_code", SystemExit(17), "rejected", True, "sdk_error:19"),
        (
            "geometry",
            KeyboardInterrupt("injected stop"),
            "not_sent",
            False,
            "SystemExit",
        ),
        ("initial_feedback", SystemExit(17), "not_sent", False, "OSError"),
        ("first_write_clock", SystemExit(23), "not_sent", False, "SystemExit"),
        ("second_write_clock", SystemExit(23), "rejected", False, "SystemExit"),
        (
            "sdk_exception",
            KeyboardInterrupt("injected stop"),
            "unknown",
            True,
            "OSError",
        ),
        (
            "conversion",
            KeyboardInterrupt("injected stop"),
            "rejected",
            False,
            "ValueError",
        ),
        (
            "feedback_check",
            KeyboardInterrupt("injected stop"),
            "rejected",
            False,
            "OSError",
        ),
        (
            "sdk_code",
            StopRequested("injected stop"),
            "rejected",
            True,
            "sdk_error:19",
        ),
        ("freshness", SystemExit(17), "rejected", False, "collision_feedback_stale"),
        ("freshness", SystemExit(None), "rejected", False, "collision_feedback_stale"),
    ],
)
def test_batch_receipts_precede_stop_interrupt(
    monkeypatch, boundary, failure, stop_interrupt, outcome, attempted, reason
):
    ex = Experiment.load(ROOT / "configs" / "experiments" / "dual_xarm7_demo.yaml")
    episode = ex.select("equal")[0]
    frame = next(frames(ex, episode))
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    geometry_checked = False

    def clock():
        if geometry_checked and (
            failure == "first_write_clock"
            or (failure == "second_write_clock" and _writes(opened["left_arm"]))
        ):
            raise SystemExit(17)
        return now[0]

    backend, _ = _make_backend(opened, now, time_source=clock, production_geometry=True)
    observe = backend.observe

    def timed_observe():
        return {
            arm: replace(
                state,
                observed_time_ns=0,
                available_time_ns=0,
                clock_id=ex.session_clock_id,
                clock_epoch=0,
            )
            for arm, state in observe().items()
        }

    monkeypatch.setattr(backend, "observe", timed_observe)
    records = []
    batch_responses = []
    if boundary == "dora":
        session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")

        def rpc(request):
            outputs, _ = session.handle(decode_arrow_packet(arrow_packet(request)))
            output_id, payload, _ = outputs[0]
            assert output_id == "body_result"
            response = decode_arrow_packet(arrow_packet(payload))
            if request["operation"] == "send_batch":
                batch_responses.append(response)
            return response

        remote = RemoteBodyBackend(
            rpc,
            request_enricher=lambda request: {
                **request,
                "message_type": "body_request",
                "schema_version": 1,
                "producer": "controller",
                "dataflow_id": "flow",
                "episode_id": episode["id"],
                "tick": 0,
            },
        )
        remote.connect()
        remote.prepare()
        runner = WorkflowControlRunner(
            ex,
            [episode],
            remote,
            emit_manifest=lambda _: None,
            emit_record=lambda record: records.append(
                decode_arrow_packet(
                    arrow_packet({"message_type": "session_record", **record})
                )
            ),
            emit_decision=lambda *_: None,
        )
        runner.start()
        runner.handle({"type": "episode_start", "episode_id": episode["id"]})
        run_tick = runner.handle
    else:
        _running(backend)
        trial = ControlEpisode(
            ex, dict(ex.control_parameters), clock_id=ex.session_clock_id, clock_epoch=0
        )

        def run_tick(frame):
            record = trial.step(frame, backend)
            records.append(record)
            raise_if_control_fault(record)

    right = opened["right_arm"]
    if failure == "sdk_code":
        right.send_code = 19
    elif failure == "sdk_exception":

        def failed_write(*args, **kwargs):
            raise OSError("injected right write failure")

        monkeypatch.setattr(right, "set_servo_angle_j", failed_write)
    elif failure == "conversion":
        convert = xarm.xarm_joints_from_rad
        left = opened["left_arm"]

        def failed_conversion(*args, **kwargs):
            if _writes(left):
                raise ValueError("injected right conversion failure")
            return convert(*args, **kwargs)

        monkeypatch.setattr(xarm, "xarm_joints_from_rad", failed_conversion)
    elif failure == "geometry":

        def interrupted_geometry(*args):
            raise SystemExit(17)

        monkeypatch.setattr(backend, "_batch_inspector", interrupted_geometry)
    elif failure == "initial_feedback":

        def failed_initial_feedback():
            raise OSError("injected initial feedback check failure")

        monkeypatch.setattr(
            backend, "_collision_feedback_status", failed_initial_feedback
        )
    elif failure in {"first_write_clock", "second_write_clock"}:
        inspector = backend._batch_inspector

        def inspect_then_interrupt_clock(*args):
            nonlocal geometry_checked
            inspection = inspector(*args)
            geometry_checked = True
            return inspection

        monkeypatch.setattr(backend, "_batch_inspector", inspect_then_interrupt_clock)
    elif failure == "feedback_check":
        feedback_status = backend._collision_feedback_status

        def failed_feedback_check():
            if _writes(opened["left_arm"]):
                raise OSError("injected right feedback check failure")
            return feedback_status()

        monkeypatch.setattr(
            backend, "_collision_feedback_status", failed_feedback_check
        )
    else:
        write = opened["left_arm"].set_servo_angle_j

        def slow_write(*args, **kwargs):
            code = write(*args, **kwargs)
            now[0] += FEEDBACK_MAX_AGE_NS + 1
            return code

        monkeypatch.setattr(opened["left_arm"], "set_servo_angle_j", slow_write)

    # Interrupt the first arm's stop so the second arm must still be stopped.
    left = opened["left_arm"]
    set_state = left.set_state

    def interrupted_stop(state):
        code = set_state(state)
        if state == XARM_STATE_STOP:
            monkeypatch.setattr(left, "set_state", set_state)
            raise type(stop_interrupt)(*stop_interrupt.args)
        return code

    monkeypatch.setattr(left, "set_state", interrupted_stop)
    expected_type = (
        SystemExit
        if failure == "geometry" or isinstance(stop_interrupt, SystemExit)
        else KeyboardInterrupt
    )
    with pytest.raises(BaseException) as error:
        run_tick(frame)
    assert type(error.value) is expected_type

    record = records[-1]
    left_result = record["targets"]["left_arm"]["command_result"]
    if failure in {"geometry", "initial_feedback", "first_write_clock"}:
        assert (left_result["outcome"], left_result["attempted"]) == ("not_sent", False)
        assert not any(_writes(sdk) for sdk in opened.values())
        assert record["control_fault"]["target_id"] is None
        assert record["control_fault"]["exception_type"] == reason
        if boundary == "dora":
            [response] = batch_responses
            assert response["ok"]
            batch = response["batch_result"]
            assert batch["write_authorized"] is False
            assert [
                (result["outcome"], result["attempted"]) for result in batch["results"]
            ] == [("not_sent", False), ("not_sent", False)]
            assert batch["preflight_failure"]["type"] == reason
            if failure == "first_write_clock":
                assert batch["preflight_failure"]["system_exit_code"] == 17
    else:
        assert left_result["outcome"] == "accepted"
    right_result = record["targets"]["right_arm"]["command_result"]
    assert (right_result["outcome"], right_result["attempted"]) == (outcome, attempted)
    assert right_result["reason"] == reason
    if failure == "second_write_clock":
        assert left_result["attempted"]
        assert len(_writes(opened["left_arm"])) == 1 and not _writes(right)
        assert record["control_fault"]["target_id"] == "right_arm"
        if boundary == "dora":
            [response] = batch_responses
            assert response["ok"]
            batch = response["batch_result"]
            assert batch["write_authorized"] is True
            assert "preflight_failure" not in batch
    if failure in {"sdk_exception", "conversion", "feedback_check"}:
        operation = {
            "sdk_exception": "write",
            "conversion": "conversion",
            "feedback_check": "feedback check",
        }[failure]
        assert right_result["exception"] == {
            "type": reason,
            "message": f"injected right {operation} failure",
        }
    stop_failure = record["control_fault"]["stop_failure"]
    assert stop_failure["type"] == type(stop_interrupt).__name__
    assert stop_failure["interrupt_type"] == (
        "SystemExit" if isinstance(stop_interrupt, SystemExit) else "KeyboardInterrupt"
    )
    if isinstance(error.value, SystemExit):
        assert error.value.code == (
            17
            if failure in {"geometry", "first_write_clock", "second_write_clock"}
            else getattr(stop_interrupt, "code", None)
        )
        notes = "\n".join(error.value.__notes__)
        assert f"left_arm: {type(stop_interrupt).__name__}" in notes
        if failure in {"first_write_clock", "second_write_clock"}:
            assert "left_arm: SystemExit: 23" in notes
        if failure == "sdk_code":
            assert "right_arm: rejected: sdk_error:19" in notes
    else:
        assert f"left_arm: {type(stop_interrupt).__name__}" in str(error.value)
    assert all(("set_state", XARM_STATE_STOP) in sdk.calls for sdk in opened.values())
    backend.close()


def test_real_batch_zero_prefix_workspace_rejection_writes_no_arm():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    commands = list(_batch_commands(backend))
    right_current = backend.observe()["right_arm"].pose
    safety = backend._batch_safety_config
    bounds = dict(safety.tcp_bounds_m)
    right_bounds = bounds["right_arm"]
    bounds["right_arm"] = AxisAlignedBounds(
        right_bounds.minimum,
        (
            right_current.position[0],
            right_bounds.maximum[1],
            right_bounds.maximum[2],
        ),
    )
    backend._batch_safety_config = replace(safety, tcp_bounds_m=bounds)
    right = commands[1].target
    commands[1] = type(commands[1])(
        "right_arm",
        Pose((2.0, right.position[1], right.position[2]), right.quaternion_xyzw),
        commands[1].command_id,
    )

    batch = backend.send_batch(tuple(commands))

    assert not batch.write_authorized
    assert batch.reason == "tcp_outside_workspace_bounds"
    assert [result.outcome for result in batch.results] == ["rejected", "rejected"]
    assert all(result.attempted is False for result in batch.results)
    assert all(_writes(sdk) == [] for sdk in opened.values())
    backend.close()


def test_stale_feedback_from_a_held_arm_still_rejects_the_moving_arm():
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    backend.hold(("right_arm",), reason="operator")
    command = _batch_commands(backend)[0]
    now[0] += FEEDBACK_MAX_AGE_NS + 1

    batch = backend.send_batch((command,))

    assert not batch.write_authorized
    assert batch.reason == "collision_feedback_stale"
    assert batch.results[0].outcome == "rejected"
    assert batch.results[0].attempted is False
    assert all(_writes(sdk) == [] for sdk in opened.values())
    backend.close()


@pytest.mark.parametrize("stop_interrupt", [False, True])
def test_real_sdk_rejection_stops_subsequent_batch_writes_and_preserves_receipts(
    monkeypatch, stop_interrupt
):
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    opened["left_arm"].send_code = 17
    left = opened["left_arm"]
    set_state = left.set_state

    def failed_stop(state):
        code = set_state(state)
        if state == XARM_STATE_STOP:
            monkeypatch.setattr(left, "set_state", set_state)
            if stop_interrupt:
                raise KeyboardInterrupt("injected left stop interrupt")
            return 19
        return code

    monkeypatch.setattr(left, "set_state", failed_stop)

    batch = backend.send_batch(_batch_commands(backend))

    results = {result.target_id: result for result in batch.results}
    assert batch.write_authorized
    assert results["left_arm"].outcome == "rejected"
    assert results["left_arm"].reason.startswith("sdk_error:17")
    assert results["left_arm"].attempted is True
    assert results["right_arm"].outcome == "not_sent"
    assert results["right_arm"].reason == "batch_aborted_after_rejected_write"
    assert results["right_arm"].attempted is False
    assert batch.stop_failure is not None
    assert batch.stop_failure["type"] == (
        "KeyboardInterrupt" if stop_interrupt else "XArmSdkError"
    )
    assert "left_arm:" in str(batch.stop_failure["message"])
    assert len(_writes(opened["left_arm"])) == 1
    assert _writes(opened["right_arm"]) == []
    assert backend.lifecycle_state == "FAULT"
    assert all(("set_state", XARM_STATE_STOP) in sdk.calls for sdk in opened.values())
    backend.close()


@pytest.mark.parametrize(
    ("sdk_exception", "outcome", "detail"),
    [(False, "rejected", "sdk_error:19"), (True, "unknown", "OSError: write lost")],
)
def test_single_xarm_send_preserves_write_failure_when_stop_is_interrupted(
    monkeypatch, sdk_exception, outcome, detail
):
    opened: dict[str, GuardedFakeXArm] = {}
    backend = _multi_write_backend(opened, [_START_NS])
    command = _batch_commands(backend)[0]
    left, right = opened["left_arm"], opened["right_arm"]
    if sdk_exception:

        def fail_write(*args, **kwargs):
            raise OSError("write lost")

        monkeypatch.setattr(left, "set_servo_angle_j", fail_write)
    else:
        left.send_code = 19
    set_state = right.set_state

    def interrupted_stop(state):
        code = set_state(state)
        if state == XARM_STATE_STOP:
            monkeypatch.setattr(right, "set_state", set_state)
            raise SystemExit(17)
        return code

    monkeypatch.setattr(right, "set_state", interrupted_stop)
    with pytest.raises(SystemExit) as error:
        backend.send(command.target_id, command.target)
    assert error.value.code == 17
    notes = "\n".join(error.value.__notes__)
    assert "right_arm: SystemExit: 17" in notes
    assert f"left_arm: {outcome}: {detail}" in notes
    assert all(("set_state", XARM_STATE_STOP) in sdk.calls for sdk in opened.values())
    assert not _writes(right)
    backend.close()
    assert backend.lifecycle_state == "DISCONNECTED"


def test_real_sdk_exception_makes_write_unknown_and_skips_remaining_arm(monkeypatch):
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)

    def explode(angle=None, *args, **kwargs):
        raise RuntimeError("servo write exploded")

    monkeypatch.setattr(opened["left_arm"], "set_servo_angle_j", explode)

    batch = backend.send_batch(_batch_commands(backend))

    results = {result.target_id: result for result in batch.results}
    assert results["left_arm"].outcome == "unknown"
    assert results["left_arm"].exception["type"] == "RuntimeError"
    assert results["left_arm"].attempted is True
    assert results["left_arm"].send_result is not None
    assert len(results["left_arm"].send_result.sent_values) == 7
    assert results["right_arm"].outcome == "not_sent"
    assert results["right_arm"].reason == "batch_aborted_after_unknown_write"
    assert _writes(opened["right_arm"]) == []
    assert backend.lifecycle_state == "FAULT"
    backend.close()


@pytest.mark.parametrize("model", ["fixed_at_snapshot", "bounded_at_snapshot"])
def test_real_hand_snapshot_rejects_missing_hand_feedback_before_writes(model):
    opened: dict[str, GuardedFakeXArm] = {}
    now = [_START_NS]
    backend = _multi_write_backend(opened, now)
    backend._batch_safety_config = {"gripper_motion_model": model}

    batch = backend.send_batch(_batch_commands(backend))

    assert not batch.write_authorized
    assert all(
        result.reason == "batch_hand_feedback_missing" for result in batch.results
    )
    assert all(_writes(sdk) == [] for sdk in opened.values())
    backend.close()
