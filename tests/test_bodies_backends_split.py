"""The static bodies layer, runtime backends and thin backend nodes stay separated."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict, replace
from importlib.machinery import PathFinder
from math import pi, sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from body_integration_toolkit import bodies
from body_integration_toolkit.backends import (
    BACKEND_KINDS,
    HandBackend,
    MockBackend,
    MockHand,
    canonical_backend_kind,
    conforms_to_body_backend,
    open_backend,
)
from body_integration_toolkit.backends.real import xarm
from body_integration_toolkit.backends.real.xarm import (
    XArmBackendConfig,
    XArmCollisionGuardConfig,
    XArmCollisionGuardUnavailable,
    XArmConnectionRefused,
    XArmHardwareBackend,
    XArmMotionDisabled,
    XArmSdkError,
)
from body_integration_toolkit.backends.registry import (
    canonical_body,
    resolve_body_selection,
)
from body_integration_toolkit.backends.server import (
    BackendNodeSession,
    find_project_root,
    isolate_script_directory,
    run_backend_node,
    serve_backend,
)
from body_integration_toolkit.bodies.hand import HandSendResult
from body_integration_toolkit.clocks import ClockRegistry
from body_integration_toolkit.contracts import Arm, Pose
from body_integration_toolkit.runtime import backend_lifecycle
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.workflow.body_server import WorkflowBodyServer
from body_integration_toolkit.workflow.messages import WorkflowMessageError

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "body_integration_toolkit"
BODIES = PACKAGE / "bodies"
BODY_CONFIGS = sorted(
    path
    for path in (ROOT / "configs" / "bodies").glob("*.yaml")
    if path.name != "physical_configurations.yaml"
)
DUAL_BODY = ROOT / "configs" / "bodies" / "dual_xarm7.yaml"
DUAL_EXPERIMENT = ROOT / "configs" / "experiments" / "dual_xarm7_demo.yaml"
MODELS = ROOT / "models"
NODES = {
    "sim/mujoco": ROOT / "nodes" / "backends" / "sim" / "mujoco.py",
    "real/xarm": ROOT / "nodes" / "backends" / "real" / "xarm.py",
    "mock": ROOT / "nodes" / "backends" / "mock.py",
}
FORBIDDEN_FOR_BODIES = (
    "mujoco",
    "body_integration_toolkit.backends",
    "body_integration_toolkit.workflow",
    "body_integration_toolkit.backends.sim.mujoco",
)


def _forbidden(name: str) -> bool:
    return any(
        name == root or name.startswith(root + ".") for root in FORBIDDEN_FOR_BODIES
    )


def _absolute_imports(path: Path) -> set[str]:
    module = ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts)
    package = module.split(".")[:-1]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            target = ".".join([*base, *([node.module] if node.module else [])])
            names.add(target)
            names.update(f"{target}.{alias.name}" for alias in node.names)
    return names


# Static body layer


def test_bodies_sources_never_import_runtime_backends():
    files = sorted(BODIES.glob("*.py"))
    assert {path.name for path in files} >= {
        "__init__.py",
        "assets.py",
        "configuration.py",
        "frames.py",
        "hand.py",
        "head_camera.py",
    }
    offenders = {
        path.name: sorted(filter(_forbidden, _absolute_imports(path))) for path in files
    }
    assert {name: found for name, found in offenders.items() if found} == {}


def test_importing_bodies_loads_no_backend_mujoco_or_workflow_module():
    code = (
        "import json, sys\n"
        "import body_integration_toolkit.bodies as bodies\n"
        "bodies.load_body(__import__('pathlib').Path(sys.argv[1]))\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    loaded = json.loads(
        subprocess.run(
            [sys.executable, "-c", code, str(DUAL_BODY)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert [name for name in loaded if _forbidden(name)] == []


@pytest.mark.parametrize("path", BODY_CONFIGS, ids=lambda path: path.stem)
def test_load_body_uses_the_canonical_bodies_loader(path):
    body = bodies.load_body(path)
    assert type(body) is bodies.Body is bodies.BodyConfiguration
    assert bodies.load_body_config(path)["id"] == body.id
    assert body.arms and body.models
    if body.head_camera is not None:
        assert type(body.head_camera) is bodies.HeadCameraRig


def test_resolve_body_assets_is_the_canonical_closure_for_the_dual_body():
    body = bodies.load_body(DUAL_BODY)
    resolved = bodies.resolve_body_assets(
        MODELS,
        arms=body.arms,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        head_rig=body.head_camera,
    )
    configured = bodies.resolve_configured_body_assets(
        MODELS / "xarm7", body, body.head_camera
    )
    assert asdict(configured) == asdict(resolved)
    assert (
        resolved.model_files and resolved.gripper is not None and resolved.camera_mounts
    )
    assert bodies.ensure_body_assets(resolved, body, body.head_camera) is resolved


def test_head_camera_housing_falls_back_to_the_toolkit_models(tmp_path):
    rig = bodies.HeadCameraRig(baseline_m=0.063, housing="zed_mini")
    expected = MODELS / "zed_mini" / "visual.xml"
    assert rig.housing_xml(tmp_path) == expected
    assert expected.is_file()


def test_frames_resolve_static_transforms_in_the_canonical_store():
    config = {
        "static": [
            {
                "parent_frame": "avatar/torso",
                "child_frame": "tracker",
                "pose": {"position": [0.1, 0.2, 0.3], "quaternion_xyzw": [0, 0, 1, 1]},
                "authority": "calibration",
                "revision": "r1",
            }
        ]
    }
    registry = ClockRegistry("session")
    store = bodies.store_from_config(config, registry)
    pose, uses = bodies.transform_between(store, "tracker", "avatar/torso", 0, 0)
    assert pose.position == pytest.approx((0.1, 0.2, 0.3))
    assert uses and len(store.describe()["transforms"]) == 1


def test_hand_contracts_live_in_bodies_and_the_mock_hand_in_backends():
    assert not hasattr(bodies.hand, "MockHand")
    hand = MockHand(())
    assert hand.send(bodies.trigger_input(0.25)).values == (0.25,)
    assert bodies.xarm_ctrl_for_opening(1.0) == 0.0


# Backend contract


def _drive_lifecycle(backend, target_id: str, target: Pose) -> None:
    assert backend.lifecycle_state == "DISCONNECTED"
    assert backend.send(target_id, target).reason == "backend_not_running"
    backend.connect()
    assert backend.lifecycle_state == "READY"
    backend.prepare()
    assert backend.lifecycle_state == "ARMED"
    backend.enable()
    assert backend.lifecycle_state == "RUNNING"
    assert backend.send("missing_arm", target).reason == "unknown_target"
    backend.hold([target_id], reason="operator")
    assert backend.send(target_id, target).reason == "target_held:operator"
    backend.enable([target_id])
    assert backend.send(target_id, target).accepted_target == target
    backend.advance(4_000_000)
    assert set(backend.observe()) == {"left_arm", "right_arm"}
    backend.stop()
    assert backend.lifecycle_state == "STOPPED"
    backend.close()
    assert backend.lifecycle_state == "DISCONNECTED"
    with pytest.raises(RuntimeError, match="cannot be reopened"):
        backend.connect()


def test_mock_backend_conforms_and_runs_the_lifecycle():
    body = bodies.load_body(DUAL_BODY)
    backend = open_backend(body, "mock", MODELS)
    assert isinstance(backend, MockBackend)
    assert conforms_to_body_backend(backend) and isinstance(backend, HandBackend)
    assert backend.capabilities().command_spaces == ("tcp_pose_xyzw",)
    target = backend.observe()["left_arm"].pose
    _drive_lifecycle(backend, "left_arm", target)


def test_mujoco_backend_resolves_through_the_registry_and_runs_the_lifecycle():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend

    experiment = Experiment.load(DUAL_EXPERIMENT)
    backend = open_backend(experiment, "sim/mujoco", MODELS)
    alias = open_backend(experiment, "mujoco", MODELS)
    try:
        assert type(backend) is MujocoBackend
        assert type(alias) is MujocoBackend
        assert conforms_to_body_backend(backend) and isinstance(backend, HandBackend)
        assert "opening_fraction" in backend.capabilities().command_spaces
        assert backend.observe() == alias.observe()
        mujoco_alias = cast(MujocoBackend, alias)
        assert backend.body_assets.model_files == mujoco_alias.body_assets.model_files
        assert backend.head_camera_calibration() == (
            mujoco_alias.head_camera_calibration()
        )
        target = backend.observe()["left_arm"].pose
    finally:
        alias.close()
    _drive_lifecycle(backend, "left_arm", target)


def test_registry_kinds_and_option_rules():
    assert BACKEND_KINDS == ("sim/mujoco", "real/xarm", "mock")
    assert canonical_backend_kind("mujoco") == "sim/mujoco"
    assert canonical_backend_kind("real/xarm") == "real/xarm"
    with pytest.raises(ValueError, match="Unknown backend kind"):
        canonical_backend_kind("sim/unity")
    with pytest.raises(ValueError, match="accepts no options"):
        open_backend(DUAL_BODY, "mock", MODELS, options={"arms": {}})
    with pytest.raises(TypeError):
        open_backend(object(), "mock", MODELS)  # ty: ignore[invalid-argument-type]


def test_registry_canonicalizes_experiment_bodies():
    experiment = Experiment.load(DUAL_EXPERIMENT)
    expected_rig = experiment.head_camera
    assert expected_rig is not None
    body, rig = resolve_body_selection(experiment)
    assert type(body) is bodies.Body
    assert asdict(body) == asdict(experiment.body)
    assert type(rig) is bodies.HeadCameraRig
    assert asdict(rig) == asdict(expected_rig)


def test_registry_preserves_body_safety_for_transitional_body_objects():
    body = bodies.load_body(DUAL_BODY)
    transitional = SimpleNamespace(
        id=body.id,
        root_frame=body.root_frame,
        arms=body.arms,
        model_ids=body.model_ids,
        models=body.models,
        head_camera=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        safety=body.safety,
    )

    canonical = canonical_body(transitional)

    assert canonical.safety is body.safety


def test_factory_backends_cannot_enable_xarm_without_body_safety():
    body = replace(bodies.load_body(DUAL_BODY), safety=None)

    sim = open_backend(body, "sim/mujoco", MODELS)
    sim.connect()
    sim.prepare()
    with pytest.raises(ValueError, match="body\\.safety"):
        sim.enable()
    assert sim.lifecycle_state == "ARMED"
    sim.close()

    opened: dict[str, FakeXArm] = {}
    real = open_backend(
        body,
        "real/xarm",
        MODELS,
        options={
            "arms": {
                "left_arm": {"ip": "192.0.2.10", "enable_motion": True},
                "right_arm": {"ip": "192.0.2.11", "enable_motion": True},
            }
        },
        sdk_factory=_fake_factory(opened),
    )
    real.connect()
    with pytest.raises(XArmCollisionGuardUnavailable, match="body\\.safety"):
        real.prepare()
    assert real.lifecycle_state == "READY"
    assert all(
        call[0] != "motion_enable" for sdk in opened.values() for call in sdk.calls
    )
    real.close()


# Real xArm adapter


ARMS = (
    Arm("left_arm", Pose((0, 0.148, 1.243), (-1 / sqrt(2), 0, 0, 1 / sqrt(2))), ()),
    Arm("right_arm", Pose((0, -0.148, 1.243), (1 / sqrt(2), 0, 0, 1 / sqrt(2))), ()),
)


class FakeXArm:
    """Records SDK calls; returns base-frame poses in the configured units."""

    def __init__(self, config: XArmBackendConfig, *, send_code: int = 0):
        self.config = config
        self.calls: list[tuple] = []
        self.send_code = send_code
        unit = config.angle_unit
        self.position = list(
            xarm.pose_to_xarm_pose(Pose((0.3, 0.0, 0.2)), angle_unit=unit)
        )
        self.angles = [10.0 * i for i in range(7)]
        if unit == "rad":
            self.angles = [xarm.deg_to_rad(a) for a in self.angles]

    def get_position(self, is_radian=None):
        self.calls.append(("get_position", is_radian))
        return 0, self.position

    def get_servo_angle(self, servo_id=None, is_radian=None):
        self.calls.append(("get_servo_angle", is_radian))
        return 0, self.angles

    def motion_enable(self, enable=True):
        self.calls.append(("motion_enable", enable))
        return 0

    def set_mode(self, mode=0):
        self.calls.append(("set_mode", mode))
        return 0

    def set_state(self, state=0):
        self.calls.append(("set_state", state))
        return 0

    def set_servo_angle_j(self, angles: list[float], *, is_radian: bool) -> int:
        self.calls.append(("set_servo_angle_j", tuple(angles), is_radian))
        return self.send_code

    def set_servo_cartesian(self, mvpose, *args, **kwargs):
        self.calls.append(("set_servo_cartesian", tuple(mvpose), kwargs))
        return self.send_code

    def set_position(self, *args, **kwargs):
        self.calls.append(("set_position", args, kwargs))
        return self.send_code

    def disconnect(self):
        self.calls.append(("disconnect",))


def _fake_factory(opened: dict, **kwargs):
    def factory(config):
        opened[config.arm_id] = FakeXArm(config, **kwargs)
        return opened[config.arm_id]

    return factory


def _configs(**settings):
    return {
        arm.id: XArmBackendConfig(arm.id, f"192.168.1.{index}", **settings)
        for index, arm in enumerate(ARMS, start=10)
    }


def test_unit_helpers_convert_lengths_and_angles():
    assert xarm.mm_to_m(1500) == 1.5
    assert xarm.m_to_mm(0.25) == 250.0
    assert xarm.deg_to_rad(180) == pytest.approx(pi)
    assert xarm.rad_to_deg(pi / 2) == pytest.approx(90)
    assert xarm.xarm_joints_to_rad([90, -45]) == pytest.approx((pi / 2, -pi / 4))
    assert xarm.xarm_joints_to_rad([1.0], angle_unit="rad") == (1.0,)


def test_xarm_pose_conversion_uses_millimetres_and_sdk_rpy():
    pose = xarm.xarm_pose_to_pose([100, -200, 300, 0, 0, 90])
    assert pose.position == pytest.approx((0.1, -0.2, 0.3))
    np.testing.assert_allclose(pose.quaternion_xyzw, (0, 0, sqrt(0.5), sqrt(0.5)))
    rolled = xarm.xarm_pose_to_pose([0, 0, 0, pi, 0, 0], angle_unit="rad")
    assert abs(rolled.quaternion_xyzw[0]) == pytest.approx(1)
    composite = xarm.xarm_pose_to_pose([0, 0, 0, 30, 20, 10])
    from scipy.spatial.transform import Rotation

    expected_matrix = (
        Rotation.from_euler("z", 10, degrees=True).as_matrix()
        @ Rotation.from_euler("y", 20, degrees=True).as_matrix()
        @ Rotation.from_euler("x", 30, degrees=True).as_matrix()
    )
    actual_matrix = Rotation.from_quat(composite.quaternion_xyzw).as_matrix()
    np.testing.assert_allclose(actual_matrix, expected_matrix, atol=1e-12)
    for unit in ("deg", "rad"):
        original = Pose((0.4, -0.1, 0.25), (0.1, -0.3, 0.2, 0.9))
        values = xarm.pose_to_xarm_pose(original, angle_unit=unit)
        assert values[:3] == pytest.approx((400, -100, 250))
        back = xarm.xarm_pose_to_pose(values, angle_unit=unit)
        assert back.position == pytest.approx(original.position)
        assert abs(np.dot(back.quaternion_xyzw, original.quaternion_xyzw)) == (
            pytest.approx(1)
        )
    with pytest.raises(ValueError, match="x, y, z, roll, pitch and yaw"):
        xarm.xarm_pose_to_pose([1, 2, 3])
    with pytest.raises(ValueError, match="angle unit"):
        xarm.pose_to_xarm_pose(Pose(), angle_unit="grad")


def test_mount_frame_helpers_are_inverse():
    mount = ARMS[0].mount
    base_pose = Pose((0.3, 0.05, 0.2), (0, 0.2, 0, 1))
    body_pose = xarm.base_pose_to_body(mount, base_pose)
    back = xarm.body_pose_to_base(mount, body_pose)
    assert back.position == pytest.approx(base_pose.position)
    assert abs(np.dot(back.quaternion_xyzw, base_pose.quaternion_xyzw)) == (
        pytest.approx(1)
    )


def test_xarm_config_validation_and_options():
    with pytest.raises(ValueError, match="ip"):
        XArmBackendConfig("left_arm", "")
    with pytest.raises(ValueError, match="control mode"):
        XArmBackendConfig("left_arm", "10.0.0.1", control_mode="joint_velocity")
    with pytest.raises(ValueError, match="angle unit"):
        XArmBackendConfig("left_arm", "10.0.0.1", angle_unit="grad")
    parsed = xarm.xarm_configs_from_options(
        {"arms": {"left_arm": {"ip": "10.0.0.1", "angle_unit": "rad"}}}
    )
    assert parsed == {
        "left_arm": XArmBackendConfig("left_arm", "10.0.0.1", angle_unit="rad")
    }
    assert xarm.xarm_configs_from_options(None) == {}
    guard = xarm.xarm_collision_guard_from_options(
        {"collision_guard": {"enabled": False, "feedback_max_age_ns": 123}}
    )
    assert guard == XArmCollisionGuardConfig(enabled=False, feedback_max_age_ns=123)
    assert xarm.xarm_collision_guard_from_options(None) == XArmCollisionGuardConfig()
    with pytest.raises(ValueError, match="Unknown xArm backend options"):
        xarm.xarm_configs_from_options({"ip": "10.0.0.1"})
    with pytest.raises(ValueError, match="Unknown xArm collision guard options"):
        xarm.xarm_collision_guard_from_options({"collision_guard": {"margin_m": 0.1}})
    with pytest.raises(ValueError, match="positive"):
        XArmCollisionGuardConfig(feedback_max_age_ns=0)
    with pytest.raises(ValueError, match="unknown arm"):
        XArmHardwareBackend(ARMS, [XArmBackendConfig("neck", "10.0.0.1")])


def test_xarm_config_keys_and_streamed_duplicates_are_checked_before_connect():
    left = _configs()["left_arm"]
    with pytest.raises(ValueError, match="config key"):
        XArmHardwareBackend(ARMS, {"right_arm": left})
    with pytest.raises(ValueError, match="Duplicate xArm config"):
        XArmHardwareBackend(ARMS, iter([left, left]))


def test_xarm_collision_guard_requires_assets_unless_explicitly_disabled():
    def forbidden_factory(config: XArmBackendConfig) -> xarm.XArmSdk:
        raise AssertionError("the SDK factory must not be called")

    with pytest.raises(XArmCollisionGuardUnavailable, match="MJCF body assets"):
        XArmHardwareBackend(ARMS, _configs(), sdk_factory=forbidden_factory)
    backend = XArmHardwareBackend(
        ARMS,
        _configs(),
        sdk_factory=forbidden_factory,
        collision_guard={"enabled": False},
    )
    assert not backend.collision_guard_active
    assert backend.collision_guard == XArmCollisionGuardConfig(enabled=False)


def test_xarm_backend_refuses_hardware_without_explicit_settings():
    calls: list[XArmBackendConfig] = []

    def forbidden_factory(config: XArmBackendConfig) -> xarm.XArmSdk:
        calls.append(config)
        raise AssertionError("the SDK factory must not be called")

    backend = XArmHardwareBackend(
        ARMS, sdk_factory=forbidden_factory, collision_guard={"enabled": False}
    )
    assert conforms_to_body_backend(backend)
    assert backend.lifecycle_state == "DISCONNECTED"
    with pytest.raises(XArmConnectionRefused, match="explicit connection settings"):
        backend.connect()
    partial = XArmHardwareBackend(
        ARMS,
        [XArmBackendConfig("left_arm", "10.0.0.1")],
        sdk_factory=forbidden_factory,
        collision_guard={"enabled": False},
    )
    with pytest.raises(XArmConnectionRefused, match="right_arm"):
        partial.connect()
    assert calls == [] and backend.lifecycle_state == "DISCONNECTED"
    with pytest.raises(RuntimeError, match="disconnected"):
        backend.observe()


def test_xarm_backend_refuses_when_the_sdk_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "xarm", None)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", None)
    backend = XArmHardwareBackend(
        ARMS,
        _configs(),
        asset_dir=MODELS,
        batch_safety_config=bodies.load_body(DUAL_BODY).safety,
    )
    with pytest.raises(XArmConnectionRefused, match="not installed"):
        backend.connect()
    assert backend.lifecycle_state == "DISCONNECTED"


def test_xarm_backend_never_enables_motion_unless_configured():
    opened: dict[str, FakeXArm] = {}
    backend = XArmHardwareBackend(
        ARMS,
        _configs(),
        sdk_factory=_fake_factory(opened),
        collision_guard={"enabled": False},
    )
    backend.connect()
    assert backend.lifecycle_state == "READY"
    assert set(backend.observe()) == {"left_arm", "right_arm"}
    with pytest.raises(XArmMotionDisabled, match="enable_motion"):
        backend.prepare()
    assert backend.lifecycle_state == "READY"
    assert all(
        call[0] in {"get_position", "get_servo_angle"}
        for sdk in opened.values()
        for call in sdk.calls
    )
    backend.close()
    assert all(sdk.calls[-1] == ("disconnect",) for sdk in opened.values())


def test_xarm_prepare_failure_stops_every_connected_arm():
    class ModeFailingXArm(FakeXArm):
        def set_mode(self, mode=0):
            self.calls.append(("set_mode", mode))
            return 9 if self.config.arm_id == "right_arm" else 0

    opened: dict[str, ModeFailingXArm] = {}

    def factory(config: XArmBackendConfig) -> ModeFailingXArm:
        opened[config.arm_id] = ModeFailingXArm(config)
        return opened[config.arm_id]

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=factory,
        collision_guard={"enabled": False},
    )
    backend.connect()
    with pytest.raises(XArmSdkError, match="set_mode"):
        backend.prepare()
    assert backend.lifecycle_state == "READY"
    assert all(
        ("set_state", xarm.XARM_STATE_STOP) in sdk.calls for sdk in opened.values()
    )
    backend.close()


@pytest.mark.parametrize("connect_failure", [False, True])
def test_xarm_disconnect_releases_remaining_handles_after_an_exception(connect_failure):
    class DisconnectFailingXArm(FakeXArm):
        def get_position(self, is_radian=None):
            if connect_failure and self.config.arm_id == "right_arm":
                return 17, []
            return super().get_position(is_radian)

        def disconnect(self):
            super().disconnect()
            if self.config.arm_id == "left_arm":
                raise RuntimeError("disconnect failed")

    opened = {}

    def factory(config):
        opened[config.arm_id] = DisconnectFailingXArm(config)
        return opened[config.arm_id]

    backend = XArmHardwareBackend(
        ARMS, _configs(), sdk_factory=factory, collision_guard={"enabled": False}
    )
    if connect_failure:
        with pytest.raises(XArmSdkError, match="get_position") as error:
            backend.connect()
    else:
        backend.connect()
        with pytest.raises(RuntimeError, match="disconnect failed") as error:
            backend.disconnect()
    assert any("left_arm" in note for note in error.value.__notes__)
    assert all(sdk.calls[-1] == ("disconnect",) for sdk in opened.values())
    assert backend.lifecycle_state == "DISCONNECTED"


@pytest.mark.parametrize("angle_unit", ["deg", "rad"])
def test_xarm_backend_capabilities_and_lifecycle_with_a_fake_sdk(angle_unit):
    opened: dict[str, FakeXArm] = {}
    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True, angle_unit=angle_unit),
        sdk_factory=_fake_factory(opened),
        collision_guard={"enabled": False},
    )
    capabilities = backend.capabilities()
    assert capabilities.command_spaces == (f"xarm_base_pose_mm_rpy_{angle_unit}",)
    assert capabilities.state_timing == "asynchronous_untimed"
    assert capabilities.per_target_hold
    assert opened == {}

    backend.connect()
    state = backend.observe()["left_arm"]
    expected = xarm.base_pose_to_body(ARMS[0].mount, Pose((0.3, 0.0, 0.2)))
    assert state.pose.position == pytest.approx(expected.position)
    assert state.joint_positions == pytest.approx(
        tuple(xarm.deg_to_rad(10.0 * i) for i in range(7))
    )
    assert state.observed_time_ns is None and state.origin == "measured"

    backend.close()

    lifecycle_opened: dict[str, FakeXArm] = {}
    created: list[str] = []
    fake_factory = _fake_factory(lifecycle_opened)

    def factory(config: XArmBackendConfig) -> FakeXArm:
        created.append(config.arm_id)
        return fake_factory(config)

    lifecycle_backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True, angle_unit=angle_unit),
        sdk_factory=factory,
        collision_guard={"enabled": False},
    )
    target = xarm.base_pose_to_body(ARMS[0].mount, Pose((0.35, 0.02, 0.18)))
    _drive_lifecycle(lifecycle_backend, "left_arm", target)
    assert created == ["left_arm", "right_arm"]
    left = lifecycle_opened["left_arm"]
    assert [
        call for call in left.calls if call[0] in {"motion_enable", "set_mode"}
    ] == [
        ("motion_enable", True),
        ("set_mode", 1),
    ]
    (_, sent, kwargs) = next(c for c in left.calls if c[0] == "set_servo_cartesian")
    assert sent[:3] == pytest.approx((350, 20, 180))
    assert kwargs == {"is_radian": angle_unit == "rad"}
    assert ("set_state", xarm.XARM_STATE_STOP) in left.calls
    assert left.calls[-1] == ("disconnect",)
    assert not any(
        c[0] == "set_servo_cartesian" for c in lifecycle_opened["right_arm"].calls
    )


def test_xarm_send_error_faults_and_stops_every_arm():
    opened: dict[str, FakeXArm] = {}
    backend = open_backend(
        DUAL_BODY,
        "real/xarm",
        MODELS,
        options={
            "arms": {
                "left_arm": {"ip": "10.0.0.1", "enable_motion": True},
                "right_arm": {"ip": "10.0.0.2", "enable_motion": True},
            },
            "collision_guard": {"enabled": False},
        },
        sdk_factory=_fake_factory(opened, send_code=9),
    )
    assert isinstance(backend, XArmHardwareBackend)
    backend.connect()
    backend.prepare()
    backend.enable()
    result = backend.send("left_arm", backend.observe()["left_arm"].pose)
    assert result.accepted_target is None and result.reason == "sdk_error:9"
    assert backend.lifecycle_state == "FAULT"
    assert all(("set_state", 4) in sdk.calls for sdk in opened.values())
    backend.close()


# Backend node runner


def _request(request_id: int, operation: str, producer: str = "controller", **extra):
    return {
        "message_type": "body_request",
        "schema_version": 1,
        "dataflow_id": "flow",
        "producer": producer,
        "request_id": request_id,
        "operation": operation,
        **extra,
    }


def test_backend_node_session_emits_results_and_state():
    backend = MockBackend(bodies.load_body(DUAL_BODY).arms)
    session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")
    outputs, finished = session.handle(_request(1, "connect"))
    assert not finished
    [(output_id, payload, binary_key)] = outputs
    assert (output_id, binary_key) == ("body_result", None)
    assert payload["producer"] == "backend" and payload["ok"]
    outputs, _ = session.handle(
        _request(2, "observe", episode_id="e", tick=0, control_sequence=3)
    )
    assert [output[0] for output in outputs] == ["body_result", "body_state"]
    state = outputs[1][1]
    assert set(state["states"]) == {"left_arm", "right_arm"}
    assert (state["episode_id"], state["tick"], state["control_sequence"]) == (
        "e",
        0,
        3,
    )
    with pytest.raises(ValueError, match="producer mismatch"):
        session.handle(_request(3, "observe", producer="fusion"))
    outputs, finished = session.handle(_request(3, "disconnect"))
    assert finished and outputs[0][1]["ok"]


@pytest.mark.parametrize("operation", ["prepare", "advance", "send", "send_batch"])
@pytest.mark.parametrize("request_id", [None, False, 0, -1, "1", 1.0])
def test_backend_node_rejects_uncorrelatable_request_before_server(
    operation, request_id
):
    class UnreachableServer(WorkflowBodyServer):
        def handle(self, request, **kwargs):
            pytest.fail("invalid request_id reached the server")

    session = BackendNodeSession(
        UnreachableServer(MockBackend(ARMS)), dataflow_id="flow"
    )
    request = _request(1, operation)
    if request_id is None:
        del request["request_id"]
    else:
        request["request_id"] = request_id
    with pytest.raises(WorkflowMessageError, match="positive integer"):
        session.handle(request)


_POSE_FIELDS = asdict(Pose())
_LEFT_COMMAND = {"target_id": "left_arm", "command_id": 1, "target": _POSE_FIELDS}
_TICK_OPERATIONS = (
    ("send", _LEFT_COMMAND),
    ("send_batch", {"commands": [_LEFT_COMMAND]}),
    (
        "send_hand",
        {
            "target_id": "left_arm",
            "command": {
                "space": "opening_fraction",
                "joint_names": [],
                "values": [0.5],
            },
        },
    ),
    ("advance", {"dt_ns": 1}),
    ("capture", {"time_ns": 0, "decision_ns": 0, "clock_id": "test"}),
)


@pytest.mark.parametrize("prior_stop", [None, "success", "left_failure"])
def test_xarm_disconnect_rpc_stops_arms_before_releasing_sdks(prior_stop):
    events = []

    class ShutdownXArm(FakeXArm):
        def set_state(self, state=0):
            super().set_state(state)
            if state == xarm.XARM_STATE_STOP:
                events.append((self.config.arm_id, "stop"))
                if prior_stop == "left_failure" and self.config.arm_id == "left_arm":
                    return 9
            return 0

        def disconnect(self):
            super().disconnect()
            events.append((self.config.arm_id, "disconnect"))

    server = WorkflowBodyServer(
        XArmHardwareBackend(
            ARMS,
            _configs(enable_motion=True),
            sdk_factory=ShutdownXArm,
            collision_guard={"enabled": False},
        )
    )
    session = BackendNodeSession(server, dataflow_id="flow")
    operations = ["connect", "prepare", "enable"]
    if prior_stop is not None:
        operations.append("stop")
    operations.append("disconnect")
    for request_id, operation in enumerate(operations, start=1):
        outputs, finished = session.handle(_request(request_id, operation))
        response = outputs[0][1]
        if prior_stop == "left_failure" and operation in {"stop", "disconnect"}:
            assert not response["ok"]
            assert "left_arm" in response["error"]["message"]
            assert response["lifecycle_state"] == (
                "FAULT" if operation == "stop" else "DISCONNECTED"
            )
            assert not finished
        else:
            assert response["ok"]
    server.close()

    expected_stops = [("left_arm", "stop"), ("right_arm", "stop")]
    if prior_stop == "left_failure":
        expected_stops.append(("left_arm", "stop"))
    assert events == [
        *expected_stops,
        ("left_arm", "disconnect"),
        ("right_arm", "disconnect"),
    ]


@pytest.mark.parametrize("interrupt_on_release", [False, True])
def test_xarm_disconnect_rpc_preserves_shutdown_failures(interrupt_on_release):
    events = []
    interrupt = KeyboardInterrupt("injected right release interrupt")

    class ShutdownXArm(FakeXArm):
        def set_state(self, state=0):
            arm = self.config.arm_id
            if state == xarm.XARM_STATE_STOP:
                events.append((arm, "stop"))
                if arm == "left_arm" and not interrupt_on_release:
                    return 19
            return 0

        def disconnect(self):
            arm = self.config.arm_id
            events.append((arm, "disconnect"))
            if arm == "left_arm":
                raise OSError("injected left release failure")
            if interrupt_on_release:
                raise interrupt

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=ShutdownXArm,
        collision_guard={"enabled": False},
    )
    server = WorkflowBodyServer(backend)
    session = BackendNodeSession(server, dataflow_id="flow")
    for request_id, operation in enumerate(("connect", "prepare", "enable"), start=1):
        assert session.handle(_request(request_id, operation))[0][0][1]["ok"]

    request = _request(4, "disconnect")
    if interrupt_on_release:
        with pytest.raises(KeyboardInterrupt) as error:
            session.handle(request)
        assert error.value is interrupt
        message = "\n".join(error.value.__notes__)
        assert "right_arm disconnect failed" in message
    else:
        outputs, finished = session.handle(request)
        response = outputs[0][1]
        assert not finished and not response["ok"]
        assert response["error"]["type"] == "XArmSdkError"
        message = response["error"]["message"]
        assert "left_arm" in message and "returned code 19" in message
    assert (
        "left_arm disconnect failed: OSError: injected left release failure" in message
    )
    assert backend.lifecycle_state == "DISCONNECTED"
    server.close()
    assert events == [
        ("left_arm", "stop"),
        ("right_arm", "stop"),
        ("left_arm", "disconnect"),
        ("right_arm", "disconnect"),
    ]


def test_xarm_close_finishes_shutdown_before_propagating_stop_interrupt():
    events = []
    interrupt = KeyboardInterrupt("injected stop interrupt")

    class InterruptedXArm(FakeXArm):
        def set_state(self, state=0):
            if state == xarm.XARM_STATE_STOP:
                events.append((self.config.arm_id, "stop"))
                if self.config.arm_id == "left_arm":
                    raise interrupt
            return 0

        def disconnect(self):
            events.append((self.config.arm_id, "disconnect"))
            if self.config.arm_id == "left_arm":
                raise RuntimeError("injected disconnect failure")

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=InterruptedXArm,
        collision_guard={"enabled": False},
    )
    backend.connect()
    backend.prepare()
    backend.enable()
    with pytest.raises(KeyboardInterrupt) as error:
        backend.close()

    assert error.value is interrupt
    assert any("injected disconnect failure" in note for note in interrupt.__notes__)
    assert events == [
        ("left_arm", "stop"),
        ("right_arm", "stop"),
        ("left_arm", "disconnect"),
        ("right_arm", "disconnect"),
    ]
    assert backend.lifecycle_state == "DISCONNECTED"


@pytest.mark.parametrize(
    "interrupt",
    [KeyboardInterrupt("release"), SystemExit(17), GeneratorExit("release")],
)
def test_direct_lifecycle_preserves_stop_and_release_failures(interrupt):
    events = []

    class ShutdownXArm(FakeXArm):
        def set_state(self, state=0):
            if state == xarm.XARM_STATE_STOP:
                events.append((self.config.arm_id, "stop"))
                if self.config.arm_id == "left_arm":
                    return 19
            return 0

        def disconnect(self):
            events.append((self.config.arm_id, "disconnect"))
            if self.config.arm_id == "left_arm":
                raise OSError("injected left release failure")
            raise interrupt

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=ShutdownXArm,
        collision_guard={"enabled": False},
    )
    with pytest.raises(type(interrupt)) as error, backend_lifecycle(backend):
        backend.enable()

    assert error.value is interrupt
    assert backend.lifecycle_state == "DISCONNECTED"
    assert events == [
        ("left_arm", "stop"),
        ("right_arm", "stop"),
        ("left_arm", "stop"),
        ("left_arm", "disconnect"),
        ("right_arm", "disconnect"),
    ]
    notes = "\n".join(error.value.__notes__)
    assert "left_arm: XArmSdkError: xArm set_state returned code 19" in notes
    assert "left_arm disconnect failed: OSError: injected left release failure" in notes


def test_direct_lifecycle_propagates_fault_marking_interrupt_after_release():
    events = []
    interrupt = KeyboardInterrupt("injected left stop interrupt")

    class ShutdownXArm(FakeXArm):
        def set_state(self, state=0):
            arm = self.config.arm_id
            if state == xarm.XARM_STATE_STOP:
                if arm == "left_arm" and (arm, "stop") not in events:
                    events.append((arm, "stop"))
                    raise interrupt
                events.append((arm, "stop"))
            return 0

        def disconnect(self):
            events.append((self.config.arm_id, "disconnect"))

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=ShutdownXArm,
        collision_guard={"enabled": False},
    )
    with pytest.raises(KeyboardInterrupt) as error, backend_lifecycle(backend):
        backend.enable()
        raise OSError("injected operation failure")

    assert error.value is interrupt
    assert "injected operation failure" in "\n".join(error.value.__notes__)
    assert backend.lifecycle_state == "DISCONNECTED"
    assert events == [
        ("left_arm", "stop"),
        ("right_arm", "stop"),
        ("left_arm", "stop"),
        ("left_arm", "disconnect"),
        ("right_arm", "disconnect"),
    ]


@pytest.mark.parametrize(
    "operation, target",
    [
        ("send", {}),
        ("send", {"position": [0, 0, 0]}),
        ("send", {"quaternion_xyzw": [0, 0, 0, 1]}),
        ("send", {**_POSE_FIELDS, "position": [0, 0]}),
        ("send", {**_POSE_FIELDS, "quaternion_xyzw": [0, 0, 1]}),
        ("send", {**_POSE_FIELDS, "position": [False, 0, 0]}),
        ("send", {**_POSE_FIELDS, "position": [float("nan"), 0, 0]}),
        ("send", {**_POSE_FIELDS, "quaternion_xyzw": [0, "0", 0, 1]}),
        ("send_batch", {"position": [0, 0, 0]}),
    ],
)
def test_backend_node_rejects_invalid_pose_before_any_arm_write(operation, target):
    opened = {}
    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=_fake_factory(opened),
        collision_guard={"enabled": False},
    )
    session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")
    for i, setup in enumerate(("connect", "prepare", "enable"), start=1):
        assert session.handle(_request(i, setup))[0][0][1]["ok"]
    fields = {**_LEFT_COMMAND, "target": target}
    if operation == "send_batch":
        fields = {"commands": [_LEFT_COMMAND, {**fields, "target_id": "right_arm"}]}
    request = {**_request(4, operation, episode_id="e", tick=99), **fields}

    response = session.handle(request)[0][0][1]
    assert not response["ok"]
    assert all(
        call[0] not in {"set_servo_cartesian", "set_servo_angle_j", "set_position"}
        for sdk in opened.values()
        for call in sdk.calls
    )
    assert session.handle(request)[0][0][1] == response
    valid = {**_request(5, "send", episode_id="e", tick=1), **_LEFT_COMMAND}
    assert session.handle(valid)[0][0][1]["ok"]
    backend.close()


@pytest.mark.parametrize(
    "operation, missing, attribute",
    [
        ("advance", "dt_ns", "advance"),
        ("capture", "time_ns", "capture_head_rgb"),
        ("capture", "decision_ns", "capture_head_rgb"),
        ("capture", "clock_id", "capture_head_rgb"),
        ("send_hand", "command", "send_hand"),
    ],
)
def test_backend_node_validates_arguments_before_reserving_progress(
    monkeypatch, operation, missing, attribute
):
    backend = MockBackend(ARMS)
    backend.connect()
    backend.prepare()
    backend.enable()
    original = getattr(backend, attribute, None)
    calls = []

    def observe_call(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs) if original is not None else {}

    monkeypatch.setattr(backend, attribute, observe_call, raising=False)
    session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")
    valid = dict(_TICK_OPERATIONS)[operation]
    invalid = {key: value for key, value in valid.items() if key != missing}
    request = {**_request(1, operation, episode_id="e", tick=99), **invalid}

    response = session.handle(request)[0][0][1]
    assert not response["ok"]
    assert missing in response["error"]["message"]
    assert session.handle(request)[0][0][1] == response
    assert calls == []
    request = {**_request(2, operation, episode_id="e", tick=1), **valid}
    response = session.handle(request)[0][0][1]
    assert response["ok"]
    assert session.handle(request)[0][0][1] == response
    assert len(calls) == 1


@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"values": [True]},
        {"values": ["0.5"]},
        {"values": [float("inf")]},
        {"values": [float("nan")]},
        {"values": []},
        {"joint_names": ""},
        {"space": ["opening_fraction"]},
        {
            "space": "joint_position_rad",
            "joint_names": ["", "driver"],
            "values": [0, 1],
        },
        {
            "space": "joint_position_rad",
            "joint_names": ["driver", "driver"],
            "values": [0, 1],
        },
    ],
)
def test_send_hand_rpc_rejects_invalid_command_before_reserving_tick(
    monkeypatch, invalid_fields
):
    backend = MockBackend(ARMS)
    calls = []

    def send_hand(arm, command):
        calls.append((arm, command))
        return HandSendResult(
            command, command.space, command.values, "test", command.values
        )

    monkeypatch.setattr(backend, "send_hand", send_hand)
    session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")
    valid = {"space": "opening_fraction", "joint_names": [], "values": [0.5]}
    high_tick = _request(1, "send_hand", episode_id="e", tick=99)
    low_tick = _request(2, "send_hand", episode_id="e", tick=1)

    invalid = {**valid, **invalid_fields}
    response = session.handle(
        {**high_tick, "target_id": "left_arm", "command": invalid}
    )[0][0][1]
    assert not response["ok"]
    assert calls == []

    response = session.handle({**low_tick, "target_id": "left_arm", "command": valid})[
        0
    ][0][1]
    assert response["ok"]
    assert response["hand_result"]["accepted_command"]["values"] == (0.5,)
    assert len(calls) == 1


def test_backend_node_retains_progress_when_backend_call_fails(monkeypatch):
    backend = MockBackend(ARMS)
    calls = []

    def failing_advance(dt_ns):
        calls.append(dt_ns)
        raise RuntimeError("advance outcome unknown")

    monkeypatch.setattr(backend, "advance", failing_advance)
    session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")
    request = _request(1, "advance", episode_id="e", tick=1, dt_ns=1)
    response = session.handle(request)[0][0][1]
    assert response["error"]["message"] == "advance outcome unknown"
    assert session.handle(request)[0][0][1] == response
    retry = session.handle({**request, "request_id": 2})[0][0][1]
    assert "duplicate logical" in retry["error"]["message"]
    assert calls == [1]


@pytest.mark.parametrize("operation,fields", _TICK_OPERATIONS)
@pytest.mark.parametrize("missing", ["episode_id", "tick"])
def test_backend_node_requires_tick_correlation_before_execution(
    monkeypatch, operation, fields, missing
):
    backend = MockBackend(ARMS)

    def unexpected(*args, **kwargs):
        pytest.fail("uncorrelated operation reached the backend")

    attribute = "capture_head_rgb" if operation == "capture" else operation
    monkeypatch.setattr(backend, attribute, unexpected, raising=False)
    session = BackendNodeSession(WorkflowBodyServer(backend), dataflow_id="flow")
    request = _request(1, operation, episode_id="e", tick=0, **fields)
    del request[missing]
    outputs, _ = session.handle(request)

    result = outputs[0][1]
    assert result["request_id"] == 1
    assert not result["ok"]
    assert (
        "episode" in result["error"]["message"] and "tick" in result["error"]["message"]
    )


def test_backend_node_retains_bounded_progress_and_rejects_old_commands():
    backend = MockBackend(ARMS)
    server = WorkflowBodyServer(
        backend, max_cached_results=4, episode_ids=("e",), target_ids=("left_arm",)
    )
    session = BackendNodeSession(server, dataflow_id="flow")
    request_id = 0

    def call(operation, **fields):
        nonlocal request_id
        request_id += 1
        request = _request(request_id, operation, **fields)
        return request, session.handle(request)[0][0][1]

    for operation in ("connect", "prepare", "enable"):
        assert call(operation)[1]["ok"]
    old_request = None
    for tick in range(1024):
        for operation, fields in _TICK_OPERATIONS:
            fields = dict(fields)
            if operation == "send":
                fields["command_id"] = tick * 2 + 1
            elif operation == "send_batch":
                fields["commands"] = [{**_LEFT_COMMAND, "command_id": tick * 2 + 2}]
            request, result = call(operation, episode_id="e", tick=tick, **fields)
            assert result["ok"], result
            if tick == 0 and operation == "send":
                old_request = request

    assert len(server._cache) == 4
    assert len(server._logical_operations) <= 8
    assert old_request is not None
    stale_result = session.handle(old_request)[0][0][1]
    assert "stale duplicate" in stale_result["error"]["message"]
    retries = [
        ("send", 1024, _LEFT_COMMAND),
        ("send_batch", 1024, _TICK_OPERATIONS[1][1]),
        ("send", 0, {**_LEFT_COMMAND, "command_id": 2049}),
        *[(op, 0, fields) for op, fields in _TICK_OPERATIONS[2:]],
    ]
    for operation, tick, fields in retries:
        result = call(operation, episode_id="e", tick=tick, **fields)[1]
        assert not result["ok"]
        assert "duplicate" in result["error"]["message"]


def test_body_node_progress_uses_configured_episodes_and_independent_arm_ids():
    backend = MockBackend(ARMS)
    server = WorkflowBodyServer(
        backend, episode_ids=("first", "second"), target_ids=("left_arm", "right_arm")
    )
    session = BackendNodeSession(server, dataflow_id="flow")

    def call(request_id, operation, **fields):
        return session.handle(_request(request_id, operation, **fields))[0][0][1]

    for request_id, operation in enumerate(("connect", "prepare", "enable"), start=1):
        assert call(request_id, operation)["ok"]
    for request_id, episode, target in [
        (4, "first", "left_arm"),
        (5, "first", "right_arm"),
        (6, "second", "left_arm"),
    ]:
        assert call(
            request_id,
            "send",
            episode_id=episode,
            tick=0,
            target_id=target,
            command_id=1,
            target=_POSE_FIELDS,
        )["ok"]
    retry = call(7, "send", episode_id="first", tick=1, **_LEFT_COMMAND)
    assert "duplicate" in retry["error"]["message"]
    unconfigured_episode = call(8, "advance", episode_id="other", tick=0, dt_ns=1)
    assert "unconfigured episode_id" in unconfigured_episode["error"]["message"]
    unconfigured_target = call(
        9,
        "send_batch",
        episode_id="second",
        tick=1,
        commands=[{**_LEFT_COMMAND, "target_id": "other"}],
    )
    assert "unknown body target_id" in unconfigured_target["error"]["message"]


@pytest.mark.parametrize(
    "events, stop_error",
    [
        (["prepare", "STOP"], False),
        (["prepare", "enable", "ERROR"], False),
        (["prepare", "enable", "INPUT_CLOSED"], True),
        (["prepare", "enable", "stop", "STOP"], False),
        (["prepare", "enable", SystemExit(17)], True),
        (["prepare", "enable", KeyboardInterrupt("operator stop")], True),
    ],
)
def test_dora_exit_stops_armed_xarm_before_disconnecting(
    monkeypatch, events, stop_error
):
    pytest.importorskip("pyarrow")
    from body_integration_toolkit.backends import registry
    from body_integration_toolkit.transport import arrow_packet

    class StopFailingXArm(FakeXArm):
        def set_state(self, state=0):
            super().set_state(state)
            return 19 if stop_error and state == xarm.XARM_STATE_STOP else 0

    opened = {}

    def factory(config):
        opened[config.arm_id] = StopFailingXArm(config)
        return opened[config.arm_id]

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=factory,
        time_source=lambda: 0,
        collision_guard={"enabled": False},
    )
    pending = iter(
        [
            {
                "type": "INPUT",
                "id": "body_request",
                "value": arrow_packet(_request(i, operation)),
            }
            for i, operation in enumerate(["connect", *events[:-1]], start=1)
        ]
    )
    terminal = events[-1]

    def next_event():
        event = next(pending, None)
        if event is not None:
            return event
        if isinstance(terminal, BaseException):
            assert backend.lifecycle_state == "RUNNING"
            raise terminal
        return {"type": terminal}

    node = SimpleNamespace(
        next=next_event,
        dataflow_id=lambda: "flow",
        send_output=lambda *_: None,
    )
    monkeypatch.setitem(sys.modules, "dora", SimpleNamespace(Node=lambda: node))
    monkeypatch.setattr(registry, "open_backend", lambda *_args, **_kwargs: backend)
    monkeypatch.setenv("BIT_CONFIG", str(DUAL_EXPERIMENT))
    monkeypatch.delenv("BIT_BACKEND_OPTIONS", raising=False)

    if isinstance(terminal, BaseException):
        with pytest.raises(type(terminal)) as error:
            run_backend_node("real/xarm")
        assert error.value is terminal
        if isinstance(error.value, SystemExit):
            assert error.value.code == 17
        notes = "\n".join(error.value.__notes__)
        for arm in ("left_arm", "right_arm"):
            assert f"{arm}: XArmSdkError: xArm set_state returned code 19" in notes
    elif stop_error:
        with pytest.raises(XArmSdkError, match="set_state"):
            run_backend_node("real/xarm")
    else:
        run_backend_node("real/xarm")

    for sdk in opened.values():
        stop = ("set_state", xarm.XARM_STATE_STOP)
        assert sdk.calls[-2:] == [stop, ("disconnect",)]
        assert sdk.calls.count(stop) == 1
    assert backend.lifecycle_state == "DISCONNECTED"


@pytest.mark.parametrize("boundary", ["direct", "dora"])
@pytest.mark.parametrize("prepare_interrupt", [True, False])
def test_xarm_prepare_and_stop_failures_preserve_first_interrupt(
    monkeypatch, boundary, prepare_interrupt
):
    events = []
    primary = SystemExit(17) if prepare_interrupt else OSError("injected mode failure")
    stop_interrupt = KeyboardInterrupt("injected left stop interrupt")

    class PrepareFailingXArm(FakeXArm):
        def set_mode(self, mode=0):
            if self.config.arm_id == "right_arm":
                raise primary
            return super().set_mode(mode)

        def set_state(self, state=0):
            if state == xarm.XARM_STATE_STOP:
                arm = self.config.arm_id
                first_stop = (arm, "stop") not in events
                events.append((arm, "stop"))
                if first_stop and arm == "left_arm":
                    raise stop_interrupt
            return super().set_state(state)

        def disconnect(self):
            events.append((self.config.arm_id, "disconnect"))

    backend = XArmHardwareBackend(
        ARMS,
        _configs(enable_motion=True),
        sdk_factory=PrepareFailingXArm,
        time_source=lambda: 0,
        collision_guard={"enabled": False},
    )
    expected = primary if prepare_interrupt else stop_interrupt
    if boundary == "direct":
        with pytest.raises(BaseException) as error, backend_lifecycle(backend):
            pytest.fail("prepare unexpectedly succeeded")
    else:
        pytest.importorskip("pyarrow")
        from body_integration_toolkit.backends import registry
        from body_integration_toolkit.transport import arrow_packet, decode_arrow_packet

        pending = iter(
            {
                "type": "INPUT",
                "id": "body_request",
                "value": arrow_packet(_request(request_id, operation)),
            }
            for request_id, operation in enumerate(("connect", "prepare"), start=1)
        )
        responses = []
        node = SimpleNamespace(
            next=lambda: next(pending, None),
            dataflow_id=lambda: "flow",
            send_output=lambda output, value: responses.append(
                (output, decode_arrow_packet(value))
            ),
        )
        monkeypatch.setitem(sys.modules, "dora", SimpleNamespace(Node=lambda: node))
        monkeypatch.setattr(registry, "open_backend", lambda *_args, **_kwargs: backend)
        monkeypatch.setenv("BIT_CONFIG", str(DUAL_EXPERIMENT))
        monkeypatch.delenv("BIT_BACKEND_OPTIONS", raising=False)
        with pytest.raises(BaseException) as error:
            run_backend_node("real/xarm")
        [(output, response)] = responses
        assert output == "body_result" and response["ok"]

    assert error.value is expected
    notes = "\n".join(error.value.__notes__)
    if isinstance(error.value, SystemExit):
        assert error.value.code == 17
    else:
        assert "OSError: injected mode failure" in notes
    assert "left_arm: KeyboardInterrupt: injected left stop interrupt" in notes
    assert events == [
        ("left_arm", "stop"),
        ("right_arm", "stop"),
        ("left_arm", "stop"),
        ("left_arm", "disconnect"),
        ("right_arm", "disconnect"),
    ]
    assert backend.lifecycle_state == "DISCONNECTED"


def test_serve_backend_round_trips_arrow_packets():
    pytest.importorskip("pyarrow")
    from body_integration_toolkit.transport import arrow_packet, decode_arrow_packet

    class FakeNode:
        def __init__(self, events):
            self.events = list(events)
            self.sent = []

        def next(self):
            return self.events.pop(0) if self.events else None

        def send_output(self, output_id, data):
            self.sent.append((output_id, decode_arrow_packet(data)))

    node = FakeNode(
        [
            {"type": "INPUT", "id": "other", "value": None},
            {
                "type": "INPUT",
                "id": "body_request",
                "value": arrow_packet(_request(1, "connect", producer="fusion")),
            },
            {
                "type": "INPUT",
                "id": "body_request",
                "value": arrow_packet(_request(2, "disconnect", producer="fusion")),
            },
            {"type": "INPUT", "id": "body_request", "value": None},
        ]
    )
    backend = MockBackend(bodies.load_body(DUAL_BODY).arms)
    session = BackendNodeSession(
        WorkflowBodyServer(backend),
        dataflow_id="flow",
        controller_producer="fusion",
        backend_producer="body",
    )
    serve_backend(node, session)
    assert [(output, payload["producer"]) for output, payload in node.sent] == [
        ("body_result", "body"),
        ("body_result", "body"),
    ]
    assert backend.lifecycle_state == "DISCONNECTED"
    assert len(node.events) == 1


# Thin dora nodes


@pytest.mark.parametrize("kind", sorted(NODES))
def test_backend_nodes_are_thin_entries_for_their_kind(kind):
    path = NODES[kind]
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")
    assert len(source.splitlines()) <= 20
    spec = importlib.util.spec_from_file_location(f"bit_node_{kind}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.BACKEND_KIND == kind == canonical_backend_kind(kind)
    assert callable(module.main)
    assert find_project_root(path) == ROOT


def test_project_root_honours_an_explicit_override(monkeypatch, tmp_path):
    monkeypatch.setenv("BIT_ROOT", str(ROOT))
    assert find_project_root(tmp_path) == ROOT
    monkeypatch.setenv("BIT_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="not a project root"):
        find_project_root()
    monkeypatch.delenv("BIT_ROOT")
    assert find_project_root(tmp_path) == ROOT


@pytest.mark.parametrize(
    ("kind", "package"), [("sim/mujoco", "mujoco"), ("real/xarm", "xarm")]
)
def test_node_directory_cannot_shadow_the_backend_package(monkeypatch, kind, package):
    node = NODES[kind]
    monkeypatch.setattr(sys, "path", [str(node.parent), *sys.path])
    shadow = PathFinder.find_spec(package, sys.path)
    assert shadow is not None and Path(shadow.origin or "") == node
    isolate_script_directory(node)
    resolved = PathFinder.find_spec(package, sys.path)
    assert resolved is None or Path(resolved.origin or "") != node
