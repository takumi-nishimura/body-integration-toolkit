import hashlib
import json
from pathlib import Path

import pytest

from body_integration_toolkit.bodies.configuration import load_body_config, read_yaml
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[1]
BODIES = ROOT / "configs" / "bodies"
PHYSICAL_CONFIGURATION = "frame_neck_camera_left_xarm7"

LEGACY_BODY_SHA256 = {
    "dual_xarm7": "ffc4e131e6ebd2ca1003b54f640726fb0080ff6d8b3ef38c6ab76841a1d2e40f",
    "left_xarm7": "6f04ef1263c691e64d1d2c95c4e2a5e46a66be7767ae91c3e0bcb405893501c4",
    "upright_xarm7": "1dc691d89fbaab816a04fbc6bb68377432155448e39ed2e8a22eb06e40d90e41",
}


def _canonical_digest(value: dict) -> str:
    encoded = json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize("name,expected", LEGACY_BODY_SHA256.items())
def test_body_configuration_expansion_matches_legacy_configuration(name, expected):
    assert _canonical_digest(load_body_config(BODIES / f"{name}.yaml")) == expected


@pytest.mark.parametrize("name", LEGACY_BODY_SHA256)
def test_body_configuration_expansion_preserves_legacy_key_order(name):
    expanded = load_body_config(BODIES / f"{name}.yaml")
    expected_top_level = ["id", "root_frame", "models"]
    if "head_camera" in expanded:
        expected_top_level.append("head_camera")
    if "frame" in expanded:
        expected_top_level.append("frame")
    if "safety" in expanded:
        expected_top_level.append("safety")
    expected_top_level.append("components")
    assert list(expanded) == expected_top_level
    for component in expanded["components"]:
        expected_component = ["id", "model_ref", "role"]
        if "gripper" in component:
            expected_component.append("gripper")
        expected_component.extend(["parent_frame", "mount", "initial_joints"])
        if "tcp_bounds_m" in component:
            expected_component.append("tcp_bounds_m")
        assert list(component) == expected_component


def test_dual_and_left_share_physical_configuration_with_an_explicit_gripper_difference():
    dual = read_yaml(BODIES / "dual_xarm7.yaml")
    left = read_yaml(BODIES / "left_xarm7.yaml")
    upright = read_yaml(BODIES / "upright_xarm7.yaml")

    assert dual["physical_configuration"] == PHYSICAL_CONFIGURATION
    assert left["physical_configuration"] == PHYSICAL_CONFIGURATION
    assert "physical_configuration" not in upright
    dual_left, *_ = dual["components"]
    left_left, *_ = left["components"]
    assert dual_left["physical_ref"] == left_left["physical_ref"] == "left_arm"
    assert dual_left["gripper"] == {"model": "ufactory_xarm_gripper"}
    assert "gripper" not in left_left


def test_experiment_stores_the_expanded_body_configuration():
    experiment = Experiment.load(
        ROOT / "configs" / "experiments" / "dual_xarm7_demo.yaml"
    )
    assert experiment.body_config == load_body_config(BODIES / "dual_xarm7.yaml")
    assert "physical_configuration" not in experiment.body_config
