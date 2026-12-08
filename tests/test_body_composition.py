from pathlib import Path

import pytest
import yaml

from body_integration_toolkit.bodies.configuration import (
    load_body,
    load_body_config,
    read_body,
    read_yaml,
)

ROOT = Path(__file__).resolve().parents[1]
BODIES = ROOT / "configs" / "bodies"


def _write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _write_minimal_configuration(tmp_path: Path, components: list[dict]) -> Path:
    _write_yaml(
        tmp_path / "test_arm.yaml",
        {
            "id": "test_arm",
            "revision": "test",
            "tcp_frame": "tcp",
            "joint_names": ["joint1"],
            "gripper": {"id": "test_gripper"},
        },
    )
    shared_component = {
        "model_ref": "test_arm",
        "role": "manipulator",
        "parent_frame": "root",
        "mount": {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
        "initial_joints": {"joint1": 0},
    }
    _write_yaml(
        tmp_path / "physical_configurations.yaml",
        {
            "physical_configurations": {
                "minimal_physical": {
                    "root_frame": "root",
                    "models": {"test_arm": "test_arm.yaml"},
                    "components": {"arm": shared_component},
                }
            }
        },
    )
    body_path = tmp_path / "body.yaml"
    _write_yaml(
        body_path,
        {
            "id": "minimal_body",
            "physical_configuration": "minimal_physical",
            "components": components,
        },
    )
    return body_path


def test_named_physical_configuration_expands_before_validation(tmp_path):
    body_path = _write_minimal_configuration(
        tmp_path,
        [{"physical_ref": "arm", "gripper": {"model": "test_gripper"}}],
    )

    expanded = load_body_config(body_path)

    assert expanded == {
        "id": "minimal_body",
        "root_frame": "root",
        "models": {"test_arm": "test_arm.yaml"},
        "components": [
            {
                "id": "arm",
                "model_ref": "test_arm",
                "role": "manipulator",
                "gripper": {"model": "test_gripper"},
                "parent_frame": "root",
                "mount": {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
                "initial_joints": {"joint1": 0},
            }
        ],
    }
    assert list(expanded) == ["id", "root_frame", "models", "components"]
    assert list(expanded["components"][0]) == [
        "id",
        "model_ref",
        "role",
        "gripper",
        "parent_frame",
        "mount",
        "initial_joints",
    ]
    assert load_body(body_path).arms[0].gripper == "test_gripper"


@pytest.mark.parametrize(
    "entry,match",
    [
        (
            {"physical_ref": "arm", "parent_frame": "elsewhere"},
            "only add a gripper",
        ),
        ({"physical_ref": "missing"}, "Unknown physical component"),
    ],
)
def test_component_references_are_explicit_and_narrow(tmp_path, entry, match):
    body_path = _write_minimal_configuration(tmp_path, [entry])
    with pytest.raises(ValueError, match=match):
        read_body(read_yaml(body_path), tmp_path)


@pytest.mark.parametrize("location", ["body", "component"])
def test_expanded_body_configuration_rejects_unknown_keys(location):
    expanded = load_body_config(BODIES / "dual_xarm7.yaml")
    if location == "body":
        expanded["unexpected"] = True
    else:
        expanded["components"][0]["unexpected"] = True
    with pytest.raises(ValueError, match="Unknown"):
        read_body(expanded, BODIES)


def test_safety_tcp_bounds_must_be_complete_for_every_manipulator():
    expanded = load_body_config(BODIES / "dual_xarm7.yaml")
    del expanded["components"][1]["tcp_bounds_m"]

    with pytest.raises(ValueError, match="Missing TCP bounds"):
        read_body(expanded, BODIES)


def test_safety_tcp_bounds_must_be_finite_and_ordered():
    expanded = load_body_config(BODIES / "dual_xarm7.yaml")
    expanded["components"][0]["tcp_bounds_m"]["minimum"][0] = float("nan")

    with pytest.raises(ValueError, match="TCP bounds"):
        read_body(expanded, BODIES)

    expanded = load_body_config(BODIES / "dual_xarm7.yaml")
    expanded["components"][0]["tcp_bounds_m"]["maximum"][0] = 0.0

    with pytest.raises(ValueError, match="minimum must be below maximum"):
        read_body(expanded, BODIES)


def test_safety_settings_reject_unknown_keys_and_incomplete_bounds():
    expanded = load_body_config(BODIES / "dual_xarm7.yaml")
    expanded["safety"]["unexpected"] = 1

    with pytest.raises(ValueError, match="Unknown safety settings"):
        read_body(expanded, BODIES)

    expanded = load_body_config(BODIES / "dual_xarm7.yaml")
    for component in expanded["components"]:
        component.pop("tcp_bounds_m", None)

    with pytest.raises(ValueError, match="require TCP bounds"):
        read_body(expanded, BODIES)
