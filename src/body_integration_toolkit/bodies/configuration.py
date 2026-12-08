"""Read body topology, static mounts and model references before opening a backend.

This module owns the static body layer and never imports a runtime backend.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from ..body_safety import AxisAlignedBounds, XArmSafetyConfig
from ..contracts import Arm, CameraMount, Pose
from ..geometry import compose
from .head_camera import HeadCameraRig


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key at {node.start_mark}")
        return mapping


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = yaml.load(file, Loader=_UniqueLoader)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping in {path}")
    return value


_PHYSICAL_CONFIGURATIONS_FILE = "physical_configurations.yaml"
_BODY_KEY_ORDER = (
    "id",
    "root_frame",
    "models",
    "head_camera",
    "frame",
    "safety",
    "components",
)
_BODY_REQUIRED_KEYS = frozenset({"id", "root_frame", "models", "components"})
_COMPONENT_KEY_ORDER = (
    "id",
    "model_ref",
    "role",
    "gripper",
    "parent_frame",
    "mount",
    "initial_joints",
    "tcp_bounds_m",
)
_COMPONENT_REQUIRED_KEYS = frozenset(
    {"id", "model_ref", "role", "parent_frame", "mount", "initial_joints"}
)
_PHYSICAL_CONFIGURATION_KEY_ORDER = (
    "root_frame",
    "models",
    "head_camera",
    "frame",
    "safety",
    "components",
)
_PHYSICAL_CONFIGURATION_REQUIRED_KEYS = frozenset(
    {"root_frame", "models", "components"}
)


def _expect_mapping(value: Any, description: str) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"{description} must be a mapping")
    return value


def _validate_keys(
    value: dict, required: frozenset[str], allowed: frozenset[str], description: str
) -> None:
    if unknown := set(value) - allowed:
        raise ValueError(f"Unknown {description} keys: {sorted(unknown)}")
    if missing := required - set(value):
        raise ValueError(f"Missing {description} keys: {sorted(missing)}")


def _ordered_component(component: dict) -> dict:
    return {
        key: deepcopy(component[key])
        for key in _COMPONENT_KEY_ORDER
        if key in component
    }


def _validate_physical_component(name: Any, component: Any) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError("Physical component names must be nonempty strings")
    component = _expect_mapping(component, f"physical component {name}")
    if "id" in component:
        raise ValueError(f"Physical component {name} cannot repeat its reference name")
    _validate_keys(
        component,
        _COMPONENT_REQUIRED_KEYS - {"id"},
        frozenset(key for key in _COMPONENT_KEY_ORDER if key != "id"),
        f"physical component {name}",
    )


def _physical_configurations(directory: Path) -> dict[str, dict]:
    catalog = read_yaml(directory / _PHYSICAL_CONFIGURATIONS_FILE)
    _validate_keys(
        catalog,
        frozenset({"physical_configurations"}),
        frozenset({"physical_configurations"}),
        "physical configuration catalog",
    )
    configurations = _expect_mapping(
        catalog["physical_configurations"], "physical configuration catalog"
    )
    if not configurations:
        raise ValueError("Physical configuration catalog must not be empty")
    for name, configuration in configurations.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Physical configuration names must be nonempty strings")
        configuration = _expect_mapping(configuration, f"physical configuration {name}")
        _validate_keys(
            configuration,
            _PHYSICAL_CONFIGURATION_REQUIRED_KEYS,
            frozenset(_PHYSICAL_CONFIGURATION_KEY_ORDER),
            f"physical configuration {name}",
        )
        components = _expect_mapping(
            configuration["components"], f"physical configuration {name} components"
        )
        if not components:
            raise ValueError(f"Physical configuration {name} must have components")
        for component_name, component in components.items():
            _validate_physical_component(component_name, component)
    return configurations


def _expand_component(entry: Any, shared_components: dict[str, dict]) -> dict:
    entry = _expect_mapping(entry, "body component")
    if "physical_ref" not in entry:
        description = f"body component {entry.get('id', '<unnamed>')}"
        _validate_keys(
            entry,
            _COMPONENT_REQUIRED_KEYS,
            frozenset(_COMPONENT_KEY_ORDER),
            description,
        )
        return _ordered_component(entry)

    if unknown := set(entry) - {"physical_ref", "gripper"}:
        raise ValueError(
            "Physical component references can only add a gripper: "
            f"unexpected keys {sorted(unknown)}"
        )
    reference = entry["physical_ref"]
    if not isinstance(reference, str) or not reference:
        raise ValueError("physical_ref must be a nonempty string")
    if reference not in shared_components:
        raise ValueError(f"Unknown physical component {reference!r}")
    source = shared_components[reference]
    if "gripper" in entry:
        if "gripper" in source:
            raise ValueError(
                f"Physical component {reference!r} already selects a gripper"
            )
        if source["role"] != "manipulator":
            raise ValueError(f"Physical component {reference!r} is not a manipulator")
    merged = {"id": reference, **source}
    if "gripper" in entry:
        merged["gripper"] = entry["gripper"]
    return _ordered_component(merged)


def expand_body_config(config: dict, directory: Path) -> dict:
    """Expand one explicitly referenced physical configuration, when present."""
    if "physical_configuration" not in config:
        return deepcopy(config)
    _validate_keys(
        config,
        frozenset({"id", "physical_configuration", "components"}),
        frozenset({"id", "physical_configuration", "components"}),
        "composed body configuration",
    )
    name = config["physical_configuration"]
    if not isinstance(name, str) or not name:
        raise ValueError("physical_configuration must be a nonempty string")
    configurations = _physical_configurations(directory)
    if name not in configurations:
        raise ValueError(f"Unknown physical configuration {name!r}")
    physical = configurations[name]
    entries = config["components"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("components must be a nonempty list")
    expanded = {"id": deepcopy(config["id"])}
    for key in _PHYSICAL_CONFIGURATION_KEY_ORDER[:-1]:
        if key in physical:
            expanded[key] = deepcopy(physical[key])
    expanded["components"] = [
        _expand_component(entry, physical["components"]) for entry in entries
    ]
    return expanded


def load_body_config(path: Path) -> dict:
    """Load a body configuration with its explicit composition fully expanded."""
    return expand_body_config(read_yaml(path), path.parent)


def _validate_expanded_body(config: dict) -> None:
    _validate_keys(
        config,
        _BODY_REQUIRED_KEYS,
        frozenset(_BODY_KEY_ORDER),
        "body configuration",
    )
    components = config["components"]
    if not isinstance(components, list):
        raise TypeError("components must be a list")
    for index, component in enumerate(components):
        component = _expect_mapping(component, f"body component {index}")
        description = f"body component {component.get('id', index)}"
        _validate_keys(
            component,
            _COMPONENT_REQUIRED_KEYS,
            frozenset(_COMPONENT_KEY_ORDER),
            description,
        )


@dataclass(frozen=True)
class Body:
    id: str
    root_frame: str
    arms: tuple[Arm, ...]
    model_ids: dict[str, str]
    models: dict[str, dict]
    head_camera: HeadCameraRig | None = None
    camera_mounts: tuple[CameraMount, ...] = ()
    frame_model: str | None = None
    safety: XArmSafetyConfig | None = None


BodyConfiguration = Body
"""The DESIGN.md name for a validated body configuration."""


def _component_gripper(component: dict, model: dict) -> str | None:
    """Resolve the optional per-arm gripper selection without changing old bodies."""
    selection = component.get("gripper")
    if selection is None or selection is False:
        return None
    metadata = model.get("gripper")
    supported = metadata.get("id") if isinstance(metadata, dict) else None
    if not isinstance(supported, str) or not supported:
        raise ValueError(f"Model {model['id']} does not define a supported gripper")
    if selection is True or selection == supported:
        return supported
    if isinstance(selection, dict):
        unknown = set(selection) - {"enabled", "model"}
        if unknown:
            raise ValueError(f"Unknown gripper settings: {sorted(unknown)}")
        enabled = selection.get("enabled", True)
        if enabled is False:
            return None
        if enabled is not True:
            raise ValueError("gripper.enabled must be a boolean")
        model_name = selection.get("model", supported)
        if model_name == supported:
            return model_name
    raise ValueError(f"Unsupported gripper for {component['id']}: {selection!r}")


def read_body(config: dict, directory: Path) -> Body:
    config = expand_body_config(config, directory)
    models = {
        key: read_yaml(directory / path) for key, path in config["models"].items()
    }
    return resolve_body(config, models)


def _read_tcp_bounds(value: Any, description: str) -> AxisAlignedBounds:
    value = _expect_mapping(value, f"TCP bounds for {description}")
    _validate_keys(
        value,
        frozenset({"minimum", "maximum"}),
        frozenset({"minimum", "maximum"}),
        f"TCP bounds for {description}",
    )

    def corner(name: str) -> tuple[float, float, float]:
        corner_value = value[name]
        if not isinstance(corner_value, list | tuple) or len(corner_value) != 3:
            raise ValueError(
                f"TCP bounds {name} for {description} must have three values"
            )
        values = tuple(float(v) for v in corner_value)
        return values[0], values[1], values[2]

    try:
        return AxisAlignedBounds(corner("minimum"), corner("maximum"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid TCP bounds for {description}: {error}") from error


_SAFETY_SETTING_KEYS = frozenset(
    {
        "collision_margin_m",
        "initial_sweep_substeps",
        "max_sweep_substeps",
        "max_configuration_checks",
        "max_distance_queries",
        "gripper_motion_model",
        "settle_time_ns",
        "bounded_window_ns",
        "max_finger_surface_speed_m_s",
    }
)


def _resolve_safety(config: dict, components: list[dict]) -> XArmSafetyConfig | None:
    manipulators = [part["id"] for part in components if part["role"] == "manipulator"]
    bound_parts = [part for part in components if "tcp_bounds_m" in part]
    for part in bound_parts:
        if part["role"] != "manipulator":
            raise ValueError(f"TCP bounds are only valid on manipulators: {part['id']}")
    if not bound_parts:
        if "safety" in config:
            raise ValueError("safety settings require TCP bounds on every manipulator")
        return None
    missing = sorted(set(manipulators) - {part["id"] for part in bound_parts})
    if missing:
        raise ValueError(f"Missing TCP bounds for manipulators: {missing}")
    settings = config.get("safety", {})
    settings = _expect_mapping(settings, "safety settings")
    _validate_keys(settings, frozenset(), _SAFETY_SETTING_KEYS, "safety settings")
    bounds = {
        part["id"]: _read_tcp_bounds(part["tcp_bounds_m"], part["id"])
        for part in bound_parts
    }
    try:
        return XArmSafetyConfig(bounds, **deepcopy(settings))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid safety settings: {error}") from error


def resolve_body(config: dict, models: dict[str, dict]) -> Body:
    _validate_expanded_body(config)
    root = config["root_frame"]
    if set(config["models"]) != set(models):
        raise ValueError("Inconsistent model definitions")
    for name, model in models.items():
        joints = model["joint_names"]
        if model["id"] != name or not model["revision"] or not model["tcp_frame"]:
            raise ValueError(f"Inconsistent model reference {name}")
        if not joints or len(joints) != len(set(joints)):
            raise ValueError(f"Expected unique joint names for {name}")

    components = config["components"]
    ids = [part["id"] for part in components]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Component IDs must be nonempty and unique")
    parts = {part["id"] + "/base": part for part in components}
    if root in parts:
        raise ValueError(f"Body root {root} cannot also be a mounted frame")
    resolved = {root: Pose()}

    def resolve(frame: str, ancestors: set[str]) -> Pose:
        if frame in resolved:
            return resolved[frame]
        if frame not in parts or frame in ancestors:
            raise ValueError(f"Unknown or cyclic mount frame {frame}")
        part = parts[frame]
        parent = resolve(part["parent_frame"], ancestors | {frame})
        resolved[frame] = compose(parent, Pose(**part["mount"]))
        return resolved[frame]

    arms = []
    camera_mounts = []
    model_ids = {}
    for component in components:
        name, ref = component["id"], component["model_ref"]
        role = component["role"]
        if role not in {"manipulator", "camera_mount"} or ref not in models:
            raise ValueError(f"Unsupported role or model for {name}")
        joint_names = models[ref]["joint_names"]
        initial = component["initial_joints"]
        if set(joint_names) != set(initial) or not all(
            isfinite(v) for v in initial.values()
        ):
            raise ValueError(
                f"Initial joint positions for {name} must match model {ref}"
            )
        mount = resolve(name + "/base", set())
        joints = tuple(initial[j] for j in joint_names)
        if role == "manipulator":
            arms.append(
                Arm(name, mount, joints, _component_gripper(component, models[ref]))
            )
            model_ids[name] = ref
        else:
            camera_mounts.append(CameraMount(name, ref, mount, joints))
    safety = _resolve_safety(config, components)
    frame = config.get("frame")
    frame_model = None
    if frame is not None:
        if not isinstance(frame, dict) or set(frame) != {"model"}:
            raise ValueError("frame must be a mapping with exactly one model key")
        frame_model = frame["model"]
        if frame_model != "aluminum_frame":
            raise ValueError(f"Unsupported frame model: {frame_model}")

    head = config.get("head_camera")
    return Body(
        config["id"],
        root,
        tuple(arms),
        model_ids,
        models,
        HeadCameraRig(**head) if head is not None else None,
        tuple(camera_mounts),
        frame_model,
        safety,
    )


def load_body(path: Path) -> Body:
    return read_body(read_yaml(path), path.parent)
