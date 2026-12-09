"""Strict loading and expansion of participant-centered experiment configurations."""

from copy import deepcopy
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from .controllers.operation_feel import OperationFeelConfig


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


_EXPERIMENT_COMPOSITIONS_FILE = "experiment_compositions.yaml"
_EXPERIMENT_COMPOSITION_GROUPS = frozenset(
    {"control_conditions", "input_profiles", "finite_lengths"}
)
_EXPERIMENT_KEY_ORDER = (
    "id",
    "body",
    "period_ns",
    "capture_every_ticks",
    "ticks_per_episode",
    "metadata",
    "clocks",
    "frames",
    "head_camera",
    "tracking",
    "controller",
    "operation_feel",
    "streams",
    "participants",
    "episodes",
)
_CONTROL_PARAMETER_KEYS = (
    "max_age_ns",
    "max_interval_ns",
    "max_rotation_rad",
    "max_step_m",
)
_CONTROLLER_KEY_ORDER = ("type", "mode", *_CONTROL_PARAMETER_KEYS)
_CONTROLLER_REQUIRED_KEYS = frozenset({"type", "mode", *_CONTROL_PARAMETER_KEYS})
_CONTROL_CONDITION_KEYS = frozenset({"period_ns", "control"})
_CONTROL_REQUIRED_KEYS = frozenset(_CONTROL_PARAMETER_KEYS)
_PARTICIPANT_KINDS = frozenset({"teleoperator", "policy", "source"})
_COMMON_PROFILE_KEYS = frozenset(
    {
        "type",
        "mount",
        "basis",
        "motion_scale",
        "frame",
        "timing",
        "trajectory_ticks",
        "translation_m",
        "rotation_vector_rad",
    }
)
_PROFILE_KEYS = {
    ("source", "scripted"): _COMMON_PROFILE_KEYS,
    ("source", "replay"): _COMMON_PROFILE_KEYS | {"session"},
    ("teleoperator", "keyboard"): _COMMON_PROFILE_KEYS
    | {
        "linear_speed_m_s",
        "angular_speed_rad_s",
        "gripper_speed_fraction_s",
    },
    ("teleoperator", "mocap"): _COMMON_PROFILE_KEYS | {"stream", "targets"},
    ("teleoperator", "xr_controller"): _COMMON_PROFILE_KEYS,
    ("policy", "lerobot"): _COMMON_PROFILE_KEYS | {"checkpoint", "observations"},
}
_STREAM_KEYS = frozenset({"type"})
_EXPERIMENT_TOP_LEVEL_KEYS = frozenset(_EXPERIMENT_KEY_ORDER) | {
    "control_condition",
    "finite_length",
    "finite_variant_of",
}


def _validate_composition_name(name: Any, description: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{description} names must be nonempty strings")


def _validate_control_condition(name: Any, condition: Any) -> None:
    _validate_composition_name(name, "Control condition")
    condition = _expect_mapping(condition, f"control condition {name}")
    _validate_keys(
        condition,
        _CONTROL_CONDITION_KEYS,
        _CONTROL_CONDITION_KEYS,
        f"control condition {name}",
    )
    period = condition["period_ns"]
    if type(period) is not int or period < 1:
        raise ValueError(f"control condition {name} period_ns must be positive")
    control = _expect_mapping(condition["control"], f"control condition {name} control")
    _validate_keys(
        control,
        _CONTROL_REQUIRED_KEYS | {"mode"},
        _CONTROL_REQUIRED_KEYS | {"mode"},
        f"control condition {name} control",
    )


def _experiment_compositions(directory: Path) -> dict[str, dict]:
    catalog = read_yaml(directory / _EXPERIMENT_COMPOSITIONS_FILE)
    _validate_keys(
        catalog,
        _EXPERIMENT_COMPOSITION_GROUPS,
        _EXPERIMENT_COMPOSITION_GROUPS,
        "experiment composition catalog",
    )
    conditions = _expect_mapping(
        catalog["control_conditions"], "control condition catalog"
    )
    profiles = _expect_mapping(catalog["input_profiles"], "input profile catalog")
    lengths = _expect_mapping(catalog["finite_lengths"], "finite length catalog")
    for name, condition in conditions.items():
        _validate_control_condition(name, condition)
    for name, profile in profiles.items():
        _validate_composition_name(name, "Input profile")
        profile = _expect_mapping(profile, f"input profile {name}")
        if not profile:
            raise ValueError(f"input profile {name} must not be empty")
        _validate_participant_entry(profile, f"input profile {name}")
        if "input_profile" in profile:
            raise ValueError(f"input profile {name} cannot reference another profile")
    for name, length in lengths.items():
        _validate_composition_name(name, "Finite length")
        if type(length) is not int or length < 1:
            raise ValueError(f"finite length {name} must be a positive integer")
    return {
        "control_conditions": conditions,
        "input_profiles": profiles,
        "finite_lengths": lengths,
    }


def _uses_input_profiles(participants: Any) -> bool:
    return isinstance(participants, dict) and any(
        isinstance(profile, dict) and "input_profile" in profile
        for profile in participants.values()
    )


def _validate_controller(controller: Any, description: str = "controller") -> None:
    controller = _expect_mapping(controller, description)
    _validate_keys(
        controller,
        _CONTROLLER_REQUIRED_KEYS,
        frozenset(_CONTROLLER_KEY_ORDER),
        description,
    )
    if controller["type"] != "weighted_fusion":
        raise ValueError(f"Unknown controller type {controller['type']!r}")
    if controller["mode"] not in {"previous_target", "measured_pose"}:
        raise ValueError(f"Unknown controller mode {controller['mode']!r}")
    for field in ("max_age_ns", "max_interval_ns"):
        if type(controller[field]) is not int or controller[field] < 1:
            raise ValueError(f"{description} {field} must be a positive integer")
    for field in ("max_rotation_rad", "max_step_m"):
        value = controller[field]
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{description} {field} must be finite and positive")


def _validate_mocap_targets(targets: Any, description: str) -> None:
    targets = _expect_mapping(targets, f"{description} targets")
    if not targets:
        raise ValueError(f"{description} targets must not be empty")
    for arm, target in targets.items():
        if not isinstance(arm, str) or not arm:
            raise ValueError(f"{description} target names must be nonempty strings")
        target = _expect_mapping(target, f"{description} target {arm}")
        allowed = {"rigid_body", "rigid_body_id", "offset"}
        if unknown := set(target) - allowed:
            raise ValueError(
                f"Unknown {description} target {arm} keys: {sorted(unknown)}"
            )
        if "rigid_body" not in target and "rigid_body_id" not in target:
            raise ValueError(
                f"{description} target {arm} needs rigid_body or rigid_body_id"
            )


def _validate_participant_entry(entry: Any, description: str) -> None:
    entry = _expect_mapping(entry, description)
    if "input_profile" in entry:
        if set(entry) != {"input_profile"}:
            raise ValueError(
                f"{description} cannot add fields to an input_profile reference"
            )
        return
    kinds = _PARTICIPANT_KINDS & set(entry)
    if len(kinds) != 1 or set(entry) != kinds:
        raise ValueError(
            f"{description} must contain exactly one of teleoperator, policy or source"
        )
    kind = next(iter(kinds))
    spec = _expect_mapping(entry[kind], f"{description}.{kind}")
    input_type = spec.get("type")
    if not isinstance(input_type, str) or not input_type:
        raise ValueError(f"{description}.{kind}.type must be a nonempty string")
    allowed = _PROFILE_KEYS.get((kind, input_type))
    if allowed is None:
        raise ValueError(f"Unknown {kind} type {input_type!r} in {description}")
    if unknown := set(spec) - allowed:
        raise ValueError(f"Unknown {description}.{kind} keys: {sorted(unknown)}")
    if (kind, input_type) == ("teleoperator", "mocap"):
        _validate_mocap_targets(spec.get("targets"), description)


def validate_participants(participants: Any) -> None:
    """Validate the canonical participant assignment schema strictly."""
    participants = _expect_mapping(participants, "participants")
    if not participants:
        raise ValueError("participants must not be empty")
    for participant, entry in participants.items():
        if not isinstance(participant, str) or not participant:
            raise ValueError("participant IDs must be nonempty strings")
        _validate_participant_entry(entry, f"participant {participant}")


def validate_streams(streams: Any) -> None:
    """Validate shared stream declarations without interpreting their payloads."""
    if streams is None:
        return
    streams = _expect_mapping(streams, "streams")
    for name, spec in streams.items():
        if not isinstance(name, str) or not name:
            raise ValueError("stream IDs must be nonempty strings")
        spec = _expect_mapping(spec, f"stream {name}")
        _validate_keys(spec, frozenset({"type"}), _STREAM_KEYS, f"stream {name}")
        if not isinstance(spec["type"], str) or not spec["type"]:
            raise ValueError(f"stream {name} type must be a nonempty string")


def validate_experiment_schema(config: dict) -> None:
    """Reject legacy or unknown experiment keys and validate the new schema."""
    if "inputs" in config:
        raise ValueError("The legacy inputs key is not supported; use participants")
    if "control" in config:
        raise ValueError("The legacy control key is not supported; use controller")
    if unknown := set(config) - _EXPERIMENT_TOP_LEVEL_KEYS:
        raise ValueError(f"Unknown experiment keys: {sorted(unknown)}")
    validate_participants(config.get("participants"))
    validate_streams(config.get("streams"))
    if "controller" in config:
        _validate_controller(config["controller"])
    if "operation_feel" in config:
        OperationFeelConfig.from_mapping(config["operation_feel"])


def _ordered_controller(controller: dict) -> dict:
    return {key: deepcopy(controller[key]) for key in _CONTROLLER_KEY_ORDER}


def _legacy_control_parameters(controller: dict) -> dict:
    """Expose weighted-fusion parameters to the current control runtime."""
    return {
        key: deepcopy(controller[key]) for key in ("mode", *_CONTROL_PARAMETER_KEYS)
    }


def _expand_input_profile(entry: Any, profiles: dict[str, dict]) -> dict:
    if not isinstance(entry, dict) or "input_profile" not in entry:
        return deepcopy(entry)
    if set(entry) != {"input_profile"}:
        raise ValueError(
            "Input profile references cannot add or override fields: "
            f"unexpected keys {sorted(set(entry) - {'input_profile'})}"
        )
    name = entry["input_profile"]
    if not isinstance(name, str) or not name:
        raise ValueError("input_profile must be a nonempty string")
    if name not in profiles:
        raise ValueError(f"Unknown input profile {name!r}")
    return deepcopy(profiles[name])


def _finite_length_value(config: dict, lengths: dict) -> int | None:
    if "finite_length" not in config:
        return None
    if "ticks_per_episode" in config:
        raise ValueError("finite_length cannot also define ticks_per_episode")
    name = config["finite_length"]
    if not isinstance(name, str) or not name:
        raise ValueError("finite_length must be a nonempty string")
    if name not in lengths:
        raise ValueError(f"Unknown finite length {name!r}")
    return lengths[name]


def _ordered_experiment_config(config: dict) -> dict:
    ordered = {
        key: deepcopy(config[key]) for key in _EXPERIMENT_KEY_ORDER if key in config
    }
    for key, value in config.items():
        if key not in ordered:
            ordered[key] = deepcopy(value)
    return ordered


def _expand_finite_variant(config: dict, directory: Path) -> dict:
    required = frozenset({"id", "finite_variant_of", "finite_length"})
    _validate_keys(config, required, required, "finite experiment variant")
    reference = config["finite_variant_of"]
    if not isinstance(reference, str) or not reference:
        raise ValueError("finite_variant_of must be a nonempty string")
    if (
        Path(reference).name != reference
        or "\\" in reference
        or not reference.endswith(".yaml")
    ):
        raise ValueError("finite_variant_of must name a sibling experiment YAML file")
    base = read_yaml(directory / reference)
    if "finite_variant_of" in base:
        raise ValueError("Finite experiment variants cannot be nested")
    base = expand_experiment_config(base, directory)
    if "ticks_per_episode" in base:
        raise ValueError(
            "finite_variant_of requires an open-ended base, but the base is already finite"
        )
    length = _finite_length_value(
        config, _experiment_compositions(directory)["finite_lengths"]
    )
    assert length is not None
    expanded = deepcopy(base)
    expanded["id"] = deepcopy(config["id"])
    expanded["ticks_per_episode"] = length
    return _ordered_experiment_config(expanded)


def expand_experiment_config(config: dict, directory: Path) -> dict:
    """Expand explicitly named experiment conditions, profiles and lengths."""
    if "inputs" in config or "control" in config:
        validate_experiment_schema(config)
    if "finite_variant_of" in config:
        return _expand_finite_variant(config, directory)
    uses_composition = (
        "control_condition" in config
        or "finite_length" in config
        or _uses_input_profiles(config.get("participants"))
    )
    if not uses_composition:
        expanded = deepcopy(config)
        validate_experiment_schema(expanded)
        return _ordered_experiment_config(expanded)

    compositions = _experiment_compositions(directory)
    condition = None
    if "control_condition" in config:
        if "period_ns" in config:
            raise ValueError("control_condition cannot also define period_ns")
        if "controller" in config:
            raise ValueError("control_condition cannot also define controller")
        name = config["control_condition"]
        if not isinstance(name, str) or not name:
            raise ValueError("control_condition must be a nonempty string")
        conditions = compositions["control_conditions"]
        if name not in conditions:
            raise ValueError(f"Unknown control condition {name!r}")
        condition = conditions[name]

    finite_length = _finite_length_value(config, compositions["finite_lengths"])

    participants = config.get("participants")
    if isinstance(participants, dict):
        expanded_participants = {
            who: _expand_input_profile(entry, compositions["input_profiles"])
            for who, entry in participants.items()
        }
    else:
        expanded_participants = deepcopy(participants)

    expanded = {}
    for key in _EXPERIMENT_KEY_ORDER:
        if key == "period_ns" and condition is not None:
            expanded[key] = deepcopy(condition["period_ns"])
        elif key == "ticks_per_episode" and finite_length is not None:
            expanded[key] = finite_length
        elif key == "controller" and condition is not None:
            expanded[key] = _ordered_controller(
                {"type": "weighted_fusion", **condition["control"]}
            )
        elif key == "participants" and "participants" in config:
            expanded[key] = expanded_participants
        elif key in config:
            expanded[key] = deepcopy(config[key])
    for key, value in config.items():
        if key in {"control_condition", "finite_length"} or key in expanded:
            continue
        expanded[key] = deepcopy(value)
    validate_experiment_schema(expanded)
    return _ordered_experiment_config(expanded)


def load_experiment_config(path: Path) -> dict:
    """Load an experiment configuration with explicit composition expanded."""
    return expand_experiment_config(read_yaml(path), path.parent)
