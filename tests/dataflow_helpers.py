"""Structural dataflow-YAML helpers shared by workflow tests."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from body_integration_toolkit.configuration import load_experiment_config

ROOT = Path(__file__).resolve().parents[1]
DUAL_EXPERIMENT = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
DATAFLOW_BASELINE_FILES = (
    "dataflows/dual_xarm7_mujoco.yml",
    "dataflows/dual_xarm7_mujoco_b_alternate.yml",
    "dataflows/dual_xarm7_mujoco_fusion_replace.yml",
    "dataflows/dual_xarm7_mujoco_keyboard_a.yml",
    "dataflows/dual_xarm7_mujoco_replay.yml",
    "dataflows/dual_xarm7_mujoco_replay_fusion_replace.yml",
    "dataflows/examples/feedback_screen_mock.yml",
    "dataflows/examples/keyboard_a_scripted_mujoco.yml",
    "dataflows/mock.yml",
    "dataflows/mock_b_alternate.yml",
    "dataflows/mock_replay.yml",
)

_DATAFLOW_CORE_KEYS = {"env", "nodes"}
_NODE_CORE_KEYS = {"id", "path", "args", "inputs", "outputs", "env"}
_MISSING = object()


def write_short_dual_config(tmp_path: Path, ticks: int = 30) -> Path:
    """Write the shortened dual-arm experiment shared by workflow dataflow tests."""
    config = load_experiment_config(DUAL_EXPERIMENT)
    config["ticks_per_episode"] = ticks
    config["episodes"] = [
        episode for episode in config["episodes"] if episode["id"] != "change_at_rest"
    ]
    config["body"] = str(ROOT / "configs/bodies/dual_xarm7.yaml")
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def load_dataflow(path: Path) -> dict[str, Any]:
    """Load a dataflow YAML document and require its top-level node list."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"dataflow YAML must contain a mapping: {path}")
    if not isinstance(data.get("nodes"), list):
        raise ValueError(f"dataflow YAML must contain a node list: {path}")
    return data


def write_dataflow(path: Path, descriptor: Mapping[str, Any]) -> Path:
    """Write a dataflow mapping without depending on the input YAML formatting."""
    path.write_text(
        yaml.safe_dump(dict(descriptor), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def dataflow_node(descriptor: Mapping[str, Any], node_id: str) -> dict[str, Any]:
    """Return the unique node with *node_id* from a parsed dataflow mapping."""
    nodes = descriptor.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("dataflow descriptor must contain a node list")
    matches = [
        node for node in nodes if isinstance(node, dict) and node.get("id") == node_id
    ]
    if not matches:
        raise KeyError(f"dataflow has no node {node_id!r}")
    if len(matches) != 1:
        raise ValueError(f"dataflow has duplicate node {node_id!r}")
    return matches[0]


def resolve_dataflow_path(flow_path: Path, raw_path: str) -> Path:
    """Resolve a local node path the way dora resolves it for a descriptor file."""
    path = Path(raw_path)
    if not path.is_absolute():
        path = flow_path.parent / path
    return path.resolve()


def _local_reference(raw_path: str) -> bool:
    return bool(raw_path) and "://" not in raw_path


def _yaml_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {key: _yaml_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_yaml_value(item) for item in value]
    if isinstance(value, tuple):
        return [_yaml_value(item) for item in value]
    return value


def _absolutize_local_node_paths(descriptor: dict[str, Any], flow_path: Path) -> None:
    for node in descriptor["nodes"]:
        if not isinstance(node, dict):
            raise TypeError("dataflow nodes must be mappings")
        raw_path = node.get("path")
        if isinstance(raw_path, str) and _local_reference(raw_path):
            node["path"] = str(resolve_dataflow_path(flow_path, raw_path))


def write_dataflow_variant(
    base: Path,
    output: Path,
    *,
    env: Mapping[str, Any] | None = None,
    node_updates: Mapping[str, Mapping[str, Any]] | None = None,
    absolutize_paths: bool = True,
) -> Path:
    """Write a structurally edited copy of a dataflow YAML file.

    Node edits are addressed by node ID rather than by text formatting. Local node
    paths are absolutized by default so the copy remains executable outside the
    source descriptor directory.
    """
    descriptor = copy.deepcopy(load_dataflow(base))
    if absolutize_paths:
        _absolutize_local_node_paths(descriptor, base)
    if env is not None:
        target_env = descriptor.setdefault("env", {})
        if not isinstance(target_env, dict):
            raise TypeError("dataflow env must be a mapping")
        for key, value in env.items():
            target_env[key] = _yaml_value(value)
    if node_updates is not None:
        for node_id, updates in node_updates.items():
            node = dataflow_node(descriptor, node_id)
            for key, value in updates.items():
                node[key] = _yaml_value(value)
    return write_dataflow(output, descriptor)


def _canonical_env(raw: Any, context: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError(f"{context} must be a mapping")
    result = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"{context} keys must be strings")
        result[key] = copy.deepcopy(value)
    return result


def _canonical_input(spec: Any, context: str) -> dict[str, Any]:
    if isinstance(spec, str):
        return {"source": spec}
    if not isinstance(spec, dict):
        raise TypeError(f"{context} must be a source string or mapping")
    result = {}
    for key, value in spec.items():
        if not isinstance(key, str):
            raise TypeError(f"{context} keys must be strings")
        result[key] = copy.deepcopy(value)
    if not isinstance(result.get("source"), str):
        raise ValueError(f"{context} must declare a string source")
    return result


def _canonical_inputs(raw: Any, context: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError(f"{context} must be a mapping")
    result = {}
    for port, spec in raw.items():
        if not isinstance(port, str):
            raise TypeError(f"{context} input ports must be strings")
        result[port] = _canonical_input(spec, f"{context}[{port!r}]")
    return result


def _canonical_outputs(raw: Any, context: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise TypeError(f"{context} must be a list")
    if any(not isinstance(port, str) for port in raw):
        raise TypeError(f"{context} output ports must be strings")
    return sorted(raw)


def _extra_fields(mapping: Mapping[str, Any], core_keys: set[str]) -> dict[str, Any]:
    result = {}
    for key, value in mapping.items():
        if key in core_keys:
            continue
        if not isinstance(key, str):
            raise TypeError("dataflow mapping keys must be strings")
        result[key] = copy.deepcopy(value)
    return result


def canonicalize_dataflow(
    descriptor: Mapping[str, Any], flow_path: Path
) -> dict[str, Any]:
    """Return the launch-relevant canonical structure of a parsed dataflow.

    YAML formatting, comments, node order, input order and output order are not
    significant. Missing and empty ``args`` are both no-argument forms. Local node
    paths are resolved against the directory containing *flow_path*. Unknown
    top-level and node fields are retained exactly because they may affect launch
    behavior.
    """
    nodes = descriptor.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("dataflow descriptor must contain a node list")
    canonical_nodes = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise TypeError("dataflow nodes must be mappings")
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("dataflow nodes must have nonempty string IDs")
        if node_id in canonical_nodes:
            raise ValueError(f"dataflow has duplicate node {node_id!r}")
        raw_path = node.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"node {node_id!r} must have a nonempty string path")
        path = (
            str(resolve_dataflow_path(flow_path, raw_path))
            if _local_reference(raw_path)
            else raw_path
        )
        args = node.get("args")
        if args is None:
            args = ""
        if not isinstance(args, str):
            raise TypeError(f"node {node_id!r} args must be a string")
        canonical_nodes[node_id] = {
            "path": path,
            "args": args,
            "inputs": _canonical_inputs(
                node.get("inputs"), f"nodes[{node_id!r}].inputs"
            ),
            "outputs": _canonical_outputs(
                node.get("outputs"), f"nodes[{node_id!r}].outputs"
            ),
            "env": _canonical_env(node.get("env"), f"nodes[{node_id!r}].env"),
            "other": _extra_fields(node, _NODE_CORE_KEYS),
        }
    return {
        "env": _canonical_env(descriptor.get("env"), "dataflow.env"),
        "nodes": {key: canonical_nodes[key] for key in sorted(canonical_nodes)},
        "other": _extra_fields(descriptor, _DATAFLOW_CORE_KEYS),
    }


def canonical_dataflow_file(path: Path) -> dict[str, Any]:
    """Load and canonicalize a dataflow YAML file."""
    return canonicalize_dataflow(load_dataflow(path), path)


def _display(value: Any) -> str:
    if value is _MISSING:
        return "<missing>"
    return repr(value)


def _record_difference(
    differences: list[dict[str, str]], path: str, reference: Any, actual: Any
) -> None:
    differences.append(
        {
            "path": path,
            "reference": _display(reference),
            "actual": _display(actual),
        }
    )


def _diff_values(
    reference: Any,
    actual: Any,
    path: str,
    differences: list[dict[str, str]],
) -> None:
    if reference is _MISSING or actual is _MISSING:
        _record_difference(differences, path, reference, actual)
        return
    if type(reference) is not type(actual):
        _record_difference(differences, path, reference, actual)
        return
    if isinstance(reference, dict):
        keys = sorted(set(reference) | set(actual), key=repr)
        for key in keys:
            _diff_values(
                reference.get(key, _MISSING),
                actual.get(key, _MISSING),
                f"{path}[{key!r}]",
                differences,
            )
        return
    if isinstance(reference, list):
        for index in range(max(len(reference), len(actual))):
            left = reference[index] if index < len(reference) else _MISSING
            right = actual[index] if index < len(actual) else _MISSING
            _diff_values(left, right, f"{path}[{index}]", differences)
        return
    if reference != actual:
        _record_difference(differences, path, reference, actual)


def compare_canonical_dataflows(
    reference: Mapping[str, Any], actual: Mapping[str, Any]
) -> list[dict[str, str]]:
    """Describe structural differences between two canonical dataflows."""
    differences: list[dict[str, str]] = []
    _diff_values(dict(reference), dict(actual), "dataflow", differences)
    return differences


def compare_dataflow_files(reference: Path, actual: Path) -> list[dict[str, str]]:
    """Compare two dataflow YAML files after path and graph canonicalization."""
    return compare_canonical_dataflows(
        canonical_dataflow_file(reference), canonical_dataflow_file(actual)
    )


def format_dataflow_differences(differences: list[dict[str, str]]) -> str:
    """Format canonical dataflow differences for assertion messages."""
    return "\n".join(
        f"{item['path']}: reference={item['reference']} actual={item['actual']}"
        for item in differences
    )


def assert_dataflow_files_equivalent(reference: Path, actual: Path) -> None:
    """Assert that two dataflow YAML files have the same canonical structure."""
    differences = compare_dataflow_files(reference, actual)
    if differences:
        raise AssertionError(
            f"Dataflow descriptors differ ({reference} vs {actual}):\n"
            + format_dataflow_differences(differences)
        )
