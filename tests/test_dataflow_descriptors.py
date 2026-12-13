"""Baseline tests for structural comparison of the checked-in dora dataflows."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from tests.dataflow_helpers import (
    DATAFLOW_BASELINE_FILES,
    assert_dataflow_files_equivalent,
    canonical_dataflow_file,
    compare_dataflow_files,
    dataflow_node,
    load_dataflow,
    resolve_dataflow_path,
    write_dataflow,
)

ROOT = Path(__file__).resolve().parents[1]


def _copy_with_absolute_paths(reference: Path) -> dict:
    descriptor = copy.deepcopy(load_dataflow(reference))
    for node in descriptor["nodes"]:
        node["path"] = str(resolve_dataflow_path(reference, node["path"]))
    return descriptor


def _write_reordered_copy(reference: Path, output: Path) -> Path:
    """Write a formatting- and ordering-variant copy with unchanged structure."""
    descriptor = _copy_with_absolute_paths(reference)
    env = descriptor.get("env")
    if isinstance(env, dict):
        descriptor["env"] = dict(reversed(list(env.items())))
    nodes = []
    for node in reversed(descriptor["nodes"]):
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            reordered_inputs = dict(reversed(list(inputs.items())))
            for port, spec in reordered_inputs.items():
                if isinstance(spec, str):
                    reordered_inputs[port] = {"source": spec}
                    break
            node["inputs"] = reordered_inputs
        outputs = node.get("outputs")
        if isinstance(outputs, list):
            node["outputs"] = list(reversed(outputs))
        if "args" not in node:
            node["args"] = ""
        nodes.append(node)
    descriptor["nodes"] = nodes
    return write_dataflow(output, descriptor)


def test_dataflow_baseline_inventory_is_fixed():
    actual = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "dataflows").rglob("*.yml")
    )
    assert actual == list(DATAFLOW_BASELINE_FILES)


@pytest.mark.parametrize("relative_path", DATAFLOW_BASELINE_FILES)
def test_dataflow_baseline_normalizes_formatting_not_structure(tmp_path, relative_path):
    reference = ROOT / relative_path
    variant = _write_reordered_copy(reference, tmp_path / "reordered.yml")

    assert compare_dataflow_files(reference, variant) == []
    assert_dataflow_files_equivalent(reference, variant)


@pytest.mark.parametrize("relative_path", DATAFLOW_BASELINE_FILES)
def test_dataflow_baseline_exposes_required_canonical_fields(relative_path):
    canonical = canonical_dataflow_file(ROOT / relative_path)

    assert canonical["env"]
    assert canonical["nodes"]
    for node_id, node in canonical["nodes"].items():
        assert isinstance(node_id, str)
        assert set(node) == {"path", "args", "inputs", "outputs", "env", "other"}
        assert Path(node["path"]).is_absolute()
        assert isinstance(node["args"], str)
        assert all(
            isinstance(port, str) and isinstance(connection["source"], str)
            for port, connection in node["inputs"].items()
        )
        assert all(isinstance(port, str) for port in node["outputs"])


def test_dataflow_comparison_resolves_lexical_path_equivalents(tmp_path):
    reference = ROOT / "dataflows/mock.yml"
    descriptor = _copy_with_absolute_paths(reference)
    dataflow_node(descriptor, "input_b")["path"] = str(
        ROOT / "nodes/../nodes/sources/scripted.py"
    )
    variant = write_dataflow(tmp_path / "lexical-path.yml", descriptor)

    assert compare_dataflow_files(reference, variant) == []


def test_dataflow_comparison_reports_every_required_structural_field(tmp_path):
    reference = ROOT / "dataflows/mock.yml"

    def check(label, mutate, expected_path):
        descriptor = _copy_with_absolute_paths(reference)
        mutate(descriptor)
        variant = write_dataflow(tmp_path / f"{label}.yml", descriptor)
        differences = compare_dataflow_files(reference, variant)
        paths = "\n".join(item["path"] for item in differences)
        assert expected_path in paths

    check(
        "env",
        lambda descriptor: descriptor["env"].__setitem__("BIT_EPISODE", "equal"),
        "dataflow['env']['BIT_EPISODE']",
    )
    check(
        "path",
        lambda descriptor: dataflow_node(descriptor, "input_b").__setitem__(
            "path", str(ROOT / "nodes/controllers/weighted_fusion.py")
        ),
        "dataflow['nodes']['input_b']['path']",
    )
    check(
        "args",
        lambda descriptor: dataflow_node(descriptor, "input_b").__setitem__(
            "args", "C"
        ),
        "dataflow['nodes']['input_b']['args']",
    )
    check(
        "node-id",
        lambda descriptor: dataflow_node(descriptor, "input_b").__setitem__(
            "id", "renamed_b"
        ),
        "dataflow['nodes']['input_b']",
    )
    check(
        "input",
        lambda descriptor: dataflow_node(descriptor, "align")["inputs"].__setitem__(
            "participant_pose_b", "input_a/participant_pose"
        ),
        "dataflow['nodes']['align']['inputs']['participant_pose_b']['source']",
    )
    check(
        "output",
        lambda descriptor: dataflow_node(descriptor, "backend")["outputs"].remove(
            "camera_frame"
        ),
        "dataflow['nodes']['backend']['outputs']",
    )


@pytest.mark.parametrize("relative_path", DATAFLOW_BASELINE_FILES)
def test_record_receipt_inputs_use_backpressure(relative_path):
    descriptor = load_dataflow(ROOT / relative_path)
    receipt = dataflow_node(descriptor, "controller")["inputs"]["record_receipt"]

    assert receipt == {
        "source": "recorder/record_receipt",
        "queue_policy": "backpressure",
    }


def test_assert_dataflow_files_equivalent_reports_the_difference_path(tmp_path):
    reference = ROOT / "dataflows/mock.yml"
    descriptor = _copy_with_absolute_paths(reference)
    dataflow_node(descriptor, "input_b")["args"] = "C"
    variant = write_dataflow(tmp_path / "different.yml", descriptor)

    with pytest.raises(AssertionError, match=r"input_b.*args"):
        assert_dataflow_files_equivalent(reference, variant)
