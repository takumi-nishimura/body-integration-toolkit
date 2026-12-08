"""Tests for generated standard dataflow descriptors."""

from pathlib import Path

import pytest
import yaml

import scripts.generate_standard_dataflows as generator
from scripts.generate_standard_dataflows import (
    GENERATED_DATAFLOW_NAMES,
    generated_standard_dataflows,
)
from tests.dataflow_helpers import (
    canonical_dataflow_file,
    canonicalize_dataflow,
    compare_canonical_dataflows,
    format_dataflow_differences,
)

ROOT = Path(__file__).resolve().parents[1]


def test_generated_inventory_is_exactly_the_shared_standard_family():
    assert GENERATED_DATAFLOW_NAMES == (
        "dual_xarm7_mujoco.yml",
        "dual_xarm7_mujoco_b_alternate.yml",
        "dual_xarm7_mujoco_fusion_replace.yml",
        "dual_xarm7_mujoco_replay.yml",
        "dual_xarm7_mujoco_replay_fusion_replace.yml",
        "mock.yml",
        "mock_b_alternate.yml",
        "mock_replay.yml",
    )


@pytest.mark.parametrize("filename", GENERATED_DATAFLOW_NAMES)
def test_generated_standard_dataflow_matches_public_canonical_structure(filename):
    public_path = ROOT / "dataflows" / filename
    generated_yaml = generated_standard_dataflows()[filename]
    parsed = yaml.safe_load(generated_yaml)

    differences = compare_canonical_dataflows(
        canonical_dataflow_file(public_path),
        canonicalize_dataflow(parsed, public_path),
    )

    assert differences == [], format_dataflow_differences(differences)


def test_checked_in_standard_dataflows_are_generator_output():
    mismatches = [
        filename
        for filename, generated in generated_standard_dataflows().items()
        if (ROOT / "dataflows" / filename).read_text(encoding="utf-8") != generated
    ]

    assert mismatches == []


def test_generator_check_accepts_checked_in_output(capsys):
    assert generator.main(["--check"]) == 0

    captured = capsys.readouterr()
    assert "standard dataflows match" in captured.out
    assert captured.err == ""
