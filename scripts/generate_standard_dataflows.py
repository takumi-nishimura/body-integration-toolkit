"""Generate the checked-in standard dora dataflow descriptors.

The shared graph is written explicitly so the replaceable node positions and the
actual connections remain visible. Per-file variation is confined to the small
backend and implementation table below; there is no conditional YAML template.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATAFLOW_DIR = ROOT / "dataflows"
EXPERIMENT_CONFIG = "configs/experiments/dual_xarm7_demo.yaml"

EXPERIMENT = "../nodes/experiment.py"
REPLAY_EXPERIMENT = "../nodes/replay_experiment.py"
SCRIPTED_INPUT = "../nodes/sources/scripted.py"
REPLAY_INPUT = "../nodes/sources/replay.py"
WEIGHTED_FUSION = "../nodes/controllers/weighted_fusion.py"
WEIGHTED_FUSION_MEASURED = "../nodes/controllers/weighted_fusion_measured.py"


@dataclass(frozen=True)
class NodeImplementations:
    """Implementation paths for the replaceable positions in the graph."""

    experiment: str
    input_a: str
    input_b: str
    fusion: str


@dataclass(frozen=True)
class StandardDataflowVariant:
    """Backend and implementation choices for one published dataflow."""

    backend: str
    implementations: NodeImplementations
    alternate_b: bool = False


LIVE_IMPLEMENTATIONS = NodeImplementations(
    experiment=EXPERIMENT,
    input_a=SCRIPTED_INPUT,
    input_b=SCRIPTED_INPUT,
    fusion=WEIGHTED_FUSION,
)
REPLAY_IMPLEMENTATIONS = NodeImplementations(
    experiment=REPLAY_EXPERIMENT,
    input_a=REPLAY_INPUT,
    input_b=REPLAY_INPUT,
    fusion=WEIGHTED_FUSION,
)

STANDARD_DATAFLOW_VARIANTS: dict[str, StandardDataflowVariant] = {
    "dual_xarm7_mujoco.yml": StandardDataflowVariant(
        backend="mujoco",
        implementations=LIVE_IMPLEMENTATIONS,
    ),
    "dual_xarm7_mujoco_b_alternate.yml": StandardDataflowVariant(
        backend="mujoco",
        implementations=replace(LIVE_IMPLEMENTATIONS, input_b=SCRIPTED_INPUT),
        alternate_b=True,
    ),
    "dual_xarm7_mujoco_fusion_replace.yml": StandardDataflowVariant(
        backend="mujoco",
        implementations=replace(LIVE_IMPLEMENTATIONS, fusion=WEIGHTED_FUSION_MEASURED),
    ),
    "dual_xarm7_mujoco_replay.yml": StandardDataflowVariant(
        backend="mujoco",
        implementations=REPLAY_IMPLEMENTATIONS,
    ),
    "dual_xarm7_mujoco_replay_fusion_replace.yml": StandardDataflowVariant(
        backend="mujoco",
        implementations=replace(
            REPLAY_IMPLEMENTATIONS, fusion=WEIGHTED_FUSION_MEASURED
        ),
    ),
    "mock.yml": StandardDataflowVariant(
        backend="mock",
        implementations=LIVE_IMPLEMENTATIONS,
    ),
    "mock_b_alternate.yml": StandardDataflowVariant(
        backend="mock",
        implementations=replace(LIVE_IMPLEMENTATIONS, input_b=SCRIPTED_INPUT),
        alternate_b=True,
    ),
    "mock_replay.yml": StandardDataflowVariant(
        backend="mock",
        implementations=REPLAY_IMPLEMENTATIONS,
    ),
}
GENERATED_DATAFLOW_NAMES = tuple(STANDARD_DATAFLOW_VARIANTS)


class _FlowStyleList(list[str]):
    """Marker type for port lists rendered on one YAML line."""


class _StandardDataflowDumper(yaml.SafeDumper):
    """YAML dumper matching the established dataflow formatting."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def _represent_flow_style_list(dumper, data):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


_StandardDataflowDumper.add_representer(_FlowStyleList, _represent_flow_style_list)


def _output_ports(*ports: str) -> list[str]:
    return _FlowStyleList(ports)


def backend_path(backend: str) -> str:
    """Return the explicit final backend node path for a standard backend kind."""
    if backend == "mujoco":
        return "../nodes/backends/sim/mujoco.py"
    if backend == "mock":
        return "../nodes/backends/mock.py"
    raise ValueError(f"Unknown standard backend {backend!r}")


def build_standard_dataflow(
    variant: StandardDataflowVariant,
) -> dict[str, Any]:
    """Build the shared eight-node graph for one standard variant."""
    implementations = variant.implementations
    return {
        "env": {"BIT_CONFIG": EXPERIMENT_CONFIG},
        "nodes": [
            {
                "id": "experiment",
                "path": implementations.experiment,
                "inputs": {"receipt": "controller/control_receipt"},
                "outputs": _output_ports("trial_control"),
            },
            {
                "id": "input_a",
                "path": implementations.input_a,
                "args": "A",
                "inputs": {"trial_control": "experiment/trial_control"},
                "outputs": _output_ports("participant_pose"),
            },
            {
                "id": "input_b",
                "path": implementations.input_b,
                "args": "B --alternate" if variant.alternate_b else "B",
                "inputs": {"trial_control": "experiment/trial_control"},
                "outputs": _output_ports("participant_pose"),
            },
            {
                "id": "align",
                "path": "../nodes/align.py",
                "inputs": {
                    "trial_control": "experiment/trial_control",
                    "participant_pose_a": "input_a/participant_pose",
                    "participant_pose_b": "input_b/participant_pose",
                },
                "outputs": _output_ports("aligned_input"),
            },
            {
                "id": "controller",
                "path": implementations.fusion,
                "inputs": {
                    "aligned_input": "align/aligned_input",
                    "body_result": "backend/body_result",
                    "record_receipt": {
                        "source": "recorder/record_receipt",
                        "queue_policy": "backpressure",
                    },
                },
                "outputs": _output_ports(
                    "control_receipt", "fusion_candidate", "body_request", "record"
                ),
            },
            {
                "id": "backend",
                "path": backend_path(variant.backend),
                "inputs": {"body_request": "controller/body_request"},
                "outputs": _output_ports("body_result", "body_state", "camera_frame"),
            },
            {
                "id": "recorder",
                "path": "../nodes/recorder.py",
                "inputs": {
                    "record": "controller/record",
                    "camera_frame": "backend/camera_frame",
                },
                "outputs": _output_ports("record_receipt"),
            },
            {
                "id": "monitor",
                "path": "../nodes/monitor.py",
                "inputs": {
                    "fusion_candidate": "controller/fusion_candidate",
                    "body_result": "backend/body_result",
                    "body_state": "backend/body_state",
                    "control_receipt": "controller/control_receipt",
                },
                "outputs": _output_ports(),
            },
        ],
    }


def render_standard_dataflow(descriptor: dict[str, Any]) -> str:
    """Render a standard dataflow using the published YAML formatting."""
    return yaml.dump(
        descriptor,
        Dumper=_StandardDataflowDumper,
        sort_keys=False,
        width=120,
    )


def generated_standard_dataflows() -> dict[str, str]:
    """Return the generated YAML text for every published standard variant."""
    return {
        filename: render_standard_dataflow(build_standard_dataflow(variant))
        for filename, variant in STANDARD_DATAFLOW_VARIANTS.items()
    }


def mismatched_standard_dataflows() -> list[Path]:
    """Return published paths whose bytes differ from the generated output."""
    mismatches = []
    for filename, generated in generated_standard_dataflows().items():
        path = DATAFLOW_DIR / filename
        if not path.is_file() or path.read_text(encoding="utf-8") != generated:
            mismatches.append(path)
    return mismatches


def write_standard_dataflows() -> list[Path]:
    """Write generated variants that are missing or stale."""
    written = []
    for filename, generated in generated_standard_dataflows().items():
        path = DATAFLOW_DIR / filename
        if not path.is_file() or path.read_text(encoding="utf-8") != generated:
            path.write_text(generated, encoding="utf-8")
            written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    """Generate or check the published standard dataflow YAML files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the checked-in files without rewriting them",
    )
    args = parser.parse_args(argv)

    if args.check:
        mismatches = mismatched_standard_dataflows()
        if mismatches:
            for path in mismatches:
                print(
                    f"{path.relative_to(ROOT)} does not match the generator output",
                    file=sys.stderr,
                )
            return 1
        print("standard dataflows match the generator output")
        return 0

    written = write_standard_dataflows()
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")
    if not written:
        print("standard dataflows are already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
