"""Thin entry point for participant-side mocap target extraction."""

import os
import sys
from pathlib import Path

from dora import Node

from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.teleoperators.node_runtime import run_mocap_node

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    if len(sys.argv) != 2:
        raise ValueError("Usage: teleop/mocap.py PARTICIPANT")
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    run_mocap_node(Node(), ex, sys.argv[1])


if __name__ == "__main__":
    main()
