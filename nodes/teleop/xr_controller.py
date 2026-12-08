"""Thin entry point for the XR controller teleoperator."""

import os
import sys
from pathlib import Path

from dora import Node

from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.teleoperators.node_runtime import run_xr_controller_node

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    if len(sys.argv) != 2:
        raise ValueError("Usage: teleop/xr_controller.py PARTICIPANT")
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    run_xr_controller_node(Node(), ex, sys.argv[1])


if __name__ == "__main__":
    main()
