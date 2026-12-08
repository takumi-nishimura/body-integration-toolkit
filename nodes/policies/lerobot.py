"""Thin entry point for the participant-side LeRobot policy."""

import os
import sys
from pathlib import Path

from dora import Node

from body_integration_toolkit.policies.node_runtime import run_lerobot_node
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    if len(sys.argv) != 2:
        raise ValueError("Usage: policies/lerobot.py PARTICIPANT")
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    run_lerobot_node(Node(), ex, sys.argv[1])


if __name__ == "__main__":
    main()
