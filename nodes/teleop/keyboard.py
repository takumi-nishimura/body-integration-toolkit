"""Thin entry point for the one-stage keyboard teleoperator."""

import sys
from pathlib import Path

from dora import Node

from body_integration_toolkit.teleoperators.node_runtime import run_keyboard_node

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    run_keyboard_node(Node(), ROOT, sys.argv[1:])


if __name__ == "__main__":
    main()
