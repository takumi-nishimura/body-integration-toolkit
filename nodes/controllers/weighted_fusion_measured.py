"""Weighted-fusion controller node selecting the measured-pose reference mode."""

from pathlib import Path

from body_integration_toolkit.controllers.runner import run_controller_node

ROOT = Path(__file__).resolve().parents[2]
CONTROLLER_TYPE = "weighted_fusion"
MODE = "measured_pose"


def main() -> None:
    run_controller_node(CONTROLLER_TYPE, mode_override=MODE, root=ROOT)


if __name__ == "__main__":
    main()
