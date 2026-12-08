"""Standard weighted-fusion controller node for the replaceable dora workflow."""

from pathlib import Path

from body_integration_toolkit.controllers.runner import run_controller_node

ROOT = Path(__file__).resolve().parents[2]
CONTROLLER_TYPE = "weighted_fusion"


def main() -> None:
    run_controller_node(CONTROLLER_TYPE, root=ROOT)


if __name__ == "__main__":
    main()
