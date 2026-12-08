"""Real xArm SDK backend node (``real/xarm``).

Hardware is contacted only after an explicit connect request with per-arm
connection settings from ``BIT_BACKEND_OPTIONS``.
"""

from body_integration_toolkit.backends.server import run_backend_node

BACKEND_KIND = "real/xarm"


def main() -> None:
    run_backend_node(BACKEND_KIND, node_file=__file__)


if __name__ == "__main__":
    main()
