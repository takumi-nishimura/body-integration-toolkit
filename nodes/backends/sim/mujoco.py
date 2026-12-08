"""MuJoCo simulator backend node (``sim/mujoco``)."""

from body_integration_toolkit.backends.server import run_backend_node

BACKEND_KIND = "sim/mujoco"


def main() -> None:
    run_backend_node(BACKEND_KIND, node_file=__file__)


if __name__ == "__main__":
    main()
