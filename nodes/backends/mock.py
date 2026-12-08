"""Mock backend node (``mock``) for tests and CI."""

from body_integration_toolkit.backends.server import run_backend_node

BACKEND_KIND = "mock"


def main() -> None:
    run_backend_node(BACKEND_KIND, node_file=__file__)


if __name__ == "__main__":
    main()
