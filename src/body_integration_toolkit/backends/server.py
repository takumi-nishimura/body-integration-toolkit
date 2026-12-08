"""Shared dora loop for backend nodes: body_request in; results, state and frames out."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from ..bodies.configuration import read_yaml
from ..transport import arrow_packet, decode_arrow_packet, encode_png
from ..workflow.body_server import (
    BODY_REQUEST_MESSAGE,
    BODY_RESULT_MESSAGE,
    BODY_STATE_MESSAGE,
    CAMERA_FRAME_MESSAGE,
    BodyExchange,
    WorkflowBodyServer,
    require_body_request_id,
)
from ..workflow.messages import require_envelope
from .base import raise_or_note_cleanup

PROJECT_ROOT_ENV = "BIT_ROOT"
CONFIG_ENV = "BIT_CONFIG"
BACKEND_OPTIONS_ENV = "BIT_BACKEND_OPTIONS"
_STOP_EVENTS = frozenset({"STOP", "ERROR", "INPUT_CLOSED"})

Output = tuple[str, dict[str, Any], str | None]


class DoraNodeLike(Protocol):
    def next(self) -> Any: ...
    def send_output(self, output_id: str, data: Any) -> Any: ...


def _is_project_root(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "configs").is_dir()


def find_project_root(start: Path | str | None = None) -> Path:
    """Find the checkout holding ``configs/`` and ``models/`` for a node.

    ``BIT_ROOT`` wins when set. Otherwise the search walks up from ``start``
    (a node file or directory), then from this module, so node depth inside
    ``nodes/`` never matters.
    """
    if override := os.environ.get(PROJECT_ROOT_ENV):
        root = Path(override).expanduser().resolve()
        if not _is_project_root(root):
            raise FileNotFoundError(f"{PROJECT_ROOT_ENV}={root} is not a project root")
        return root
    candidates = [Path(start).resolve()] if start is not None else []
    candidates.append(Path(__file__).resolve())
    for candidate in candidates:
        for directory in (candidate, *candidate.parents):
            if _is_project_root(directory):
                return directory
    raise FileNotFoundError("Cannot locate the body-integration-toolkit project root")


def load_backend_options(root: Path) -> dict[str, Any] | None:
    """Read optional backend settings named by ``BIT_BACKEND_OPTIONS``."""
    name = os.environ.get(BACKEND_OPTIONS_ENV)
    return read_yaml(root / name) if name else None


def _correlation(request: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: request[key]
        for key in ("control_sequence", "episode_id", "tick")
        if key in request and request[key] is not None
    }


class BackendNodeSession:
    """Translate Dora body RPCs, which require a positive request ID.

    Arm and hand commands, advance, and capture also require episode/tick
    correlation. Observation and lifecycle RPCs can run outside a tick.
    """

    def __init__(
        self,
        server: WorkflowBodyServer,
        *,
        dataflow_id: str,
        controller_producer: str = "controller",
        backend_producer: str = "backend",
    ) -> None:
        self.server = server
        self.dataflow_id = dataflow_id
        self.controller_producer = controller_producer
        self.backend_producer = backend_producer
        self.camera_sequence = 0

    def _envelope(self, message_type: str, request: Mapping[str, Any]) -> dict:
        return {
            "message_type": message_type,
            "schema_version": 1,
            "dataflow_id": self.dataflow_id,
            "producer": self.backend_producer,
            "request_id": request["request_id"],
        }

    def handle(self, payload: dict[str, Any]) -> tuple[list[Output], bool]:
        """Return outputs and whether a successful disconnect ends the node."""
        request = require_envelope(payload, BODY_REQUEST_MESSAGE, self.dataflow_id)
        if request.get("producer") != self.controller_producer:
            raise ValueError("body request producer mismatch")
        # A request without an ID cannot receive a correlated error reply.
        require_body_request_id(request)
        exchange = self.server.handle(request, require_tick_correlation=True)
        return self._outputs(request, exchange), bool(
            request.get("operation") == "disconnect" and exchange.response.get("ok")
        )

    def _outputs(
        self, request: Mapping[str, Any], exchange: BodyExchange
    ) -> list[Output]:
        correlation = _correlation(request)
        outputs: list[Output] = []
        for camera, image in exchange.camera_images.items():
            frame = {
                **self._envelope(CAMERA_FRAME_MESSAGE, request),
                "camera_sequence": self.camera_sequence,
                **correlation,
                **exchange.camera_refs[camera],
                "png": encode_png(image),
            }
            outputs.append(("camera_frame", frame, "png"))
            self.camera_sequence += 1
        result = {
            **self._envelope(BODY_RESULT_MESSAGE, request),
            **correlation,
            **exchange.response,
        }
        outputs.append(("body_result", result, None))
        if exchange.states is not None or exchange.hand_states is not None:
            state = {
                **self._envelope(BODY_STATE_MESSAGE, request),
                **correlation,
                "states": exchange.states or {},
                "hand_states": exchange.hand_states or {},
                "lifecycle_state": exchange.response["lifecycle_state"],
            }
            outputs.append(("body_state", state, None))
        return outputs


def serve_backend(node: DoraNodeLike, session: BackendNodeSession) -> None:
    """Serve body requests until dora stops the node or a disconnect succeeds."""
    while True:
        event = node.next()
        if event is None or event["type"] in _STOP_EVENTS:
            return
        if event["type"] != "INPUT" or event["id"] != "body_request":
            continue
        outputs, finished = session.handle(decode_arrow_packet(event["value"]))
        for output_id, payload, binary_key in outputs:
            node.send_output(output_id, arrow_packet(payload, binary_key=binary_key))
        if finished:
            return


def isolate_script_directory(script: Path | str) -> None:
    """Drop a node script's own directory from ``sys.path``.

    Python puts a script's directory first on ``sys.path``. For
    ``nodes/backends/sim/mujoco.py`` or ``nodes/backends/real/xarm.py`` the
    entry file would then shadow the real ``mujoco`` or ``xarm`` package.
    """
    directory = Path(script).resolve().parent
    sys.path[:] = [
        entry for entry in sys.path if Path(entry or ".").resolve() != directory
    ]


def run_backend_node(
    backend_kind: str,
    *,
    controller_producer: str = "controller",
    backend_producer: str = "backend",
    node_file: Path | str | None = None,
) -> None:
    """Run one dora backend node for ``backend_kind`` from ``BIT_CONFIG``.

    ``node_file`` is the entry script; it anchors the project-root search and
    is removed from the import path so its name cannot shadow a package.
    """
    if node_file is not None:
        isolate_script_directory(node_file)
    from dora import Node

    from ..scenario import Experiment
    from .registry import open_backend

    project = find_project_root(node_file)
    experiment = Experiment.load(project / os.environ[CONFIG_ENV])
    node = Node()
    backend = open_backend(
        experiment,
        backend_kind,
        project / "models",
        clock_id=experiment.session_clock_id,
        clock_epoch=0,
        options=load_backend_options(project),
    )
    server = WorkflowBodyServer(
        backend,
        episode_ids=(episode["id"] for episode in experiment.episodes),
        target_ids=experiment.arm_ids,
    )
    primary: BaseException | None = None
    try:
        serve_backend(
            node,
            BackendNodeSession(
                server,
                dataflow_id=str(node.dataflow_id()),
                controller_producer=controller_producer,
                backend_producer=backend_producer,
            ),
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            server.close()
        except BaseException as exc:  # noqa: BLE001 - report both failures.
            raise_or_note_cleanup([("close", exc)], primary)
