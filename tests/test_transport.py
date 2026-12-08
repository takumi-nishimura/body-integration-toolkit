"""Structural and wire-contract checks for the shared transport codecs."""

import ast
from pathlib import Path

import numpy as np

from body_integration_toolkit.transport import (
    arrow_packet,
    decode_arrow_packet,
    decode_png,
    encode_png,
    rgb_sha256,
)

ROOT = Path(__file__).resolve().parents[1]


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def test_png_roundtrip_preserves_the_exact_rgb_pixels():
    y, x = np.indices((5, 7))
    rgb = np.stack((x * 17, y * 31, x + y), axis=-1).astype(np.uint8)

    decoded = decode_png(encode_png(rgb))

    np.testing.assert_array_equal(decoded, rgb)
    assert rgb_sha256(decoded) == rgb_sha256(rgb)


def test_arrow_envelope_roundtrip_preserves_json_fields_and_binary_payload():
    payload = {
        "message_type": "test_frame",
        "schema_version": 1,
        "dataflow_id": "flow",
        "values": [1, 2, 3],
        "nested": {"enabled": True, "label": "body"},
        "png": b"\x89PNG\r\n\x1a\n\x00\xff",
    }

    decoded = decode_arrow_packet(
        arrow_packet(payload, binary_key="png"), binary_key="png"
    )

    assert decoded == payload


def test_shared_transport_has_no_import_time_gui_or_backend_dependency():
    imports = _top_level_imports(ROOT / "src/body_integration_toolkit/transport.py")

    assert (
        not {
            "glfw",
            "mujoco",
            "tkinter",
            "PIL",
            "body_integration_toolkit.teleoperators.participant_window",
            "body_integration_toolkit.participant_session",
        }
        & imports
    )


def test_backend_server_uses_shared_codecs_instead_of_participant_session():
    imports = _top_level_imports(
        ROOT / "src/body_integration_toolkit/backends/server.py"
    )

    assert "transport" in imports
    assert "body_integration_toolkit.participant_session" not in imports
