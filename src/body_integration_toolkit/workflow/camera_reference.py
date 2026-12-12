"""Shared camera reference checks for body RPC and session recording."""

from typing import Any

from ..transport import is_field_dict
from .messages import WorkflowMessageError, same_scalar


def valid_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def valid_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not value.startswith("/")
        and ".." not in value.split("/")
    )


def validate_camera_reference(
    camera: str,
    ref: object,
    *,
    capture_id: str,
    time_ns: object,
    decision_ns: object,
) -> dict[str, Any]:
    """Validate one image against its originating tick before using its metadata."""
    if not isinstance(camera, str) or not camera or not is_field_dict(ref):
        raise WorkflowMessageError("capture response contains an invalid camera entry")
    expected = {
        "camera_id": camera,
        "capture_id": capture_id,
        "frame_id": f"{capture_id}/{camera}",
        "source_time_ns": time_ns,
        "available_time_ns": decision_ns,
        "encoding": "rgb8",
    }
    for key, value in expected.items():
        if not same_scalar(ref.get(key), value):
            raise WorkflowMessageError(
                f"capture reference {key} mismatch for {camera}: expected {value!r}, received {ref.get(key)!r}"
            )
    if type(time_ns) is not int or type(decision_ns) is not int:
        raise WorkflowMessageError("camera reference needs integer tick timestamps")
    if not isinstance(ref.get("clock_id"), str) or not ref["clock_id"]:
        raise WorkflowMessageError("camera reference needs a clock")
    if not valid_path(ref.get("path")):
        raise WorkflowMessageError(f"capture reference path is invalid for {camera}")
    for key in ("width", "height"):
        size = ref.get(key)
        if type(size) is not int or size < 1:
            raise WorkflowMessageError(
                f"capture reference {key} is invalid for {camera}"
            )
    if not valid_digest(ref.get("rgb_sha256")):
        raise WorkflowMessageError(f"capture reference digest is invalid for {camera}")
    return ref
