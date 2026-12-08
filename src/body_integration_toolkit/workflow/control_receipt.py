"""Shared construction and validation of experiment pacing receipts."""

from __future__ import annotations

from typing import Any

from .messages import require_envelope

CONTROL_RECEIPT_MESSAGE = "control_receipt"
CONTROL_RECEIPT_PRODUCER = "controller"


def control_receipt_for(control: dict[str, Any], *, dataflow_id: str) -> dict[str, Any]:
    """Build the success receipt for one fully processed trial control."""
    return {
        "message_type": CONTROL_RECEIPT_MESSAGE,
        "schema_version": 1,
        "dataflow_id": dataflow_id,
        "producer": CONTROL_RECEIPT_PRODUCER,
        "control_sequence": control["control_sequence"],
        "control_kind": control.get("control_kind"),
        "episode_id": control.get("episode_id", ""),
        "tick": control.get("tick"),
        "accepted": True,
    }


def require_control_receipt(
    receipt: dict[str, Any], control: dict[str, Any], dataflow_id: str
) -> None:
    """Require a receipt to accept exactly the control that paced the experiment."""
    require_envelope(receipt, CONTROL_RECEIPT_MESSAGE, dataflow_id)
    if (
        receipt.get("accepted") is not True
        or receipt.get("producer") != CONTROL_RECEIPT_PRODUCER
        or any(
            receipt.get(key) != control.get(key)
            for key in ("control_sequence", "control_kind", "episode_id", "tick")
        )
    ):
        raise RuntimeError(
            f"Unexpected receipt for control {control['control_sequence']}: {receipt}"
        )
