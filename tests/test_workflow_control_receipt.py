import importlib

import pytest

from body_integration_toolkit.workflow.control_receipt import (
    control_receipt_for,
    require_control_receipt,
)


def control(**overrides):
    payload = {
        "control_sequence": 7,
        "control_kind": "tick",
        "episode_id": "equal",
        "tick": 3,
    }
    payload.update(overrides)
    return payload


def test_control_receipt_generation_and_validation_roundtrip_tick_and_boundaries():
    tick_control = control()
    tick_receipt = control_receipt_for(tick_control, dataflow_id="flow")
    assert tick_receipt == {
        "message_type": "control_receipt",
        "schema_version": 1,
        "dataflow_id": "flow",
        "producer": "controller",
        "control_sequence": 7,
        "control_kind": "tick",
        "episode_id": "equal",
        "tick": 3,
        "accepted": True,
    }
    require_control_receipt(tick_receipt, tick_control, "flow")

    session_control = control(
        control_sequence=8,
        control_kind="session_end",
        episode_id="",
    )
    del session_control["tick"]
    session_receipt = control_receipt_for(session_control, dataflow_id="flow")
    assert session_receipt["episode_id"] == ""
    assert session_receipt["tick"] is None
    require_control_receipt(session_receipt, session_control, "flow")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("accepted", False),
        ("producer", "replacement-fusion"),
        ("control_sequence", 8),
        ("control_kind", "episode_end"),
        ("episode_id", "unequal"),
        ("tick", 4),
        ("tick", 3.0),
        ("control_sequence", 7.0),
    ],
)
def test_control_receipt_validation_rejects_mismatched_correlation(field, value):
    source = control()
    receipt = control_receipt_for(source, dataflow_id="flow")
    receipt[field] = value

    with pytest.raises(RuntimeError, match="Unexpected receipt"):
        require_control_receipt(receipt, source, "flow")


@pytest.mark.parametrize(
    "module_name",
    ["experiment", "replay_experiment"],
)
def test_experiment_nodes_use_the_shared_public_receipt_validation(module_name):
    pytest.importorskip("dora")
    module = importlib.import_module(f"nodes.{module_name}")

    assert module.require_control_receipt is require_control_receipt
