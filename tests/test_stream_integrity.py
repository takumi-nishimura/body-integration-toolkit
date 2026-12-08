import json
from pathlib import Path

import pytest

from body_integration_toolkit.recording import SessionError, read_session
from body_integration_toolkit.scenario import Experiment, packets

CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/minimal.yaml"


def test_missing_tick_invalidates_session_and_preserves_prefix(tmp_path):
    from body_integration_toolkit.runtime import run_session

    ex = Experiment.load(CONFIG)
    trials = ex.select("solo")
    source = (packet for packet in packets(ex, trials) if packet.get("tick") != 7)
    directory = tmp_path / "interrupted"
    with pytest.raises(SessionError, match="out-of-order"):
        run_session(ex, trials, source, directory)
    assert json.loads((directory / "status.json").read_text())["status"] == "invalid"
    with pytest.raises(SessionError):
        read_session(directory)


def test_joint_order_is_checked_against_the_selected_backend(tmp_path):
    from body_integration_toolkit.runtime import open_backend

    ex = Experiment.load(CONFIG)
    ex.body.models["xarm7"]["joint_names"].reverse()
    with pytest.raises(ValueError, match="joint order"):
        open_backend(ex, "mujoco", tmp_path)


def test_live_overlay_describes_weights_and_input_at_displayed_tick():
    from body_integration_toolkit.runtime import viewer_status

    record = {
        "episode_id": "unequal",
        "tick": 7,
        "time_ns": 140_000_000,
        "targets": {
            "left_arm": {
                "decision": {
                    "status": "CANDIDATE",
                    "weights": {"A": 0.75},
                    "inputs": {"A": {"delta_position_m": [0.002, 0, 0]}},
                }
            }
        },
    }
    text = viewer_status(record)
    assert "unequal" in text and "tick 7" in text and "left_arm" in text
    assert "w=0.75" in text and "+2.00" in text
