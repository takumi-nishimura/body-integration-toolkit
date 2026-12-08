from pathlib import Path

import pytest

from body_integration_toolkit.scenario import Experiment

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/experiments/keyboard_synthetic.yaml"
)


def test_idle_experiment_blocks_for_start_and_detects_lost_keyboard():
    pytest.importorskip("dora")
    from nodes import experiment

    waits = []

    class Node:
        def next(self, timeout=None):
            waits.append(timeout)
            assert len(waits) == 1, "experiment ignored the lost input"
            return {"type": "INPUT_CLOSED", "id": "trial_request"}

    ex = Experiment.load(CONFIG)
    with pytest.raises(RuntimeError, match="trial_request"):
        experiment._run_interactive(ex, ex.episodes, Node(), "local", 1.0)
    assert waits == [None]
