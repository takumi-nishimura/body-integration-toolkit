"""Headless checks for the single-arm exploration example."""

import json
from importlib import import_module

import numpy as np
import pytest

pytest.importorskip("mujoco")
task = import_module("examples.single_arm")


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_reach_blends_observed_feedback_and_settles(weight):
    rows = task.run("reach", weight)
    assert task.summarize(rows)["success"]
    assert len(rows) >= 15
    np.testing.assert_allclose(rows[0]["delta_m"], 0)
    fast = np.array([r["fast_m_s"] for r in rows[1:]])
    damped = np.array([r["damped_m_s"] for r in rows[1:]])
    assert np.max(np.linalg.norm(fast - damped, axis=1)) > 0.05
    np.testing.assert_allclose(
        [r["delta_m"] for r in rows[1:]],
        (weight * fast + (1 - weight) * damped) * task.DT,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [r["after_m"] for r in rows[:-1]], [r["before_m"] for r in rows[1:]]
    )
    assert all(np.linalg.norm(task.REACH - r["after_m"]) < 0.002 for r in rows[-15:])
    json.dumps(rows, allow_nan=False)


def test_pick_place_requires_transport_and_stationary_release():
    rows = task.run("pick-place")
    result = task.summarize(rows)
    assert result["success"]
    assert result["lift_mm"] > 50
    assert result["error_mm"] < 10
    assert rows[-1]["contacts"] == ["table"]
    assert np.linalg.norm(task.PICK - rows[-1]["cube_m"]) > 0.15
    # An accurate final pose cannot rescue a dropped or still-held object.
    carry = next(row for row in rows if row["phase"] == "transfer")
    contacts = carry["contacts"]
    carry["contacts"] = []
    assert not task.summarize(rows)["success"]
    carry["contacts"] = contacts
    rows[-1]["contacts"] = contacts
    assert not task.summarize(rows)["success"]


@pytest.mark.parametrize("weight", [-0.01, 1.01, float("nan")])
def test_invalid_blend_is_rejected_before_simulation(weight):
    with pytest.raises(ValueError, match="weight"):
        task.run("reach", weight)
