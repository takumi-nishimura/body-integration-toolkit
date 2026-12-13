"""Headless checks for the single-arm exploration example."""

import json
import sys
from contextlib import ExitStack, nullcontext
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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


@pytest.mark.parametrize(
    "active,idle", [("left_arm", "right_arm"), ("right_arm", "left_arm")]
)
def test_pick_place_requires_transport_and_stationary_release(active, idle):
    body = task.load_body(task.ROOT / "configs/bodies/dual_xarm7.yaml")
    resting = next(a for a in body.arms if a.id == idle)

    def check(model, data, row):
        indices = task.XArmIndices.bind(model, idle)
        np.testing.assert_array_equal(
            data.ctrl[indices.actuators], resting.initial_joints
        )
        assert data.actuator(f"{idle}/gripper/fingers_actuator").ctrl.item() == 0
        assert row["active_arm"] == active
        assert row["idle_drift_m"] < 1e-6
        assert model.ncam == 3
        assert all(model.geom("block").id in c.geom for c in data.contact)

    rows = task.run("pick-place", active=active, on_frame=check)
    result = task.summarize(rows)
    assert result["success"]
    assert result["lift_mm"] > 50
    assert result["error_mm"] < 10
    assert rows[-1]["contacts"] == ["table"]
    assert np.linalg.norm(np.subtract(rows[0]["cube_m"], rows[-1]["cube_m"])) > 0.15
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


def test_cli_rejects_invalid_weight_before_creating_outputs(
    tmp_path, monkeypatch, capsys
):
    output = tmp_path / "new" / "trace.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["single_arm.py", "reach", "--fast-weight", "nan", "--trace", str(output)],
    )

    with pytest.raises(SystemExit) as exc:
        task.main()

    assert exc.value.code == 2
    assert "--fast-weight" in capsys.readouterr().err
    assert not output.parent.exists()


def test_video_passes_relative_filename_to_ffmpeg_as_local_path(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.chdir(tmp_path)
    renderer = Mock()
    renderer.render.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(task.mj, "Renderer", Mock(return_value=nullcontext(renderer)))
    process = SimpleNamespace(stdin=BytesIO(), returncode=0)
    popen = Mock(return_value=nullcontext(process))
    monkeypatch.setattr(task.subprocess, "Popen", popen)
    path = Path("trial:release.mp4")
    row = {
        "tick": 0,
        "active_arm": "left_arm",
        "phase": "reach",
        "weights": {"fast": 0.5, "damped": 0.5},
        "fast_m_s": [0, 0, 0],
        "damped_m_s": [0, 0, 0],
        "delta_m": [0, 0, 0],
    }

    with ExitStack() as stack:
        write = task.video_frame_writer(path, stack)
        write(None, SimpleNamespace(time=0.01), row)

    assert popen.call_args.args[0][-1] == str(tmp_path / path)
    assert process.stdin.tell() == 480 * 640 * 3


def test_right_reach_and_idle_drift_check():
    rows = task.run(active="right_arm")
    assert task.summarize(rows)["success"]
    assert rows[-1]["after_m"][1] == pytest.approx(-task.REACH[1], abs=0.002)
    rows[1]["idle_drift_m"] = 0.002
    assert not task.summarize(rows)["success"]
