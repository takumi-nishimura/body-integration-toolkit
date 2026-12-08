from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.geometry import multiply
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.scenario import Experiment, packets

ROOT = Path(__file__).resolve().parents[1]


def test_long_trial_does_not_allocate_one_recording_slot_per_tick(
    tmp_path, monkeypatch
):
    from body_integration_toolkit import runtime

    ex = Experiment.load(ROOT / "configs/experiments/dual_xarm7_demo.yaml")
    ex.config["ticks_per_episode"] = 10_000_000
    capacities = []

    def inspect_writer(_path, _manifest, *, queue_capacity, sealed_files):
        capacities.append(queue_capacity)
        raise InterruptedError("inspected before starting the long trial")

    monkeypatch.setattr(runtime, "SessionWriter", inspect_writer)
    with pytest.raises(InterruptedError, match="inspected"):
        runtime.run_session(ex, ex.episodes, (), tmp_path / "session")
    assert 256 <= capacities[0] <= 1024


def test_dual_xarm7_episode_targets_and_realized_motion(tmp_path):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.runtime import run_session

    ex = Experiment.load(ROOT / "configs/experiments/dual_xarm7_demo.yaml")
    session = tmp_path / "dual"
    summary = run_session(
        ex,
        ex.episodes,
        packets(ex, ex.episodes),
        session,
        backend="mujoco",
        assets=ROOT / "models/xarm7",
    )
    assert summary["rejected"] == 0
    manifest, records = read_session(session)
    assert manifest["camera_calibration"]["head_center"]["view"] == "virtual_midpoint"
    assert manifest["camera_calibration"]["head_left"]["housing"] == "zed_mini"
    for episode in ex.episodes:
        trial = [
            r
            for r in records
            if r["type"] == "tick" and r["episode_id"] == episode["id"]
        ]
        peak = trial[96]
        for arm in ex.arm_ids:
            active = arm in episode.get("active_targets", ex.arm_ids)
            weights = episode.get("target_weights", {}).get(arm, episode["weights"])
            movement = (
                sum(
                    w * np.asarray(ex.input_profiles[who]["translation_m"])
                    for who, w in weights.items()
                )
                * active
            )
            rotvec = (
                sum(
                    w * np.asarray(ex.input_profiles[who]["rotation_vector_rad"])
                    for who, w in weights.items()
                )
                * active
            )
            initial = trial[0]["targets"][arm]["observed"]["pose"]
            record = peak["targets"][arm]
            target = record["command"]["accepted_target"]
            np.testing.assert_allclose(
                np.asarray(target["position"]) - initial["position"],
                movement,
                atol=5e-4,
            )
            delta = multiply(
                Rotation.from_quat(target["quaternion_xyzw"]),
                Rotation.from_quat(initial["quaternion_xyzw"]).inv(),
            )
            np.testing.assert_allclose(delta.as_rotvec(), rotvec, atol=1e-3)
            assert len(record["after"]["joint_positions"]) == 7
            if active:
                observed = (
                    np.asarray(record["after"]["pose"]["position"])
                    - initial["position"]
                )
                assert np.dot(observed, movement) > np.dot(movement, movement) * 0.25
        if episode.get("weight_changes"):
            for arm in ex.arm_ids:
                before, after = [
                    trial[t]["targets"][arm]["command"]["accepted_target"]["position"]
                    for t in (99, 100)
                ]
                np.testing.assert_allclose(before, after, atol=1e-5)
