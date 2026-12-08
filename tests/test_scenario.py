from pathlib import Path

import numpy as np
import pytest

from body_integration_toolkit.scenario import (
    Experiment,
    frames,
    packets,
    pose_from_input,
)

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/experiments/dual_xarm7_demo.yaml"
)


def test_single_operator_and_per_target_weights_use_same_source_contract():
    ex = Experiment.load(CONFIG)
    (solo,) = (e for e in ex.episodes if e["id"] == "left_only")
    f = list(frames(ex, solo))[45]
    assert set(f["samples"]["left_arm"]) == {"A"}
    assert f["samples"]["left_arm"]["A"]["pose"]["position"][0] > 0
    assert list(f["samples"]["right_arm"]["A"]["pose"]["position"]) == [0, 0, 0]
    (unequal,) = (e for e in ex.episodes if e["id"] == "unequal")
    f = next(frames(ex, unequal))
    assert f["weights"]["left_arm"]["A"] == 0.75
    assert f["weights"]["right_arm"]["A"] == 0.25


def test_weights_switch_during_a_real_stationary_interval():
    ex = Experiment.load(CONFIG)
    sequence = list(frames(ex, ex.episodes[-1]))
    prev, new = sequence[99:101]
    assert prev["weights"] != new["weights"]
    for target, samples in new["samples"].items():
        for who, sample in samples.items():
            assert sample["pose"] == prev["samples"][target][who]["pose"]
            assert (
                sample["session_time_ns"]
                > prev["samples"][target][who]["session_time_ns"]
            )


def test_finite_reference_keeps_its_duration_and_holds_its_endpoint():
    ex = Experiment.load(CONFIG)
    ex.input_profiles["A"]["trajectory_ticks"] = 5
    ex.validate()
    frames_a = list(frames(ex, ex.episodes[0], start_ns=ex.config["period_ns"]))
    samples = [frame["samples"]["left_arm"]["A"] for frame in frames_a]
    np.testing.assert_allclose(
        samples[2]["pose"]["position"], ex.input_profiles["A"]["translation_m"]
    )
    assert all(s["pose"] == samples[0]["pose"] for s in samples[4:])
    assert [s["sequence"] for s in samples] == list(range(1, len(samples) + 1))


def test_keyboard_and_synthetic_profiles_validate_independently():
    ex = Experiment.load(CONFIG.with_name("keyboard_dual.yaml"))
    ex.config["participants"]["reference"] = {
        "source": {
            "type": "scripted",
            "translation_m": [0, 0.01, 0],
            "rotation_vector_rad": [0, 0, 0],
            "trajectory_ticks": 8,
        }
    }
    ex.episodes[0]["weights"]["reference"] = 1
    ex.validate()
    assert ex.input_source == "mixed"
    with pytest.raises(ValueError, match="keyboard"):
        next(packets(ex, ex.episodes))
    ex.input_profiles["reference"]["trajectory_ticks"] = 2
    with pytest.raises(ValueError, match="at least three"):
        ex.validate()
    del ex.input_profiles["reference"]["trajectory_ticks"]
    with pytest.raises(ValueError, match="trajectory_ticks"):
        ex.validate()


def test_independent_keyboard_participants_are_valid_in_separate_nodes():
    ex = Experiment.load(CONFIG.with_name("keyboard_dual.yaml"))
    ex.config["participants"]["other"] = {"teleoperator": {"type": "keyboard"}}
    ex.episodes[0]["weights"]["other"] = 1
    ex.validate()
    assert ex.input_source == "keyboard"


def test_identity_mapping_preserves_target_point():
    pose = pose_from_input(
        {"translation_m": [0.1, 0, 0], "rotation_vector_rad": [0, 0, 0.2]}, 1
    )
    np.testing.assert_allclose(pose.position, [0.1, 0, 0])


def test_unity_forward_yaws_right_after_basis_change_and_retarget():
    from scipy.spatial.transform import Rotation

    from body_integration_toolkit.scenario import retarget

    raw = {
        "left_arm": {
            "HMD": {
                "pose": {
                    "position": [0, 0, 1],
                    "quaternion_xyzw": Rotation.from_euler("y", 90, degrees=True)
                    .as_quat()
                    .tolist(),
                }
            }
        }
    }
    profiles = {"HMD": {"basis": "unity", "motion_scale": 2.0}}
    mapped = retarget(raw, profiles)["left_arm"]["HMD"]["pose"]
    np.testing.assert_allclose(mapped["position"], [2, 0, 0])
    forward = Rotation.from_quat(mapped["quaternion_xyzw"]).apply([1, 0, 0])
    np.testing.assert_allclose(forward, [0, -1, 0], atol=1e-12)
