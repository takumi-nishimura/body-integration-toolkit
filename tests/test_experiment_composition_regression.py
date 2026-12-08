import hashlib
import json
from pathlib import Path

import pytest

from body_integration_toolkit.configuration import load_experiment_config, read_yaml
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs" / "experiments"

CANONICAL_EXPERIMENT_SHA256 = {
    "dual_xarm7_demo": "ff4271ffec9d0988a6fc5962677ff9703ff414706f83948b9f1dcf532715136d",
    "keyboard_dual": "5839a2ce7b3d5808eb4eacd8e34f6d95cd23e72761fd3311228c4ea7334ccb5f",
    "keyboard_synthetic": "dc7ff31880397abc1db78063a692d695e442be6e968e51916c66b005d249d1f1",
    "minimal": "103dab79425855f77e60fccad86dc4354ebbc236072c900464357644c6745284",
    "participant_dual": "89695f7afb87f8e593a3bbd209aa99181ab609ee7a9a7442020ed444f56ee5fd",
    "participant_dual_acceptance": "1e88f12fea5adee15a3c36ef550d208d4271ffead1efe22f1b1d1263094b4b3d",
    "timed_frames": "49991f7de991fd0d038521cadcb22360bec19e1e59fcbf7dcd587560f369b1c3",
    "tracking_recovery": "cb3f196629c191c08f8cb19f8d824a96798364e532ea7c46e4f495e3e98e0f8f",
}

LOCAL_CONTROL = "previous_target_10ms"
PARTICIPANT_CONTROL = "participant_previous_target_10ms"
LOCAL_CONTROL_EXPERIMENTS = (
    "dual_xarm7_demo",
    "keyboard_dual",
    "keyboard_synthetic",
    "minimal",
    "timed_frames",
    "tracking_recovery",
)


def _canonical_digest(value: dict) -> str:
    encoded = json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize("name,expected", CANONICAL_EXPERIMENT_SHA256.items())
def test_experiment_configuration_expansion_matches_the_canonical_schema(
    name, expected
):
    assert (
        _canonical_digest(load_experiment_config(EXPERIMENTS / f"{name}.yaml"))
        == expected
    )


@pytest.mark.parametrize("name", CANONICAL_EXPERIMENT_SHA256)
def test_experiment_configuration_expansion_preserves_canonical_key_order(name):
    expanded = load_experiment_config(EXPERIMENTS / f"{name}.yaml")
    expected_top_level = ["id", "body", "period_ns"]
    if "capture_every_ticks" in expanded:
        expected_top_level.append("capture_every_ticks")
    if "ticks_per_episode" in expanded:
        expected_top_level.append("ticks_per_episode")
    if "clocks" in expanded:
        expected_top_level.append("clocks")
    if "frames" in expanded:
        expected_top_level.append("frames")
    expected_top_level.extend(["controller", "participants", "episodes"])
    assert list(expanded) == expected_top_level
    assert list(expanded["controller"]) == [
        "type",
        "mode",
        "max_age_ns",
        "max_interval_ns",
        "max_rotation_rad",
        "max_step_m",
    ]


@pytest.mark.parametrize(
    "name,condition",
    [
        *((name, LOCAL_CONTROL) for name in LOCAL_CONTROL_EXPERIMENTS),
        ("participant_dual", PARTICIPANT_CONTROL),
    ],
)
def test_control_conditions_are_explicitly_selected(name, condition):
    raw = read_yaml(EXPERIMENTS / f"{name}.yaml")
    assert raw["control_condition"] == condition
    assert "period_ns" not in raw
    assert "control" not in raw


def test_100hz_control_conditions_scale_period_limits_without_loosening_speed_caps():
    compositions = read_yaml(EXPERIMENTS / "experiment_compositions.yaml")
    conditions = compositions["control_conditions"]

    normal = conditions["previous_target_10ms"]
    participant = conditions["participant_previous_target_10ms"]
    assert normal["period_ns"] == participant["period_ns"] == 10_000_000
    assert normal["control"]["max_step_m"] == pytest.approx(0.4 * 0.010)
    assert normal["control"]["max_rotation_rad"] == pytest.approx(10.0 * 0.010)
    assert participant["control"]["max_step_m"] == pytest.approx(0.2 * 0.010)
    assert participant["control"]["max_rotation_rad"] == pytest.approx(5.0 * 0.010)
    assert (normal["control"]["max_age_ns"], normal["control"]["max_interval_ns"]) == (
        20_000_000,
        30_000_000,
    )

    assert conditions["previous_target_20ms"] == {
        "period_ns": 20_000_000,
        "control": {
            "mode": "previous_target",
            "max_age_ns": 40_000_000,
            "max_interval_ns": 60_000_000,
            "max_rotation_rad": 0.2,
            "max_step_m": 0.008,
        },
    }
    assert conditions["participant_previous_target_40ms"]["period_ns"] == 40_000_000


def test_repeated_inputs_use_named_profiles_while_unique_inputs_stay_local():
    keyboard_dual = read_yaml(EXPERIMENTS / "keyboard_dual.yaml")
    keyboard_synthetic = read_yaml(EXPERIMENTS / "keyboard_synthetic.yaml")
    minimal = read_yaml(EXPERIMENTS / "minimal.yaml")
    tracking = read_yaml(EXPERIMENTS / "tracking_recovery.yaml")
    participant = read_yaml(EXPERIMENTS / "participant_dual.yaml")
    dual_demo = read_yaml(EXPERIMENTS / "dual_xarm7_demo.yaml")

    assert keyboard_dual["participants"]["A"] == {
        "input_profile": "keyboard_teleoperator"
    }
    assert keyboard_synthetic["participants"]["A"] == {
        "input_profile": "keyboard_teleoperator"
    }
    assert keyboard_synthetic["participants"]["B"]["source"]["type"] == "scripted"
    assert (
        minimal["participants"]
        == tracking["participants"]
        == {
            "A": {"input_profile": "tracking_probe_x"},
            "B": {"input_profile": "tracking_probe_z"},
        }
    )
    assert participant["participants"] == {
        "A": {"input_profile": "dual_participant_a"},
        "B": {"input_profile": "dual_participant_b"},
    }
    assert all(
        "input_profile" not in profile for profile in dual_demo["participants"].values()
    )

    assert (
        load_experiment_config(EXPERIMENTS / "minimal.yaml")["participants"]
        == load_experiment_config(EXPERIMENTS / "tracking_recovery.yaml")[
            "participants"
        ]
    )
    assert (
        load_experiment_config(EXPERIMENTS / "keyboard_dual.yaml")["participants"]["A"]
        == load_experiment_config(EXPERIMENTS / "keyboard_synthetic.yaml")[
            "participants"
        ]["A"]
    )


def test_participant_acceptance_is_a_finite_variant_with_separate_stop_conditions():
    manual = read_yaml(EXPERIMENTS / "participant_dual.yaml")
    acceptance = read_yaml(EXPERIMENTS / "participant_dual_acceptance.yaml")

    assert "ticks_per_episode" not in manual
    assert "finite_length" not in manual
    assert acceptance == {
        "id": "participant_dual_acceptance",
        "finite_variant_of": "participant_dual.yaml",
        "finite_length": "participant_acceptance",
    }

    expanded_manual = load_experiment_config(EXPERIMENTS / "participant_dual.yaml")
    expanded_acceptance = load_experiment_config(
        EXPERIMENTS / "participant_dual_acceptance.yaml"
    )
    assert "ticks_per_episode" not in expanded_manual
    assert expanded_acceptance["ticks_per_episode"] == 120
    assert expanded_acceptance == {
        **expanded_manual,
        "id": "participant_dual_acceptance",
        "ticks_per_episode": 120,
    }


def test_experiment_stores_the_expanded_configuration():
    experiment = Experiment.load(EXPERIMENTS / "participant_dual_acceptance.yaml")

    assert experiment.config == load_experiment_config(
        EXPERIMENTS / "participant_dual_acceptance.yaml"
    )
    assert "finite_variant_of" not in experiment.config
    assert "finite_length" not in experiment.config
    assert "control_condition" not in experiment.config
    assert all(
        "input_profile" not in profile
        for profile in experiment.config["participants"].values()
    )
