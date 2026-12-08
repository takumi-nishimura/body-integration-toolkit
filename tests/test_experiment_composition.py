from pathlib import Path

import pytest
import yaml

from body_integration_toolkit.configuration import (
    expand_experiment_config,
    load_experiment_config,
)


def _write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _write_compositions(path: Path) -> None:
    _write_yaml(
        path / "experiment_compositions.yaml",
        {
            "control_conditions": {
                "explicit_control": {
                    "period_ns": 20,
                    "control": {
                        "mode": "previous_target",
                        "max_age_ns": 37,
                        "max_interval_ns": 83,
                        "max_rotation_rad": 0.2,
                        "max_step_m": 0.01,
                    },
                }
            },
            "input_profiles": {
                "probe": {
                    "source": {
                        "type": "scripted",
                        "translation_m": [0.01, 0, 0],
                        "rotation_vector_rad": [0, 0, 0.02],
                    }
                }
            },
            "finite_lengths": {"acceptance": 30},
        },
    )


def _write_composed_experiment(path: Path, **overrides) -> Path:
    config = {
        "id": "composed",
        "body": "../bodies/left_xarm7.yaml",
        "control_condition": "explicit_control",
        "finite_length": "acceptance",
        "participants": {
            "A": {"input_profile": "probe"},
            "B": {"teleoperator": {"type": "keyboard"}},
        },
        "episodes": [],
    }
    config.update(overrides)
    experiment_path = path / "experiment.yaml"
    _write_yaml(experiment_path, config)
    return experiment_path


def test_named_experiment_composition_expands_before_validation(tmp_path):
    _write_compositions(tmp_path)
    experiment_path = _write_composed_experiment(tmp_path)

    expanded = load_experiment_config(experiment_path)

    assert expanded == {
        "id": "composed",
        "body": "../bodies/left_xarm7.yaml",
        "period_ns": 20,
        "ticks_per_episode": 30,
        "controller": {
            "type": "weighted_fusion",
            "mode": "previous_target",
            "max_age_ns": 37,
            "max_interval_ns": 83,
            "max_rotation_rad": 0.2,
            "max_step_m": 0.01,
        },
        "participants": {
            "A": {
                "source": {
                    "type": "scripted",
                    "translation_m": [0.01, 0, 0],
                    "rotation_vector_rad": [0, 0, 0.02],
                }
            },
            "B": {"teleoperator": {"type": "keyboard"}},
        },
        "episodes": [],
    }
    assert list(expanded) == [
        "id",
        "body",
        "period_ns",
        "ticks_per_episode",
        "controller",
        "participants",
        "episodes",
    ]
    assert expanded["controller"]["max_age_ns"] != 2 * expanded["period_ns"]
    assert expanded["controller"]["max_interval_ns"] != 3 * expanded["period_ns"]


def test_uncomposed_experiment_configuration_is_copied_without_a_catalog(tmp_path):
    config = {
        "id": "plain",
        "body": "../bodies/left_xarm7.yaml",
        "period_ns": 20,
        "controller": {
            "type": "weighted_fusion",
            "mode": "previous_target",
            "max_age_ns": 40,
            "max_interval_ns": 60,
            "max_rotation_rad": 0.2,
            "max_step_m": 0.01,
        },
        "participants": {
            "A": {"source": {"type": "scripted", "translation_m": [0, 0, 0]}}
        },
        "episodes": [],
    }

    expanded = expand_experiment_config(config, tmp_path)

    assert expanded == config
    assert expanded is not config
    assert expanded["participants"] is not config["participants"]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"period_ns": 20}, "cannot also define period_ns"),
        (
            {"controller": {"type": "weighted_fusion", "mode": "previous_target"}},
            "cannot also define controller",
        ),
        ({"ticks_per_episode": 30}, "cannot also define ticks_per_episode"),
        ({"control_condition": "missing"}, "Unknown control condition"),
        ({"finite_length": "missing"}, "Unknown finite length"),
    ],
)
def test_experiment_composition_references_are_explicit_and_narrow(
    tmp_path, overrides, match
):
    _write_compositions(tmp_path)
    experiment_path = _write_composed_experiment(tmp_path, **overrides)

    with pytest.raises(ValueError, match=match):
        load_experiment_config(experiment_path)


@pytest.mark.parametrize(
    "entry,match",
    [
        (
            {"input_profile": "probe", "translation_m": [0, 0, 0]},
            "cannot add or override fields",
        ),
        ({"input_profile": "missing"}, "Unknown input profile"),
    ],
)
def test_input_profile_references_do_not_merge(tmp_path, entry, match):
    _write_compositions(tmp_path)
    experiment_path = _write_composed_experiment(tmp_path)
    config = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
    config["participants"]["A"] = entry
    _write_yaml(experiment_path, config)

    with pytest.raises(ValueError, match=match):
        load_experiment_config(experiment_path)


def test_finite_variant_expands_a_sibling_without_merging_fields(tmp_path):
    _write_compositions(tmp_path)
    _write_yaml(
        tmp_path / "manual.yaml",
        {
            "id": "manual",
            "body": "../bodies/left_xarm7.yaml",
            "control_condition": "explicit_control",
            "capture_every_ticks": 5,
            "participants": {"A": {"input_profile": "probe"}},
            "episodes": [{"id": "shared", "weights": {"A": 1}}],
        },
    )
    _write_yaml(
        tmp_path / "acceptance.yaml",
        {
            "id": "acceptance",
            "finite_variant_of": "manual.yaml",
            "finite_length": "acceptance",
        },
    )

    manual = load_experiment_config(tmp_path / "manual.yaml")
    acceptance = load_experiment_config(tmp_path / "acceptance.yaml")

    assert "ticks_per_episode" not in manual
    assert acceptance == {
        **manual,
        "id": "acceptance",
        "ticks_per_episode": 30,
    }
    assert list(acceptance) == [
        "id",
        "body",
        "period_ns",
        "capture_every_ticks",
        "ticks_per_episode",
        "controller",
        "participants",
        "episodes",
    ]


@pytest.mark.parametrize(
    "variant,match",
    [
        (
            {
                "id": "acceptance",
                "finite_variant_of": "manual.yaml",
                "finite_length": "acceptance",
                "episodes": [],
            },
            "Unknown finite experiment variant keys",
        ),
        (
            {"id": "acceptance", "finite_variant_of": "manual.yaml"},
            "Missing finite experiment variant keys",
        ),
        (
            {
                "id": "acceptance",
                "finite_variant_of": "../manual.yaml",
                "finite_length": "acceptance",
            },
            "sibling experiment YAML",
        ),
    ],
)
def test_finite_variants_are_explicit_and_narrow(tmp_path, variant, match):
    _write_compositions(tmp_path)
    _write_yaml(
        tmp_path / "manual.yaml",
        {
            "id": "manual",
            "body": "../bodies/left_xarm7.yaml",
            "control_condition": "explicit_control",
            "participants": {"A": {"input_profile": "probe"}},
            "episodes": [],
        },
    )
    variant_path = tmp_path / "acceptance.yaml"
    _write_yaml(variant_path, variant)

    with pytest.raises(ValueError, match=match):
        load_experiment_config(variant_path)


def test_finite_variant_requires_an_open_ended_base(tmp_path):
    _write_compositions(tmp_path)
    _write_yaml(
        tmp_path / "manual.yaml",
        {
            "id": "manual",
            "body": "../bodies/left_xarm7.yaml",
            "control_condition": "explicit_control",
            "ticks_per_episode": 10,
            "participants": {"A": {"input_profile": "probe"}},
            "episodes": [],
        },
    )
    _write_yaml(
        tmp_path / "acceptance.yaml",
        {
            "id": "acceptance",
            "finite_variant_of": "manual.yaml",
            "finite_length": "acceptance",
        },
    )

    with pytest.raises(ValueError, match="already finite"):
        load_experiment_config(tmp_path / "acceptance.yaml")
