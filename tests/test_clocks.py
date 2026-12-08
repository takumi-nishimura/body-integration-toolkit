import pytest

from body_integration_toolkit.clocks import (
    ClockError,
    ClockMapping,
    ClockRegistry,
    registry_from_config,
)


def test_offset_drift_uncertainty_and_inverse_mapping_round_trip():
    mapping = ClockMapping(
        source_clock_id="tracker",
        target_clock_id="session",
        offset_ns=1_000,
        drift=0.001,
        valid_start_ns=100,
        valid_end_ns=200,
        uncertainty_ns=7,
        revision="sync-r1",
    )

    mapped = mapping.map(150)

    assert mapped.time_ns == 1_150
    assert mapped.uncertainty_ns == 7
    assert mapped.revision == "sync-r1"
    assert abs(mapping.unmap(mapped.time_ns) - 150) <= 1


@pytest.mark.parametrize("time_ns", [99, 200])
def test_mapping_rejects_times_outside_its_source_validity_interval(time_ns):
    mapping = ClockMapping(
        source_clock_id="tracker",
        target_clock_id="session",
        valid_start_ns=100,
        valid_end_ns=200,
    )

    with pytest.raises(ClockError) as failure:
        mapping.map(time_ns)

    assert failure.value.reason == "clock_mapping_expired"


def test_registry_distinguishes_unknown_expired_and_conflicting_mappings():
    registry = ClockRegistry("session")
    registry.add(
        ClockMapping(
            source_clock_id="tracker",
            target_clock_id="session",
            valid_start_ns=0,
            valid_end_ns=100,
        )
    )

    with pytest.raises(ClockError) as unknown:
        registry.map_to_session("other", 10)
    assert unknown.value.reason == "unknown_clock"

    with pytest.raises(ClockError) as expired:
        registry.map_to_session("tracker", 100)
    assert expired.value.reason == "clock_mapping_expired"

    registry.add(
        ClockMapping(
            source_clock_id="overlap",
            target_clock_id="session",
            valid_start_ns=0,
            valid_end_ns=100,
        )
    )
    registry.add(
        ClockMapping(
            source_clock_id="overlap",
            target_clock_id="session",
            valid_start_ns=50,
            valid_end_ns=150,
        )
    )
    with pytest.raises(ClockError) as conflict:
        registry.map_to_session("overlap", 75)
    assert conflict.value.reason == "conflicting_clock_mapping"


def test_identity_mapping_and_configuration_revisions_are_explicit():
    registry = registry_from_config(
        {
            "session": "control",
            "mappings": {
                "tracker": {
                    "offset_ns": -20,
                    "drift": 0.000002,
                    "uncertainty_ns": 300,
                    "valid_start_ns": -1_000,
                    "revision": "sync-a",
                }
            },
        },
        "ignored-default",
    )

    identity = registry.map_to_session("control", 123)
    assert (identity.time_ns, identity.uncertainty_ns, identity.revision) == (
        123,
        0,
        "identity",
    )
    mapped = registry.map_to_session("tracker", 123)
    assert mapped.time_ns == 103
    assert mapped.uncertainty_ns == 300
    described = registry.describe()
    assert described["session_clock_id"] == "control"
    assert described["mappings"]["tracker"][0]["revision"] == "sync-a"

    with pytest.raises(ValueError, match="target"):
        registry.add(
            ClockMapping(source_clock_id="tracker", target_clock_id="other-session")
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"drift": -1.0},
        {"uncertainty_ns": -1},
        {"valid_start_ns": 10, "valid_end_ns": 10},
    ],
)
def test_invalid_clock_mapping_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ClockMapping(source_clock_id="tracker", target_clock_id="session", **kwargs)
