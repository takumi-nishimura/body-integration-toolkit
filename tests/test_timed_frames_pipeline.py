import copy
from pathlib import Path

import pytest

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.scenario import Experiment, packets

ROOT = Path(__file__).resolve().parents[1]
TIMED = ROOT / "configs" / "experiments" / "timed_frames.yaml"
MINIMAL = ROOT / "configs" / "experiments" / "minimal.yaml"


def test_timed_fixture_records_scoped_rebase_and_replays(tmp_path):
    ex = Experiment.load(TIMED)
    event = copy.deepcopy(ex.config["episodes"][0]["events"][0])
    event["tick"] = 21
    ex.config["episodes"][0]["events"].append(event)
    ex.validate()
    output = tmp_path / "timed"
    result = run_session(
        ex, ex.episodes, packets(ex, ex.episodes), output, backend="mock"
    )
    assert result["ticks"] == 48
    manifest, records = read_session(output)
    assert manifest["schema_version"] == 3
    ticks = [r for r in records if r["type"] == "tick"]

    left = ticks[20]["targets"]["left_arm"]["decision"]
    right = ticks[20]["targets"]["right_arm"]["decision"]
    assert left["weights"] == {"A": 0.5, "B": 0.5}
    assert left["inputs"]["A"]["reason"] == "baseline"
    assert left["inputs"]["A"]["delta_position_m"] == [0.0, 0.0, 0.0]
    assert left["inputs"]["B"]["delta_position_m"][1] == pytest.approx(
        0.0009075897679360536
    )
    assert left["delta_position_m"][1] == pytest.approx(0.0004537948839680268)
    assert right["weights"] == {"A": 0.5, "B": 0.5}
    assert right["inputs"]["A"]["reason"] == "increment"

    repeated = ticks[21]["targets"]["left_arm"]["decision"]
    assert repeated["weights"] == {"A": 0.5, "B": 0.5}
    assert repeated["inputs"]["A"]["reason"] == "increment"
    assert repeated["inputs"]["A"]["delta_position_m"][1] == pytest.approx(
        0.0012365337976570877
    )
    assert repeated["inputs"]["B"]["delta_position_m"][1] == pytest.approx(
        0.0008243558651047228
    )
    assert repeated["delta_position_m"][1] == pytest.approx(0.0010304448313809052)

    mapped_left = ticks[20]["samples"]["left_arm"]["A"]
    mapped_right = ticks[20]["samples"]["right_arm"]["A"]
    assert mapped_left["source_epoch"] == 1
    assert mapped_right["source_epoch"] == 0
    assert mapped_left["frame_transform"]["uses"][0]["revision"] == "a-left-mount-r2"
    assert mapped_right["frame_transform"]["uses"][0]["revision"] == "a-right-mount-r1"
    assert (
        mapped_left["time_mapping"]["source"]["mapping_revision"] == "tracker-sync-r1"
    )
    assert mapped_left["configuration_revision"]


def test_expired_transform_holds_control_and_preserves_the_reason(tmp_path):
    ex = Experiment.load(TIMED)
    for transform in ex.config["frames"]["dynamic"]:
        transform["valid_end_ns"] = 60_000_000
    ex.validate()
    output = tmp_path / "expired"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), output, backend="mock")
    _, records = read_session(output)
    tick = next(r for r in records if r["type"] == "tick" and r["tick"] == 6)
    for arm in ex.arm_ids:
        assert tick["samples"][arm]["A"]["validity"] == "invalid"
        assert tick["samples"][arm]["A"]["reason"] == "transform_expired"
        assert tick["targets"][arm]["decision"]["status"] == "HOLD"


def test_legacy_run_has_no_frame_enrichment_but_still_replays(tmp_path):
    ex = Experiment.load(MINIMAL)
    output = tmp_path / "legacy"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), output, backend="mock")
    _, records = read_session(output)
    sample = next(r for r in records if r["type"] == "tick")["samples"]["left_arm"]["A"]
    assert "frame_transform" not in sample
    assert "time_mapping" not in sample


class MissingRightMock(MockBackend):
    def observe(self):
        states = super().observe()
        states.pop("right_arm", None)
        return states


def test_replay_accepts_a_missing_timed_body_state(monkeypatch, tmp_path):
    from body_integration_toolkit import runtime

    ex = Experiment.load(MINIMAL)
    episode = copy.deepcopy(ex.episodes[0])
    episode.update(
        id="missing_state", active_targets=list(ex.arm_ids), weights={"A": 1}
    )
    ex.config["ticks_per_episode"] = 3
    ex.config["episodes"] = [episode]
    ex.validate()
    backend = MissingRightMock(ex.body.arms)

    def open_fake(experiment, backend_name, assets, **kwargs):
        backend._clock_id = kwargs.get("clock_id", backend._clock_id)
        backend._clock_epoch = kwargs.get("clock_epoch", backend._clock_epoch)
        return backend

    monkeypatch.setattr(runtime, "open_backend", open_fake)
    output = tmp_path / "missing-state"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), output, backend="mock")


def test_injected_tracking_loss_still_holds_positive_weight_during_rebase(tmp_path):
    ex = Experiment.load(TIMED)
    events = ex.config["episodes"][0]["events"]
    events.append(
        {
            "tick": 20,
            "kind": "tracking_lost",
            "operator": "A",
            "targets": ["left_arm"],
        }
    )
    ex.validate()
    output = tmp_path / "rebase-loss"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), output, backend="mock")
    _, records = read_session(output)
    tick = next(r for r in records if r["type"] == "tick" and r["tick"] == 20)
    decision = tick["targets"]["left_arm"]["decision"]

    assert decision["weights"] == {"A": 0.5, "B": 0.5}
    assert decision["status"] == "HOLD"
    assert decision["reason"] == "tracking_lost:A"
    assert tick["samples"]["left_arm"]["A"]["pose"] is None


def test_zero_weight_rebased_input_is_optional_and_does_not_reweight_b(tmp_path):
    ex = Experiment.load(TIMED)
    ex.config["episodes"][0]["weights"] = {"A": 0.0, "B": 1.0}
    ex.validate()
    output = tmp_path / "zero-weight-rebase"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), output, backend="mock")
    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    decision = ticks[20]["targets"]["left_arm"]["decision"]
    following = ticks[21]["targets"]["left_arm"]["decision"]

    assert decision["status"] == "CANDIDATE"
    assert decision["weights"] == {"A": 0.0, "B": 1.0}
    assert decision["inputs"]["A"]["reason"] == "baseline"
    assert decision["delta_position_m"][1] == pytest.approx(0.0009075897679360536)
    assert following["inputs"]["A"]["reason"] == "increment"
    assert following["delta_position_m"][1] == pytest.approx(0.0008243558651047228)
