from pathlib import Path
from typing import cast

import pytest
import yaml

from body_integration_toolkit.configuration import load_experiment_config
from body_integration_toolkit.recording import SessionError, SessionWriter, read_session
from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.scenario import Experiment, packets

CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/minimal.yaml"


def test_trial_metadata_and_asynchronous_annotations_are_recorded(tmp_path):
    config = load_experiment_config(CONFIG)
    config["body"] = str(CONFIG.parent / config["body"])
    config["metadata"] = {"protocol": {"revision": 2}, "session_id": "lab reference"}
    config["episodes"][0]["metadata"] = {"presentation": {"A": "head_center"}}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(config))
    ex = Experiment.load(path)
    annotation = {
        "type": "annotation",
        "episode_id": "solo",
        "name": "presentation.changed",
        "time_ns": 51_000_000,
        "clock_id": "synthetic_session",
        "data": {"recipient": "A", "view": "head_right", "confirmed": False},
    }

    def inputs():
        for packet in packets(ex, ex.episodes):
            if packet["episode_id"] == "solo" and packet["type"] == "episode_start":
                packet["metadata"] = {"block": 3}
            yield packet
            if packet["episode_id"] == "solo" and packet.get("tick") == 2:
                yield annotation

    source = tmp_path / "source"
    receipt = run_session(ex, ex.episodes, inputs(), source)
    assert receipt["ticks"] == receipt["commands"] == 160
    for session in (source,):
        manifest, records = read_session(session)
        assert manifest["metadata"] == config["metadata"]
        assert manifest["session_id"] != manifest["metadata"]["session_id"]
        assert records[0]["metadata"] == {
            "presentation": {"A": "head_center"},
            "block": 3,
        }
        assert records[3]["tick"] == 2 and records[4] == annotation
        assert records[5]["tick"] == 3
        assert len([r for r in records if r["type"] == "annotation"]) == 1


@pytest.mark.parametrize(
    "value", [["not a mapping"], {"nested": [{1: "coerced"}]}, {"score": float("nan")}]
)
def test_experiment_metadata_must_round_trip_as_json(value):
    ex = Experiment.load(CONFIG)
    ex.episodes[0]["metadata"] = value
    with pytest.raises(ValueError, match="metadata"):
        ex.validate()


def test_writer_records_custom_data_and_requires_its_episode(tmp_path):
    path = tmp_path / "named"
    data = {"sample": [1, None, 3.5], "units": "N"}
    with SessionWriter(path, {"clock_id": "sim"}) as writer:
        writer.append({"type": "episode_start", "episode_id": "one"})
        writer.annotate("one", "contact.force", data, time_ns=17)
        cast(list[object], data["sample"])[0] = -1
        writer.append({"type": "episode_end", "episode_id": "one"})
    _, records = read_session(path)
    assert records[1] == {
        "type": "annotation",
        "episode_id": "one",
        "name": "contact.force",
        "time_ns": 17,
        "clock_id": "sim",
        "data": {"sample": [1, None, 3.5], "units": "N"},
    }
    with (
        pytest.raises(SessionError, match="outside its episode"),
        SessionWriter(tmp_path / "wrong-episode", {"clock_id": "sim"}) as writer,
    ):
        writer.append({"type": "episode_start", "episode_id": "one"})
        writer.annotate("two", "contact.force", {}, time_ns=17)
        writer.append({"type": "episode_end", "episode_id": "one"})
