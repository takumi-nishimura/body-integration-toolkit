import json
from pathlib import Path

from convert import convert

from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.scenario import Experiment, packets


def test_selected_trial_metadata_and_annotations_survive_splitting(
    tmp_path, monkeypatch
):
    tool = Path(__file__).resolve().parents[1]
    ex = Experiment.load(tool.parents[1] / "configs/experiments/tracking_recovery.yaml")
    ex.config["metadata"] = {"study": "共同操作", "revision": 2}
    (first,) = ex.episodes
    first["metadata"] = {"condition": "central", "presentation": {"A": "head_center"}}
    ex.episodes.append(
        {"id": "unselected", "weights": {"A": 1}, "metadata": {"secret": 1}}
    )
    ex.validate()
    marker_tick = 7
    marker_offset_ns = 1_000

    def annotated():
        for packet in packets(ex, ex.episodes):
            if packet["type"] == "episode_end":
                packet["metadata"] = {"rating": 4}
            yield packet
            if packet.get("tick") == marker_tick:
                yield {
                    "type": "annotation",
                    "episode_id": packet["episode_id"],
                    "time_ns": packet["time_ns"] + marker_offset_ns,
                    "clock_id": "synthetic_session",
                    "name": "trial.marker",
                    "data": {"text": "待機", "tag": [2, None]},
                }

    source = tmp_path / "raw"
    run_session(ex, ex.episodes, annotated(), source)
    originals = [
        json.loads(row) for row in (source / "records.jsonl").read_text().splitlines()
    ]
    config = json.loads((tool / "minimal.json").read_text())
    config.update(episode_ids=[first["id"]], fps=10)
    output = tmp_path / "dataset"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf-cache"))
    receipt = convert(source, output, config)
    assert receipt["research_metadata"] == "meta/research.json"
    assert receipt["session_end"]["session_status"] == "complete"
    assert receipt["session_end"]["end_reason"] == "input_end"
    actual = json.loads((output / receipt["research_metadata"]).read_text())
    assert receipt["validation"]["episodes"] == 2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        "local/body-integration", root=output, download_videos=False
    )
    assert dataset.num_episodes == 2
    assert set(dataset[0]) >= {"observation.state", "action"}
    assert actual["metadata"] == ex.config["metadata"]
    assert actual["source_session_id"] == receipt["source"]["session_id"]
    (entry,) = actual["episodes"]
    assert entry["source_episode_id"] == first["id"]
    assert entry["dataset_episode_indices"] == [0, 1]
    first_records = [row for row in originals if row.get("episode_id") == first["id"]]
    source_ticks = [row for row in first_records if row["type"] == "tick"]
    (source_end,) = [row for row in first_records if row["type"] == "episode_end"]
    assert len(source_ticks) == ex.config["ticks_per_episode"] == source_end["ticks"]
    assert entry["metadata"] == first["metadata"]
    assert entry["end_metadata"] == source_end["metadata"] == {"rating": 4}
    assert entry["outcome"] == {
        "control_outcome": "held_or_rejected",
        "trial_status": "completed",
        "end_reason": "input_end",
        "ticks": len(source_ticks),
    }
    summary = actual["session_end"]["episodes"][0]
    assert summary["episode_id"] == first["id"]
    assert summary["ticks"] == len(source_ticks)
    (event,) = entry["annotations"]
    ref = event.pop("source_record_index")
    assert {**event, "type": "annotation", "episode_id": first["id"]} == originals[ref]
    marker_time_ns = marker_tick * ex.config["period_ns"]
    assert source_ticks[marker_tick]["time_ns"] == marker_time_ns
    assert event["time_ns"] == marker_time_ns + marker_offset_ns
    assert event["data"] == {"text": "待機", "tag": [2, None]}
