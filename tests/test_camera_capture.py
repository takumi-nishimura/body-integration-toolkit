import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from body_integration_toolkit.capture import camera_frame_references
from body_integration_toolkit.configuration import load_experiment_config
from body_integration_toolkit.recording import SessionWriter, read_session
from body_integration_toolkit.scenario import Experiment, packets

ROOT = Path(__file__).resolve().parents[1]
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
MINIMAL = ROOT / "configs/experiments/minimal.yaml"


def short_dual_experiment():
    ex = Experiment.load(DUAL)
    ex.config["ticks_per_episode"] = 8
    episodes = []
    for index, source in enumerate((ex.episodes[0], ex.episodes[2]), start=1):
        episode = dict(source)
        episode["metadata"] = {"acceptance_trial": index}
        episodes.append(episode)
    ex.config["episodes"] = episodes
    return ex


def test_mujoco_demo_records_unique_causal_rgb_sets_at_trial_boundaries(
    tmp_path, monkeypatch
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from body_integration_toolkit.runtime import run_session

    captured = []

    def capture(body):
        captured.append({arm: asdict(state) for arm, state in body.observe().items()})
        return {
            name: __import__("numpy").full(
                (4, 5, 3), index, dtype=__import__("numpy").uint8
            )
            for index, name in enumerate(("head_left", "head_right", "head_center"))
        }

    monkeypatch.setattr(MujocoBackend, "capture_head_rgb", capture)
    ex = short_dual_experiment()
    episodes = ex.episodes
    output = tmp_path / "camera-demo"
    summary = run_session(
        ex,
        episodes,
        packets(ex, episodes),
        output,
        backend="mujoco",
        assets=ROOT / "models/xarm7",
        capture_every=3,
    )
    assert summary["episodes"] == 2
    assert summary["ticks"] == 16
    assert summary["rgb_sets"] == 6

    manifest, records = read_session(output)
    assert manifest["camera_capture"]["every_ticks"] == 3
    assert manifest["camera_capture"]["phase"] == "before_command"
    assert manifest["trial_boundary"] == {
        "tick": "zero_based_per_episode",
        "time_ns": "continuous_session_clock",
        "initial_state": "inherited_from_previous_episode",
        "state_record": "episode_start.initial_state",
        "completion": "episode_end.trial_status and session_end.episodes",
    }
    ticks = [r for r in records if r["type"] == "tick"]
    assert [r["time_ns"] for r in ticks] == [
        i * manifest["period_ns"] for i in range(16)
    ]
    by_episode = {
        episode["id"]: [r for r in ticks if r["episode_id"] == episode["id"]]
        for episode in episodes
    }
    assert {eid: [r["tick"] for r in rows] for eid, rows in by_episode.items()} == {
        episodes[0]["id"]: list(range(8)),
        episodes[1]["id"]: list(range(8)),
    }

    image_rows = [r for r in ticks if "camera_frames" in r]
    assert [(r["episode_id"], r["tick"]) for r in image_rows] == [
        (episodes[0]["id"], 0),
        (episodes[0]["id"], 3),
        (episodes[0]["id"], 6),
        (episodes[1]["id"], 0),
        (episodes[1]["id"], 3),
        (episodes[1]["id"], 6),
    ]
    assert len(captured) == len(image_rows)
    paths = set()
    for row, observed in zip(image_rows, captured, strict=True):
        assert row["host_capture_interval_ns"][1] <= row["host_receive_ns"]
        assert row["head_image"] == row["camera_frames"]["head_center"]
        for arm, state in observed.items():
            assert state["joint_positions"] == tuple(
                row["targets"][arm]["observed"]["joint_positions"]
            )
        for camera, ref in row["camera_frames"].items():
            assert ref["capture_id"] == f"{row['episode_id']}/{row['tick']}"
            assert ref["frame_id"] == f"{ref['capture_id']}/{camera}"
            assert ref["source_time_ns"] == row["time_ns"]
            assert ref["available_time_ns"] == row["decision_ns"]
            assert ref["path"] == (
                f"images/{row['episode_id']}/{row['tick']:06d}/{camera}.png"
            )
            assert ref["path"] not in paths
            paths.add(ref["path"])
            assert (output / ref["path"]).is_file()

    starts = [r for r in records if r["type"] == "episode_start"]
    first_final = by_episode[episodes[0]["id"]][-1]["targets"]
    assert starts[0]["initial_state"] == manifest["initial_state"]
    assert starts[1]["initial_state"] == {
        arm: target["after"] for arm, target in first_final.items()
    }

    ends = [r for r in records if r["type"] == "episode_end"]
    assert [
        (r["episode_id"], r["trial_status"], r["end_reason"], r["ticks"]) for r in ends
    ] == [
        (episodes[0]["id"], "completed", "input_end", 8),
        (episodes[1]["id"], "completed", "input_end", 8),
    ]
    (session_end,) = [r for r in records if r["type"] == "session_end"]
    assert session_end["session_status"] == "complete"
    assert session_end["end_reason"] == "input_end"
    assert [
        (e["episode_id"], e["trial_status"], e["ticks"])
        for e in session_end["episodes"]
    ] == [(episodes[0]["id"], "completed", 8), (episodes[1]["id"], "completed", 8)]


def run_cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "body_integration_toolkit.cli", *map(str, args)],
        check=False,
        text=True,
        capture_output=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def write_experiment_copy(tmp_path, **updates):
    data = load_experiment_config(MINIMAL)
    data["body"] = str(ROOT / "configs/bodies/left_xarm7.yaml")
    data.update(updates)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_demo_cli_reads_configured_capture_interval_and_cli_override_without_camera(
    tmp_path,
):
    configured = write_experiment_copy(tmp_path, capture_every_ticks=2)
    output = tmp_path / "mock-capture-off"
    result = run_cli("demo", "--config", configured, "--output", output)
    assert json.loads(result.stdout)["rgb_sets"] == 0
    manifest, records = read_session(output)
    assert manifest["camera_capture"]["every_ticks"] == 2
    assert all("camera_frames" not in r for r in records)

    overridden = tmp_path / "mock-capture-override"
    result = run_cli(
        "demo",
        "--config",
        configured,
        "--capture-every",
        3,
        "--output",
        overridden,
    )
    assert json.loads(result.stdout)["rgb_sets"] == 0
    manifest, _ = read_session(overridden)
    assert manifest["camera_capture"]["every_ticks"] == 3


def test_capture_interval_is_validated_in_the_experiment_config(tmp_path):
    for invalid in (0, -2, 1.5, "5"):
        config = write_experiment_copy(tmp_path, capture_every_ticks=invalid)
        with pytest.raises(ValueError, match="capture_every_ticks"):
            Experiment.load(config)


def test_episode_image_paths_are_lowercase_safe_and_case_insensitive_unique():
    episodes = ["trial_1", "A", "a", ".", "..", "a/b", "a\\b", "%", "%41", "é", "É"]
    paths = {}
    for episode in episodes:
        (ref,) = camera_frame_references(
            {"head_center": np.zeros((1, 1, 3), dtype=np.uint8)},
            episode_id=episode,
            tick=0,
            source_time_ns=0,
            available_time_ns=0,
            clock_id="sim",
        ).values()
        assert ref["capture_id"] == f"{episode}/0"
        assert ref["frame_id"] == f"{episode}/0/head_center"
        paths[episode] = ref["path"]
    assert paths["trial_1"] == "images/trial_1/000000/head_center.png"
    assert len(set(paths.values())) == len(episodes)
    assert len({path.casefold() for path in paths.values()}) == len(episodes)
    assert all(path == path.lower() for path in paths.values())
    assert all(".." not in Path(path).parts for path in paths.values())


@pytest.mark.parametrize(
    "episodes",
    [
        ("A", "a"),
        (
            "両腕を同じ重みで動かして左眼と中央視点を同時に記録する試行条件A",
            "両腕を同じ重みで動かして左眼と中央視点を同時に記録する試行条件a",
        ),
    ],
)
def test_distinct_episode_images_on_the_same_tick_both_seal(tmp_path, episodes):
    session = tmp_path / "case-episodes"
    with SessionWriter(session, {"clock_id": "sim"}) as writer:
        for episode in episodes:
            writer.append(
                {"type": "episode_start", "episode_id": episode, "task": "compare"}
            )
            refs = camera_frame_references(
                {"head_center": np.zeros((1, 1, 3), dtype=np.uint8)},
                episode_id=episode,
                tick=0,
                source_time_ns=0,
                available_time_ns=0,
                clock_id="sim",
            )
            writer.append(
                {
                    "type": "tick",
                    "episode_id": episode,
                    "tick": 0,
                    "camera_frames": refs,
                    "head_image": refs["head_center"],
                },
                rgb_images={"head_center": np.zeros((1, 1, 3), dtype=np.uint8)},
            )
            writer.append({"type": "episode_end", "episode_id": episode})

    _, records = read_session(session)
    ticks = [r for r in records if r["type"] == "tick"]
    assert [r["episode_id"] for r in ticks] == list(episodes)
    paths = [r["head_image"]["path"] for r in ticks]
    assert len(set(paths)) == 2
    assert len({path.casefold() for path in paths}) == 2
