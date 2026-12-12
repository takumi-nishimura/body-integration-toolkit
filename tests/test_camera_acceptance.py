import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    os.environ.get("BIT_CAMERA_ACCEPTANCE") != "1",
    reason="opt-in real offscreen GL and LeRobot encoding acceptance",
)
def test_standard_cli_multi_episode_rgb_session_converts_to_three_verified_mp4s(
    tmp_path,
):
    """Run the public CLI and pinned converter without replacing GL, encoding or the loader."""
    config = {
        "id": "camera_acceptance",
        "body": str(ROOT / "configs/bodies/dual_xarm7.yaml"),
        "period_ns": 20_000_000,
        "ticks_per_episode": 11,
        "controller": {
            "type": "weighted_fusion",
            "mode": "previous_target",
            "max_age_ns": 40_000_000,
            "max_interval_ns": 60_000_000,
            "max_rotation_rad": 0.2,
            "max_step_m": 0.008,
        },
        "participants": {
            "A": {
                "source": {
                    "type": "scripted",
                    "translation_m": [0.02, 0, 0.005],
                    "rotation_vector_rad": [0, 0.04, 0],
                },
            },
            "B": {
                "source": {
                    "type": "scripted",
                    "translation_m": [0.005, -0.01, 0.02],
                    "rotation_vector_rad": [0, 0, -0.04],
                },
            },
        },
        "episodes": [
            {
                "id": "left_camera",
                "active_targets": ["left_arm"],
                "weights": {"A": 1},
                "task": "left camera acceptance",
                "metadata": {"ordinal": 1},
            },
            {
                "id": "shared_camera",
                "weights": {"A": 0.5, "B": 0.5},
                "task": "shared camera acceptance",
                "metadata": {"ordinal": 2},
            },
        ],
    }
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(yaml.safe_dump(config), encoding="utf-8")
    session = tmp_path / "session"
    record = subprocess.run(
        [
            sys.executable,
            "-m",
            "body_integration_toolkit.cli",
            "demo",
            "--backend",
            "mujoco",
            "--config",
            experiment,
            "--capture-every",
            "2",
            "--output",
            session,
        ],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    summary = json.loads(record.stdout)
    assert (summary["episodes"], summary["ticks"], summary["rgb_sets"]) == (2, 22, 12)
    assert len(list((session / "images").rglob("*.png"))) == 36

    dataset = tmp_path / "dataset"
    convert = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            "tools/lerobot",
            "--frozen",
            "--offline",
            "python",
            "tools/lerobot/convert.py",
            session,
            dataset,
            "--config",
            "tools/lerobot/dual_xarm7_video.json",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    validation = json.loads(convert.stdout)
    assert validation == {"episodes": 2, "frames": 6, "cpu_batch_size": 6}
    videos = sorted((dataset / "videos").rglob("*.mp4"))
    assert len(videos) == 3
    assert {path.parent.parent.name for path in videos} == {
        "observation.images.head_left",
        "observation.images.head_right",
        "observation.images.head_center",
    }
    rows = [
        json.loads(line)
        for line in (dataset / "source_rows.jsonl").read_text().splitlines()
    ]
    assert [(r["episode_index"], r["frame_index"]) for r in rows] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    ]
    assert [r["episode_id"] for r in rows] == ["left_camera"] * 3 + [
        "shared_camera"
    ] * 3
    assert [r["tick"] for r in rows] == [0, 5, 10, 0, 5, 10]
    for row in rows:
        expected_image_tick = {0: 0, 5: 4, 10: 10}[row["tick"]]
        assert {
            camera: ref["source_tick"] for camera, ref in row["camera_frames"].items()
        } == {
            "head_left": expected_image_tick,
            "head_right": expected_image_tick,
            "head_center": expected_image_tick,
        }
        assert all(
            ref["available_time_ns"] <= row["decision_ns"]
            for ref in row["camera_frames"].values()
        )

    # conversion.py already compares every decoded pixel. This independent loader
    # pass verifies episode IDs and tensor shapes outside the converter process.
    loader_check = r"""
import json, sys
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
root = Path(sys.argv[1])
ds = LeRobotDataset("local/body-integration", root=root, video_backend="pyav", download_videos=False, token=False)
rows = [json.loads(line) for line in (root / "source_rows.jsonl").read_text().splitlines()]
assert len(ds) == 6 and ds.num_episodes == 2
assert [int(ds[i]["episode_index"]) for i in range(6)] == [0, 0, 0, 1, 1, 1]
for i, ref in enumerate(rows):
    row = ds[i]
    assert row["task"] == ("left camera acceptance" if ref["episode_id"] == "left_camera" else "shared camera acceptance")
    for camera in ("head_left", "head_right", "head_center"):
        assert row[f"observation.images.{camera}"].shape == (3, 376, 672)
print("loader-ok")
"""
    loaded = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            "tools/lerobot",
            "--frozen",
            "--offline",
            "python",
            "-c",
            loader_check,
            dataset,
        ],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    assert "loader-ok" in loaded.stdout
