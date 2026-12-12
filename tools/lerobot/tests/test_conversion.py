import json
import os
import subprocess
import sys
from pathlib import Path
from socket import socket

import numpy as np
import pytest
from convert import convert
from export_plan import ExportSchema, plan_episodes
from PIL import Image

from body_integration_toolkit.recording import SessionWriter, read_session

ARMS = ["left_arm", "right_arm"]
PERIOD = 20_000_000
MANIFEST = {
    "session_id": "research-session",
    "arm_ids": ARMS,
    "clock_id": "sim",
    "period_ns": PERIOD,
    "joint_names": {arm: ["base", "wrist"] for arm in ARMS},
}
CONFIG = json.loads(Path(__file__).with_name("head-image.json").read_bytes())


def make_tick(episode, k):
    time = PERIOD * (10 + k)
    targets = {}
    for arm, base in zip(ARMS, (10, 20), strict=True):
        value = base + k
        pose = {"position": [value, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
        # Applied ratios differ per tick and arm and are inserted A first.
        share = (0.5 if arm == "left_arm" else 0.25) + 0.01 * k
        targets[arm] = {
            "observed": {"pose": pose, "joint_positions": [value, -value]},
            "observed_time_ns": time - 2,
            "available_time_ns": time - 1,
            "decision": {
                "command_id": f"{arm}-{k}",
                "weights": {"A": share, "B": 1 - share},
            },
            "command": {
                "accepted_target": pose,
                "command_space": "joint_position_rad",
                "sent_values": [value + 0.5, -value - 0.5],
                "reason": "",
            },
            "after": {"pose": pose, "joint_positions": [99, 99]},
        }
    return {
        "type": "tick",
        "episode_id": episode,
        "tick": k,
        "time_ns": time,
        "decision_ns": time,
        "targets": targets,
        "weights": {},
        "samples": {},
        "head_image": {
            "path": f"{episode}-{k}.png",
            "source_time_ns": time - 200,
            "available_time_ns": time - 100,
            "clock_id": "sim",
        },
    }


@pytest.fixture
def session(tmp_path):
    source = tmp_path / "research"
    with SessionWriter(source, MANIFEST) as writer:
        for episode, ticks in [("a", [0, 1, 2, 3, 4, 5, 6, 7, 10]), ("b", [0, 1])]:
            writer.append(
                {
                    "type": "episode_start",
                    "episode_id": episode,
                    "task": f"reach-{episode}",
                }
            )
            for k in ticks:
                tick = make_tick(episode, k)
                pixel = (k, 240 if episode == "a" else 160, 42)
                Image.new("RGB", (12, 8), pixel).save(
                    source / tick["head_image"]["path"]
                )
                if (episode, k) == ("a", 2):
                    tick["targets"]["left_arm"]["command"] = None
                elif (episode, k) == ("a", 4):
                    tick["targets"]["left_arm"]["available_time_ns"] += 1000
                elif (episode, k) == ("a", 5):
                    tick["targets"]["left_arm"]["command"]["accepted_target"] = None
                elif (episode, k) == ("a", 6):
                    tick["head_image"]["available_time_ns"] += 2000
                writer.append(tick)
            writer.append({"type": "episode_end", "episode_id": episode})
    return source


def file_bytes(directory):
    return {
        p.relative_to(directory): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


@pytest.fixture
def offline_loader(tmp_path, monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("The offline conversion attempted a network connection")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setattr(socket, "connect", reject_network)


@pytest.mark.usefixtures("offline_loader")
def test_official_loader_recovers_images_actions_ids_and_episode_boundaries(
    session, tmp_path
):
    before = file_bytes(session)
    output = tmp_path / "dataset"
    receipt = convert(session, output, CONFIG)
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from torch.utils.data import DataLoader

    dataset = LeRobotDataset("local/body-integration", root=output)
    assert dataset.meta.info.codebase_version == "v3.0"
    assert dataset.fps == 50
    assert dataset.meta.total_episodes == 5
    assert dataset.features["action"]["names"] == [
        "right_arm.wrist_rad",
        "right_arm.base_rad",
        "left_arm.wrist_rad",
        "left_arm.base_rad",
    ]
    assert [int(row["episode_index"]) for row in dataset] == [0, 0, 1, 2, 3, 4, 4]
    assert [int(row["frame_index"]) for row in dataset] == [0, 1, 0, 0, 0, 0, 1]
    assert [float(row["timestamp"]) for row in dataset] == pytest.approx(
        [0, 0.02, 0, 0, 0, 0, 0.02]
    )
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch["observation.state"].tolist() == [
        [-20, 20, -10, 10],
        [-21, 21, -11, 11],
    ]
    assert batch["action"].tolist() == [
        [-20.5, 20.5, -10.5, 10.5],
        [-21.5, 21.5, -11.5, 11.5],
    ]
    assert (
        batch["action"].dtype == torch.float32 and batch["action"].device.type == "cpu"
    )
    pixels = batch["observation.images.head"]
    assert pixels.shape == (2, 3, 8, 12)
    assert torch.equal(
        (pixels[:, :, 5, 7] * 255).round(), torch.tensor([[0, 240, 42], [1, 240, 42]])
    )
    assert dataset[6]["task"] == "reach-b"
    rows = [
        json.loads(line)
        for line in (output / "source_rows.jsonl").read_text().splitlines()
    ]
    assert [(r["episode_id"], r["tick"]) for r in rows] == [
        ("a", 0),
        ("a", 1),
        ("a", 3),
        ("a", 7),
        ("a", 10),
        ("b", 0),
        ("b", 1),
    ]
    _, records = read_session(session)
    for index, ref in enumerate(rows):
        original = records[ref["source_record_index"]]
        assert ref["episode_index"] == int(dataset[index]["episode_index"])
        assert ref["frame_index"] == int(dataset[index]["frame_index"])
        assert (
            ref["arms"]["right_arm"]["command_id"]
            == original["targets"]["right_arm"]["decision"]["command_id"]
        )
        assert ref["head_image"] == original["head_image"]
    assert {entry["reason"] for entry in receipt["exclusions"]} == {
        "command_not_sent",
        "state_unavailable",
        "image_unavailable",
        "source_gap",
    }
    assert receipt == json.loads((output / "conversion.json").read_text())
    assert before == file_bytes(session)
    with pytest.raises(FileExistsError):
        convert(session, output, CONFIG)
    with pytest.raises(ValueError, match="source"):
        convert(session, session / "sub", CONFIG)
    assert before == file_bytes(session)


def test_pose_only_native_and_reduced_fps_do_not_cross_gaps():
    config = {
        "fps": 25,
        "max_age_ns": 100,
        "arm_ids": ["right_arm"],
        "state": "pose",
        "command_space": "tcp_pose_xyzw",
        "episode_ids": ["b"],
    }
    records = []
    for ep in ("a", "b"):
        records.append({"type": "episode_start", "episode_id": ep, "task": "reach"})
        for k in range(7):
            tick = make_tick(ep, k)
            del tick["head_image"]
            target = tick["targets"]["right_arm"]
            target["command"].update(
                command_space="tcp_pose_xyzw", sent_values=[1, 2, k, 0, 0, 0, 1]
            )
            if k == 3:
                target["decision"]["command_id"] = None
            records.append(tick)
        records.append({"type": "episode_end", "episode_id": ep})
    schema = ExportSchema(MANIFEST, config)
    plan = plan_episodes(records, schema)
    assert [[f.source["tick"] for f in seg] for seg in plan.segments] == [
        [0, 2],
        [4, 6],
    ]
    assert "observation.images.head" not in schema.features
    assert plan.segments[0][0].action.tolist() == [1, 2, 0, 0, 0, 0, 1]
    assert plan.segments[0][0].state.tolist() == [20, 0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ("future_state", "state_unavailable"),
        ("missing_availability", "state_unavailable"),
        ("stale_state", "state_stale"),
        ("future_image", "image_unavailable"),
        ("stale_image", "image_stale"),
        ("missing_image", "image_missing"),
        ("different_camera_clock", "image_clock"),
        ("different_state_clock", "state_clock"),
        ("stale_ack", "command_id_mismatch"),
        ("different_decision_clock", "decision_clock"),
    ],
)
def test_never_labels_observations_with_unknown_or_noncausal_times(problem, reason):
    tick = make_tick("a", 1)
    obs = tick["targets"]["left_arm"]
    future = tick["decision_ns"] + 100
    if problem == "future_state":
        obs.update(observed_time_ns=future)
    elif problem == "missing_availability":
        del obs["available_time_ns"]
    elif problem == "stale_state":
        obs["observed_time_ns"] -= 8_000_000
    elif problem == "future_image":
        tick["head_image"]["source_time_ns"] = future
    elif problem == "stale_image":
        tick["head_image"]["source_time_ns"] -= 8_000_000
    elif problem == "missing_image":
        del tick["head_image"]
    elif problem == "different_camera_clock":
        tick["head_image"]["clock_id"] = "camera"
    elif problem == "stale_ack":
        obs["command"]["command_id"] = "different"
    elif problem == "different_state_clock":
        obs["clock_id"] = "other"
    else:
        tick["clock_id"] = "other"
    schema = ExportSchema(MANIFEST, CONFIG)
    records = [
        {"type": "episode_start", "episode_id": "a", "task": "t"},
        tick,
        make_tick("a", 2),
        {"type": "episode_end", "episode_id": "a"},
    ]
    plan = plan_episodes(records, schema)
    assert [f.source["tick"] for f in plan.segments[0]] == [2]
    omitted = [
        item for item in plan.exclusions if item.get("scope") != "camera_reference"
    ]
    assert [item["reason"] for item in omitted] == [reason]


def test_schema_rejects_unknown_semantics_and_incompatible_rates(session, tmp_path):
    with pytest.raises(ValueError, match="FPS"):
        convert(session, tmp_path / "rate", {**CONFIG, "fps": 60})
    with pytest.raises(ValueError, match="command_space"):
        convert(
            session,
            tmp_path / "wrong-space",
            {**CONFIG, "command_space": "tcp_pose_xyzw"},
        )
    with pytest.raises(ValueError, match="joint_names"):
        ExportSchema({**MANIFEST, "joint_names": {}}, CONFIG)
    with pytest.raises(ValueError, match="clock_id"):
        ExportSchema({**MANIFEST, "clock_id": ""}, CONFIG)
    with pytest.raises(ValueError, match="episode"):
        convert(session, tmp_path / "selection", {**CONFIG, "episode_ids": ["unknown"]})


def test_invalid_image_dimensions_do_not_publish_partial_dataset(session, tmp_path):
    output = tmp_path / "bad-image"
    before = file_bytes(session)
    with pytest.raises(ValueError, match="RGB PNG"):
        convert(session, output, {**CONFIG, "head_image_shape": [9, 12, 3]})
    assert not output.exists()
    assert before == file_bytes(session)


def test_mock_cli_without_camera(tmp_path):
    source, output = tmp_path / "mock", tmp_path / "dataset"
    with SessionWriter(source, MANIFEST) as writer:
        writer.append({"type": "episode_start", "episode_id": "replay", "task": "move"})
        for k in range(2):
            tick = make_tick("replay", k)
            del tick["head_image"]
            for target in tick["targets"].values():
                target["command"].update(
                    command_space="tcp_pose_xyzw", sent_values=[k, 0, 0, 0, 0, 0, 1]
                )
            writer.append(tick)
        writer.append({"type": "episode_end", "episode_id": "replay"})
    tool = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(tool / "convert.py"),
            str(source),
            str(output),
            "--config",
            str(tool / "mock.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "HF_DATASETS_CACHE": str(tmp_path / "datasets-cache")},
    )
    assert json.loads(result.stdout) == {
        "episodes": 1,
        "frames": 2,
        "cpu_batch_size": 2,
    }
    info = json.loads((output / "meta" / "info.json").read_bytes())
    assert "observation.images.head" not in info["features"]
    assert info["features"]["action"]["shape"] == [14]


def test_fractional_decimation_uses_latest_native_tick_without_extending_the_run():
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}]
    records.extend(make_tick("a", k) for k in range(6))
    records.append({"type": "episode_end", "episode_id": "a"})
    plan = plan_episodes(records, ExportSchema(MANIFEST, {**CONFIG, "fps": 30}))
    assert [[f.source["tick"] for f in seg] for seg in plan.segments] == [[0, 1, 3, 5]]
    assert plan.decimated_ticks == 2


def sample_ticks(ticks, **settings):
    records = [
        {"type": "episode_start", "episode_id": "a", "task": "reach"},
        *ticks,
        {"type": "episode_end", "episode_id": "a"},
    ]
    return plan_episodes(
        records, ExportSchema(MANIFEST, {**CONFIG, "fps": 10, **settings})
    )


@pytest.mark.parametrize("phase", [0, 1])
def test_periodic_sparse_images_make_one_fixed_rate_episode(phase):
    ticks = [make_tick("a", k) for k in range(21)]
    for k, tick in enumerate(ticks):
        if k % 5 != phase:
            del tick["head_image"]
    plan = sample_ticks(ticks, max_age_ns=100_000_000)
    assert len(plan.segments) == 1
    rows = [frame.source for frame in plan.segments[0]]
    expected_ticks = [0, 5, 10, 15, 20] if phase == 0 else [5, 10, 15, 20]
    assert [r["tick"] for r in rows] == expected_ticks
    assert [r["grid_time_ns"] for r in rows] == [
        ticks[k]["time_ns"] for k in expected_ticks
    ]
    for r, k in zip(rows, expected_ticks, strict=True):
        image_tick = k if phase == 0 else k - 4
        assert r["head_image"] == ticks[image_tick]["head_image"]
        camera = r["camera_frames"]["head"]
        assert (camera["source_tick"], camera["source_record_index"]) == (
            image_tick,
            image_tick + 1,
        )


def test_uses_a_real_decision_and_only_images_available_by_that_decision():
    ticks = [make_tick("a", k) for k in range(11)]
    for k, tick in enumerate(ticks):
        if k not in (0, 4, 5):
            del tick["head_image"]
    # At grid 5, decision 5 is still in the future. Image 4 has arrived
    # by the grid, but was not available for the selected decision (4).
    ticks[5]["decision_ns"] += 2_000_000
    ticks[4]["head_image"]["available_time_ns"] = ticks[4]["decision_ns"] + 1
    # An older capture that arrives later must not replace image 4.
    ticks[5]["head_image"]["source_time_ns"] = ticks[3]["time_ns"]
    plan = sample_ticks(ticks, max_age_ns=150_000_000)
    assert len(plan.segments) == 1
    segment = plan.segments[0]
    assert [f.source["tick"] for f in segment] == [0, 4, 10]
    assert [f.source["camera_frames"]["head"]["source_tick"] for f in segment] == [
        0,
        0,
        4,
    ]
    assert [f.action[1] for f in segment] == [20.5, 24.5, 30.5]
    assert all(f.source["decision_ns"] <= f.source["grid_time_ns"] for f in segment)


@pytest.mark.parametrize(
    "barrier", ["hold", "unsent", "missing_decision", "missing_targets", "source_gap"]
)
def test_off_grid_control_break_clears_camera_history(barrier):
    ticks = [make_tick("a", k) for k in range(16)]
    for k, tick in enumerate(ticks):
        if k not in (0, 9, 14):
            del tick["head_image"]
    if barrier == "hold":
        ticks[2]["targets"]["left_arm"]["decision"]["status"] = "HOLD"
    elif barrier == "unsent":
        ticks[2]["targets"]["right_arm"]["command"] = None
    elif barrier == "missing_decision":
        del ticks[2]["targets"]["right_arm"]["decision"]
    elif barrier == "missing_targets":
        del ticks[2]["targets"]
    else:
        del ticks[2]
    plan = sample_ticks(ticks, max_age_ns=500_000_000)
    # The second control run starts on tick 3. Its grids on ticks 3 and
    # 8 must not use the fresh-but-pre-barrier image from tick 0.
    assert [[f.source["tick"] for f in s] for s in plan.segments] == [[0], [13]]
    assert plan.segments[1][0].source["head_image"]["path"] == "a-9.png"


def test_expiry_and_late_arrival_split_only_at_unusable_grids():
    ticks = [make_tick("a", k) for k in range(26)]
    for k, tick in enumerate(ticks):
        if k in (0, 15, 25):
            tick["head_image"].update(
                source_time_ns=tick["time_ns"], available_time_ns=tick["time_ns"]
            )
        elif k == 4:
            tick["head_image"]["clock_id"] = "unmapped"
        else:
            del tick["head_image"]
    ticks[15]["head_image"]["available_time_ns"] += 1
    plan = sample_ticks(ticks, camera_max_age_ns=100_000_000)
    assert [[f.source["tick"] for f in s] for s in plan.segments] == [[0, 5], [20, 25]]
    assert [
        f.source["camera_frames"]["head"]["source_tick"]
        for s in plan.segments
        for f in s
    ] == [0, 0, 15, 25]
    rejected = [e for e in plan.exclusions if e.get("scope") == "camera_reference"]
    assert [(e["camera"], e["tick"], e["reason"]) for e in rejected] == [
        ("head", 4, "image_clock")
    ]


def test_grid_before_first_decision_or_before_send_is_unlabelled():
    ticks = [make_tick("a", k) for k in range(16)]
    ticks[0]["decision_ns"] += 1
    ticks[10]["targets"]["left_arm"]["command"]["sent_time_ns"] = (
        ticks[10]["decision_ns"] + 1
    )
    plan = sample_ticks(ticks)
    assert [[f.source["tick"] for f in s] for s in plan.segments] == [[5], [15]]
    assert [(e["reason"], e["grid_time_ns"]) for e in plan.exclusions] == [
        ("decision_unavailable", ticks[0]["time_ns"]),
        ("command_not_yet_sent", ticks[10]["time_ns"]),
    ]


CAMERAS = ["head_left", "head_right", "head_center"]


def test_required_camera_cannot_reuse_another_eye_or_a_prior_episodes_frame():
    config = {
        **CONFIG,
        "head_image_shape": None,
        "fps": 10,
        "camera_max_age_ns": 101_000_000,
        "video_cameras": {c: [8, 12, 3] for c in CAMERAS[:2]},
    }
    records = []
    for ep, start in [("a", 0), ("b", 6)]:
        records.append({"type": "episode_start", "episode_id": ep, "task": ep})
        for k in range(start, start + 6):
            raw = make_tick(ep, k)
            image = raw.pop("head_image")
            raw["camera_frames"] = {c: {**image, "camera_id": c} for c in CAMERAS[:2]}
            if k == 6:
                raw["camera_frames"]["head_right"]["camera_id"] = "head_left"
            records.append(raw)
        records.append({"type": "episode_end", "episode_id": ep})
    plan = plan_episodes(records, ExportSchema(MANIFEST, config))
    assert [[f.source["tick"] for f in s] for s in plan.segments] == [[0, 5], [11]]
    assert [
        (e["scope"], e["camera"], e["tick"], e["reason"]) for e in plan.exclusions
    ] == [
        ("camera_reference", "head_right", 6, "image_camera_id"),
        ("output_grid", "head_right", 6, "image_camera_id"),
    ]


@pytest.fixture
def video_session(tmp_path):
    source = tmp_path / "recording"
    with SessionWriter(source, MANIFEST) as writer:
        for trial, (ep, last_tick) in enumerate([("a", 15), ("b", 5)]):
            writer.append({"type": "episode_start", "episode_id": ep, "task": ep})
            for k in range(last_tick + 1):
                raw = make_tick(ep, k)
                del raw["head_image"]
                if ep == "a" and k == 5:
                    raw["decision_ns"] += 1
                raw["camera_frames"] = {}
                images = {}
                for camera_index, (camera, phase) in enumerate(
                    zip(CAMERAS, (0, 1, 3), strict=True)
                ):
                    if k != 0 and k % 5 != phase:
                        continue
                    frame_id = f"{ep}/{k}/{camera}"
                    raw["camera_frames"][camera] = {
                        "path": f"{frame_id}.png",
                        "frame_id": frame_id,
                        "camera_id": camera,
                        "clock_id": "sim",
                        "source_time_ns": raw["time_ns"],
                        "available_time_ns": raw["time_ns"],
                    }
                    # High-frequency, distinct RGB patterns expose frame, eye and channel swaps.
                    rng = np.random.default_rng(1000 * trial + 10 * k + camera_index)
                    images[camera] = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
                writer.append(raw, rgb_images=images)
            writer.append({"type": "episode_end", "episode_id": ep})
    return source


def video_config(selected):
    config = {k: v for k, v in CONFIG.items() if k != "head_image_shape"}
    config.update(
        fps=10,
        camera_max_age_ns=100_000_000,
        video_cameras={c: [32, 48, 3] for c in selected},
    )
    return config


@pytest.mark.usefixtures("offline_loader")
@pytest.mark.parametrize("selected", [CAMERAS, ["head_right"]])
def test_local_video_loader_recovers_each_selected_source_frame(
    video_session, tmp_path, selected
):
    source, output = video_session, tmp_path / "dataset"
    before = file_bytes(source)
    receipt = convert(source, output, video_config(selected))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        "local/body-integration",
        root=output,
        video_backend="pyav",
        download_videos=False,
        token=False,
    )
    assert dataset.meta.info.codebase_version == "v3.0"
    assert set(dataset.meta.video_keys) == {f"observation.images.{c}" for c in selected}
    assert len(list((output / "videos").rglob("*.mp4"))) == len(selected)
    assert receipt["validation"] == {"episodes": 2, "frames": 6, "cpu_batch_size": 6}
    refs = [
        json.loads(line)
        for line in (output / "source_rows.jsonl").read_text().splitlines()
    ]
    _, records = read_session(source)
    # Each tuple describes an output grid independently of the plan.
    expected = [
        ("a", 0, 0, [0, 0, 0]),
        ("a", 5, 4, [0, 1, 3]),
        ("a", 10, 10, [10, 6, 8]),
        ("a", 15, 15, [15, 11, 13]),
        ("b", 0, 0, [0, 0, 0]),
        ("b", 5, 5, [5, 1, 3]),
    ]
    for idx, (ep, grid_tick, tick, camera_ticks) in enumerate(expected):
        row, ref = dataset[idx], refs[idx]
        native = records[ref["source_record_index"]]
        assert (native["episode_id"], native["tick"], ref["tick"]) == (ep, tick, tick)
        assert int(row["episode_index"]) == (0 if ep == "a" else 1)
        assert float(row["timestamp"]) == pytest.approx(grid_tick * 0.02)
        assert ref["grid_time_ns"] == PERIOD * (10 + grid_tick)
        assert ref["decision_ns"] == native["decision_ns"] <= ref["grid_time_ns"]
        assert row["action"].tolist() == [
            -20.5 - tick,
            20.5 + tick,
            -10.5 - tick,
            10.5 + tick,
        ]
        assert row["observation.state"].tolist() == [
            -20 - tick,
            20 + tick,
            -10 - tick,
            10 + tick,
        ]
        assert set(ref["camera_frames"]) == set(selected)
        for camera in selected:
            image_tick = camera_ticks[CAMERAS.index(camera)]
            camera_ref = ref["camera_frames"][camera]
            original = records[camera_ref["source_record_index"]]
            assert (
                original["episode_id"],
                original["tick"],
                camera_ref["source_tick"],
            ) == (ep, image_tick, image_tick)
            assert camera_ref["frame_id"] == f"{ep}/{image_tick}/{camera}"
            assert camera_ref["available_time_ns"] <= ref["decision_ns"]
            key = f"observation.images.{camera}"
            assert dataset.features[key]["dtype"] == "video"
            with Image.open(source / original["camera_frames"][camera]["path"]) as png:
                actual = row[key].permute(1, 2, 0).mul(255).round().numpy()
                np.testing.assert_array_equal(actual, np.asarray(png))
    assert before == file_bytes(source)


@pytest.mark.usefixtures("offline_loader")
def test_wrong_decoded_camera_prevents_publication(
    video_session, tmp_path, monkeypatch
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    read = LeRobotDataset.__getitem__

    def swapped_eye(dataset, index):
        row = read(dataset, index)
        if index == 1:
            row["observation.images.head_left"] = row["observation.images.head_right"]
        return row

    monkeypatch.setattr(LeRobotDataset, "__getitem__", swapped_eye)
    output = tmp_path / "swapped"
    with pytest.raises(
        ValueError, match=r"pixel mismatch for observation\.images\.head_left at row 1"
    ):
        convert(video_session, output, video_config(CAMERAS))
    assert not output.exists()
    assert not list(tmp_path.glob(".swapped-*"))


def strict_target(target, tick, arm, outcome="accepted"):
    command = target["command"]
    command["command_id"] = target["decision"]["command_id"]
    command.update(
        target_id=arm,
        attempt_tick=tick["tick"],
        outcome=outcome,
        sent_time_ns=tick["decision_ns"],
    )
    target["observed"].update(
        observed_time_ns=target["observed_time_ns"],
        available_time_ns=target["available_time_ns"],
        clock_id="sim",
        clock_epoch=0,
        validity="valid",
        origin="simulated_measurement",
    )
    target["command_result"] = {
        "command_id": target["decision"]["command_id"],
        "target_id": arm,
        "attempt_tick": tick["tick"],
        "time_ns": tick["time_ns"],
        "decision_ns": tick["decision_ns"],
        "attempted": outcome != "not_sent",
        "outcome": outcome,
        "reason": " injected" if outcome != "accepted" else "",
        "accepted_target": command["accepted_target"]
        if outcome == "accepted"
        else None,
        "command_space": command["command_space"],
        "sent_values": command["sent_values"] if outcome == "accepted" else None,
        "sent_time_ns": command.get("sent_time_ns"),
        "exception": {"type": "RuntimeError", "message": "ambiguous"}
        if outcome == "unknown"
        else None,
    }


def strict_ticks(count=3):
    ticks = [make_tick("a", k) for k in range(count)]
    for tick in ticks:
        for arm, target in tick["targets"].items():
            strict_target(target, tick, arm)
    return ticks


def strict_plan(ticks):
    schema = ExportSchema({**MANIFEST, "schema_version": 2, "clock_epoch": 0}, CONFIG)
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}, *ticks]
    records.append({"type": "episode_end", "episode_id": "a"})
    return plan_episodes(records, schema)


@pytest.mark.parametrize("outcome", ["rejected", "unknown", "not_sent"])
def test_strict_command_outcomes_are_not_normal_learning_labels(outcome):
    ticks = strict_ticks()
    strict_target(ticks[0]["targets"]["left_arm"], ticks[0], "left_arm", outcome)
    if outcome == "not_sent":
        ticks[0]["targets"]["left_arm"]["command"] = None
    plan = strict_plan(ticks)
    assert [f.source["tick"] for f in plan.segments[0]] == [1, 2]
    assert plan.exclusions[0]["reason"] == f"command_{outcome}"


def test_strict_state_times_and_clock_are_read_from_body_state_not_fabricated():
    ticks = strict_ticks()
    observed = ticks[0]["targets"]["left_arm"]["observed"]
    observed["observed_time_ns"] = ticks[0]["decision_ns"] + 1
    ticks[0]["targets"]["left_arm"]["observed_time_ns"] = observed["observed_time_ns"]
    plan = strict_plan(ticks)
    assert [f.source["tick"] for f in plan.segments[0]] == [1, 2]
    assert plan.exclusions[0]["reason"] == "state_unavailable"

    ticks = strict_ticks()
    observed = ticks[0]["targets"]["left_arm"]["observed"]
    observed["clock_id"] = "other_clock"
    plan = strict_plan(ticks)
    assert plan.exclusions[0]["reason"] == "state_clock"

    ticks = strict_ticks()
    target = ticks[0]["targets"]["left_arm"]
    target["observed_time_ns"] = target["observed"]["observed_time_ns"] + 1
    plan = strict_plan(ticks)
    assert plan.exclusions[0]["reason"] == "state_time_mismatch"


def test_strict_fault_tick_is_excluded_even_when_its_send_was_accepted():
    ticks = strict_ticks()
    ticks[0]["control_fault"] = {
        "operation": "advance",
        "exception_type": "RuntimeError",
        "message": "lost after acceptance",
    }
    plan = strict_plan(ticks)
    assert [f.source["tick"] for f in plan.segments[0]] == [1, 2]
    assert plan.exclusions[0]["reason"] == "control_fault"


def test_schema_v2_never_falls_back_to_legacy_command_or_state_provenance():
    ticks = strict_ticks()
    for tick in ticks:
        for target in tick["targets"].values():
            target.pop("command_result", None)
            for key in (
                "observed_time_ns",
                "available_time_ns",
                "clock_id",
                "clock_epoch",
                "validity",
            ):
                target["observed"].pop(key, None)
    schema = ExportSchema({**MANIFEST, "schema_version": 2, "clock_epoch": 0}, CONFIG)
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}, *ticks]
    records.append({"type": "episode_end", "episode_id": "a"})
    with pytest.raises(ValueError, match="command_result_required"):
        plan_episodes(records, schema)


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("observed_time_ns", "state_timing_required"),
        ("available_time_ns", "state_timing_required"),
        ("clock_id", "state_timing_required"),
        ("clock_epoch", "state_timing_required"),
        ("validity", "state_timing_required"),
        ("origin", "state_timing_required"),
    ],
)
def test_schema_v2_requires_complete_nested_measurement_metadata(key, reason):
    ticks = strict_ticks()
    for tick in ticks:
        for target in tick["targets"].values():
            target["observed"].pop(key, None)
    schema = ExportSchema({**MANIFEST, "schema_version": 2, "clock_epoch": 0}, CONFIG)
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}, *ticks]
    records.append({"type": "episode_end", "episode_id": "a"})
    with pytest.raises(ValueError, match=reason):
        plan_episodes(records, schema)


def test_schema_v2_rejects_nonmeasurement_state_origin():
    ticks = strict_ticks()
    for tick in ticks:
        for target in tick["targets"].values():
            target["observed"]["origin"] = "accepted_target"
    schema = ExportSchema({**MANIFEST, "schema_version": 2, "clock_epoch": 0}, CONFIG)
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}, *ticks]
    records.append({"type": "episode_end", "episode_id": "a"})
    with pytest.raises(ValueError, match="state_origin"):
        plan_episodes(records, schema)


def test_schema_v2_requires_a_real_accepted_send_result():
    ticks = strict_ticks()
    result = ticks[0]["targets"]["left_arm"]["command_result"]
    result["attempted"] = False
    plan = strict_plan(ticks)
    assert plan.exclusions[0]["reason"] == "command_result_mismatch"
    ticks = strict_ticks()
    result = ticks[0]["targets"]["left_arm"]["command_result"]
    result["sent_time_ns"] = None
    ticks[0]["targets"]["left_arm"]["command"]["sent_time_ns"] = None
    plan = strict_plan(ticks)
    assert plan.exclusions[0]["reason"] == "command_time_invalid"

    ticks = strict_ticks()
    ticks[0]["targets"]["left_arm"]["command"].pop("sent_time_ns")
    plan = strict_plan(ticks)
    assert plan.exclusions[0]["reason"] == "command_result_mismatch"


def test_schema_v2_clock_epoch_is_an_integer_generation():
    ticks = strict_ticks()
    ticks[0]["targets"]["left_arm"]["observed"]["clock_epoch"] = False
    plan = strict_plan(ticks)
    assert plan.exclusions[0]["reason"] == "state_clock_epoch"


def test_schema_v1_may_use_the_legacy_target_time_fields():
    ticks = [make_tick("a", k) for k in range(2)]
    schema = ExportSchema(MANIFEST, CONFIG)
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}, *ticks]
    records.append({"type": "episode_end", "episode_id": "a"})
    plan = plan_episodes(records, schema)
    assert sum(len(segment) for segment in plan.segments) == 2


WEIGHTED = {**CONFIG, "fusion_weight_operators": ["B", "A"]}


def test_fusion_weights_follow_config_order_from_each_selected_tick():
    ticks = [make_tick("a", k) for k in range(11)]
    for tick in ticks:
        del tick["head_image"]
    config = {k: v for k, v in WEIGHTED.items() if k != "head_image_shape"}
    schema = ExportSchema(MANIFEST, {**config, "fps": 10})
    assert schema.features["fusion.weights"] == {
        "dtype": "float32",
        "shape": (4,),
        "names": ["right_arm.B", "right_arm.A", "left_arm.B", "left_arm.A"],
    }
    records = [
        {"type": "episode_start", "episode_id": "a", "task": "t"},
        *ticks,
        {"type": "episode_end", "episode_id": "a"},
    ]
    plan = plan_episodes(records, schema)
    frames = [frame for segment in plan.segments for frame in segment]
    assert [f.source["tick"] for f in frames] == [0, 5, 10]
    for frame in frames:
        targets = records[frame.source["source_record_index"]]["targets"]
        recorded = {arm: targets[arm]["decision"]["weights"] for arm in ARMS}
        assert frame.weights is not None
        assert frame.weights.dtype == np.float32
        assert frame.weights.tolist() == [
            np.float32(recorded["right_arm"]["B"]),
            np.float32(recorded["right_arm"]["A"]),
            np.float32(recorded["left_arm"]["B"]),
            np.float32(recorded["left_arm"]["A"]),
        ]
        for arm in ARMS:
            traced = frame.source["arms"][arm]["fusion_weights"]
            assert list(traced) == ["B", "A"]
            assert traced == recorded[arm]


def test_fusion_weights_support_any_configured_operator_set():
    ticks = [make_tick("a", k) for k in range(2)]
    for tick in ticks:
        for arm in ARMS:
            tick["targets"][arm]["decision"]["weights"] = {"A": 0.5, "B": 0.3, "C": 0.2}
    config = {**CONFIG, "arm_ids": ["left_arm"], "joint_names": {"left_arm": ["base"]}}
    config.update(fusion_weight_operators=["C", "A", "B"])
    config.pop("head_image_shape")
    manifest = {**MANIFEST, "joint_names": {"left_arm": ["base"], "right_arm": []}}
    for tick in ticks:
        tick["targets"]["left_arm"]["observed"]["joint_positions"] = [tick["tick"]]
        tick["targets"]["left_arm"]["command"]["sent_values"] = [tick["tick"]]
    schema = ExportSchema(manifest, config)
    assert schema.features["fusion.weights"]["names"] == [
        "left_arm.C",
        "left_arm.A",
        "left_arm.B",
    ]
    records = [{"type": "episode_start", "episode_id": "a", "task": "t"}, *ticks]
    records.append({"type": "episode_end", "episode_id": "a"})
    (segment,) = plan_episodes(records, schema).segments
    assert len(segment) == 2
    for frame in segment:
        assert frame.weights is not None
        assert frame.weights.tolist() == [
            np.float32(0.2),
            np.float32(0.5),
            np.float32(0.3),
        ]


def test_fusion_weight_operator_config_is_validated():
    assert "fusion.weights" not in ExportSchema(MANIFEST, CONFIG).features
    for operators in ([], ["A", "A"], "A", [""]):
        with pytest.raises(ValueError, match="fusion_weight_operators"):
            ExportSchema(MANIFEST, {**CONFIG, "fusion_weight_operators": operators})


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ("no_weights", "fusion_weights_missing"),
        ("not_a_mapping", "fusion_weights_missing"),
        ("missing_operator", "fusion_weights_missing"),
        ("null_value", "fusion_weights_invalid"),
        ("boolean_value", "fusion_weights_invalid"),
        ("nonfinite_value", "fusion_weights_invalid"),
        ("negative_value", "fusion_weights_invalid"),
    ],
)
def test_missing_fusion_weight_evidence_splits_instead_of_filling(problem, reason):
    ticks = [make_tick("a", k) for k in range(3)]
    decision = ticks[1]["targets"]["left_arm"]["decision"]
    if problem == "no_weights":
        del decision["weights"]
    elif problem == "not_a_mapping":
        decision["weights"] = [0.5, 0.5]
    elif problem == "missing_operator":
        del decision["weights"]["B"]
    else:
        decision["weights"]["B"] = {
            "null_value": None,
            "boolean_value": True,
            "nonfinite_value": float("nan"),
            "negative_value": -0.25,
        }[problem]
    plan = sample_ticks(ticks, fps=50, fusion_weight_operators=["A", "B"])
    assert [[f.source["tick"] for f in s] for s in plan.segments] == [[0], [2]]
    assert [(e["tick"], e["reason"], e["arm"]) for e in plan.exclusions] == [
        (1, reason, "left_arm")
    ]
    # Without the setting, the same ticks remain one segment as before.
    unweighted = sample_ticks(ticks, fps=50)
    assert [[f.source["tick"] for f in s] for s in unweighted.segments] == [[0, 1, 2]]
    assert all(f.weights is None for f in unweighted.segments[0])
    assert all(
        "fusion_weights" not in a
        for a in unweighted.segments[0][1].source["arms"].values()
    )


def test_unconfigured_recorded_operator_fails_conversion():
    ticks = [make_tick("a", k) for k in range(2)]
    ticks[1]["targets"]["right_arm"]["decision"]["weights"]["C"] = 0.0
    with pytest.raises(ValueError, match=r"a/1/right_arm include unconfigured.*'C'"):
        sample_ticks(ticks, fps=50, fusion_weight_operators=["A", "B"])


@pytest.mark.usefixtures("offline_loader")
def test_official_loader_recovers_fusion_weights_and_their_source(session, tmp_path):
    output = tmp_path / "weighted"
    receipt = convert(session, output, WEIGHTED)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset("local/body-integration", root=output)
    assert dataset.features["fusion.weights"]["names"] == [
        "right_arm.B",
        "right_arm.A",
        "left_arm.B",
        "left_arm.A",
    ]
    assert receipt["validation"]["frames"] == len(dataset) == 7
    rows = [
        json.loads(line)
        for line in (output / "source_rows.jsonl").read_text().splitlines()
    ]
    _, records = read_session(session)
    for index, ref in enumerate(rows):
        original = records[ref["source_record_index"]]
        assert (original["episode_id"], original["tick"]) == (
            ref["episode_id"],
            ref["tick"],
        )
        expected = []
        for arm in ("right_arm", "left_arm"):
            recorded = original["targets"][arm]["decision"]["weights"]
            assert ref["arms"][arm]["fusion_weights"] == {
                "B": recorded["B"],
                "A": recorded["A"],
            }
            expected.extend((recorded["B"], recorded["A"]))
        np.testing.assert_array_equal(
            dataset[index]["fusion.weights"].numpy(),
            np.asarray(expected, dtype=np.float32),
        )


@pytest.mark.usefixtures("offline_loader")
def test_wrong_reloaded_fusion_weights_prevent_publication(
    session, tmp_path, monkeypatch
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    read = LeRobotDataset.__getitem__

    def swapped_operators(dataset, index):
        row = read(dataset, index)
        if index == 2:
            row["fusion.weights"] = row["fusion.weights"].flip(0)
        return row

    monkeypatch.setattr(LeRobotDataset, "__getitem__", swapped_operators)
    output = tmp_path / "swapped"
    with pytest.raises(ValueError, match=r"fusion\.weights mismatch at row 2"):
        convert(session, output, WEIGHTED)
    assert not output.exists()
