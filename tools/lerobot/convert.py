"""Offline LeRobotDataset v3 export. Run in the pinned tools/lerobot environment."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from export_plan import (
    WEIGHTS_KEY,
    Camera,
    ExportSchema,
    Frame,
    Plan,
    plan_episodes,
)
from PIL import Image
from research_metadata import _session_end, research_metadata

from body_integration_toolkit.recording import read_session, session_image_path

_REPO_ID = "local/body-integration"


def _rgb(source: Path, frame: Frame, camera: Camera, hashes: dict) -> Image.Image:
    name = frame.source["camera_frames"][camera.name]["path"]
    data = session_image_path(source, name).read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"Source image changed during conversion: {name}")
    with Image.open(io.BytesIO(data)) as image:
        if (
            image.format != "PNG"
            or image.mode != "RGB"
            or (image.height, image.width, 3) != camera.shape
        ):
            raise ValueError(f"Expected an RGB PNG of shape {camera.shape} at {name}")
        return image.copy()


def _verify(
    dataset, plan: Plan, schema: ExportSchema, source: Path, image_hashes: dict
) -> dict:
    import torch
    from torch.utils.data import DataLoader

    total = sum(len(episode) for episode in plan.segments)
    if (
        dataset.meta.info.codebase_version,
        dataset.fps,
        dataset.num_episodes,
        len(dataset),
    ) != ("v3.0", schema.fps, len(plan.segments), total):
        raise ValueError(
            "Official loader returned different format, FPS or sample counts"
        )
    for key, feature in schema.features.items():
        actual = dataset.features[key]
        if (actual["dtype"], tuple(actual["shape"]), actual["names"]) != (
            feature["dtype"],
            feature["shape"],
            feature["names"],
        ):
            raise ValueError(f"Official loader feature mismatch: {key}")

    index = 0
    for episode_index, segment in enumerate(plan.segments):
        for frame_index, frame in enumerate(segment):
            row = dataset[index]
            if (
                int(row["episode_index"]),
                int(row["frame_index"]),
                row["task"],
                float(row["timestamp"]),
            ) != (
                episode_index,
                frame_index,
                frame.task,
                float(np.float32(frame_index / schema.fps)),
            ):
                raise ValueError(
                    f"Official loader episode/timestamp mismatch at row {index}"
                )
            numeric = [("observation.state", frame.state), ("action", frame.action)]
            if WEIGHTS_KEY in schema.features:
                if frame.weights is None:
                    raise ValueError(f"Missing fusion weights at row {index}")
                numeric.append((WEIGHTS_KEY, frame.weights))
            for key, expected in numeric:
                if row[key].dtype != torch.float32 or not np.array_equal(
                    row[key].numpy(), expected
                ):
                    raise ValueError(f"Official loader {key} mismatch at row {index}")
            for camera in schema.cameras:
                expected_rgb = _rgb(source, frame, camera, image_hashes)
                image = row[camera.key]
                if image.dtype != torch.float32 or not np.array_equal(
                    image.permute(1, 2, 0).mul(255).round().numpy(),
                    np.asarray(expected_rgb),
                ):
                    raise ValueError(
                        f"Official loader pixel mismatch for {camera.key} at row {index}"
                    )
            index += 1
    size = min(8, total)
    batch = next(iter(DataLoader(dataset, batch_size=size, num_workers=0)))
    if any(
        batch[key].shape[0] != size or batch[key].device.type != "cpu"
        for key in schema.features
    ):
        raise ValueError("Official loader could not build the expected CPU batch")
    return {"episodes": len(plan.segments), "frames": total, "cpu_batch_size": size}


def _write_and_check(
    staging: Path, source: Path, schema: ExportSchema, plan: Plan, hashes: dict
) -> dict:
    # The CLI is an offline process. Set both flags before loading Hugging Face.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    use_videos = any(camera.storage == "video" for camera in schema.cameras)
    # RGB planes and lossless AV1 preserve camera and frame identity at pixel precision.
    encoder = (
        RGBEncoderConfig(
            vcodec="libaom-av1", pix_fmt="gbrp", crf=0, extra_options={"cpu-used": "8"}
        )
        if use_videos
        else None
    )
    writer = LeRobotDataset.create(
        repo_id=_REPO_ID,
        root=staging,
        fps=schema.fps,
        features=schema.features,
        use_videos=use_videos,
        rgb_encoder=encoder,
        video_backend="pyav",
    )
    try:
        with (staging / "source_rows.jsonl").open("x", encoding="utf-8") as refs:
            for episode_index, segment in enumerate(plan.segments):
                for frame_index, frame in enumerate(segment):
                    row = {
                        "observation.state": frame.state,
                        "action": frame.action,
                        "task": frame.task,
                    }
                    if frame.weights is not None:
                        row[WEIGHTS_KEY] = frame.weights
                    for camera in schema.cameras:
                        row[camera.key] = _rgb(source, frame, camera, hashes)
                    writer.add_frame(row)
                    ref = {
                        "episode_index": episode_index,
                        "frame_index": frame_index,
                        **frame.source,
                    }
                    refs.write(
                        json.dumps(ref, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                writer.save_episode(parallel_encoding=False)
    finally:
        writer.finalize()
    loaded = LeRobotDataset(
        _REPO_ID, root=staging, download_videos=False, video_backend="pyav", token=False
    )
    return _verify(loaded, plan, schema, source, hashes)


def convert(source: Path, destination: Path, config: dict) -> dict:
    """Create a new local dataset and verify every row against its source."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if destination.resolve().is_relative_to(source):
        raise ValueError("Output must be outside the source session")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    manifest, records = read_session(source)
    receipt_bytes = (source / "status.json").read_bytes()
    hashes = json.loads(receipt_bytes)["images_sha256"]
    schema = ExportSchema(manifest, config)
    plan = plan_episodes(records, schema)
    research = research_metadata(manifest, records, plan)
    session_end = _session_end(records)
    del records

    receipt = {
        "format": "body-integration-export/1",
        "lerobot_version": version("lerobot"),
        "converter_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "convert.py",
                "export_plan.py",
                "research_metadata.py",
                "uv.lock",
            )
        },
        "source": {
            "directory": source.name,
            "session_id": manifest.get("session_id"),
            "clock_id": schema.clock,
            "period_ns": schema.period,
            "status_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        },
        "config": config,
        "source_episodes": plan.source_episodes,
        "session_end": session_end,
        "exclusions": plan.exclusions,
        "decimated_ticks": plan.decimated_ticks,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as temp:
        staging = Path(temp) / "dataset"
        receipt["validation"] = _write_and_check(staging, source, schema, plan, hashes)
        if research is not None:
            metadata_path = staging / "meta/research.json"
            with metadata_path.open("x", encoding="utf-8") as stream:
                json.dump(research, stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
            receipt["research_metadata"] = "meta/research.json"
        (staging / "conversion.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        staging.rename(destination)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="完結した研究ログからローカルの LeRobotDataset v3.0 を生成・検証します．"
    )
    parser.add_argument("source", type=Path, help="研究セッションのディレクトリ")
    parser.add_argument("destination", type=Path, help="新規データセットの出力先")
    parser.add_argument("--config", type=Path, required=True, help="変換設定 JSON")
    args = parser.parse_args()
    result = convert(
        args.source, args.destination, json.loads(args.config.read_bytes())
    )
    print(json.dumps(result["validation"]))


if __name__ == "__main__":
    main()
