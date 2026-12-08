import hashlib
import json
import shutil
from pathlib import Path

from body_integration_toolkit.recording import read_session


def write_sealed_copy(source: Path, destination: Path, mutate) -> Path:
    shutil.copytree(source, destination)
    records = [
        json.loads(line)
        for line in (destination / "records.jsonl").read_text().splitlines()
    ]
    mutate(records)
    data = b"".join(
        (
            json.dumps(
                record,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
        for record in records
    )
    (destination / "records.jsonl").write_bytes(data)
    status = json.loads((destination / "status.json").read_text())
    referenced_images = set()
    for record in records:
        frames = record.get("camera_frames")
        if isinstance(frames, dict):
            referenced_images.update(
                frame["path"]
                for frame in frames.values()
                if isinstance(frame, dict) and isinstance(frame.get("path"), str)
            )
        head = record.get("head_image")
        if isinstance(head, dict) and isinstance(head.get("path"), str):
            referenced_images.add(head["path"])
    status.update(
        written=len(records),
        submitted=len(records),
        records_sha256=hashlib.sha256(data).hexdigest(),
        images_sha256={
            name: digest
            for name, digest in status.get("images_sha256", {}).items()
            if name in referenced_images
        },
    )
    (destination / "status.json").write_text(
        json.dumps(status, allow_nan=False, separators=(",", ":")) + "\n"
    )
    read_session(destination)
    return destination
