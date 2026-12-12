"""Append-only research sessions with an explicit completion receipt.

Records and manifest values are JSON data (dataclass instances are also accepted).
The recording thread can encode RGB snapshots or seal already published image files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from types import TracebackType
from typing import BinaryIO, Self

import numpy as np

_FORMAT = "body-integration-session/1"


@dataclass(frozen=True)
class PendingRGB:
    """Reserved RGB bytes and exclusive ownership of a renderer result."""

    nbytes: int
    result: Future[tuple[dict[str, np.ndarray], int, int]]


class SessionError(RuntimeError):
    """An incomplete or invalid recording cannot be consumed for standard replay."""


def _json_value(value: object) -> bool:
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_value(v) for k, v in value.items())
    if isinstance(value, list):
        return all(_json_value(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int))


def validate_metadata(value: object, field: str = "metadata") -> None:
    """Reject values that cannot round-trip as a JSON object with string keys."""
    if not isinstance(value, dict) or not _json_value(value):
        raise ValueError(
            f"{field} must be a JSON object with string keys and finite values"
        )


def _default(value: object) -> dict:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Unsupported recording value: {type(value).__name__}")


def _encode(value: dict) -> bytes:
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return (
        json.dumps(
            value,
            default=_default,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _object(data: bytes) -> dict:
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object")
    return obj


def _publish_status(path: Path, status: dict) -> None:
    pending = path / "status.partial"
    with pending.open("xb") as stream:
        stream.write(_encode({"format": _FORMAT, **status}))
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path / "status.json")


def _image_location(session: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("Empty or invalid image path")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid session image path: {name!r}")
    path = (session / relative).resolve()
    if session.resolve() not in path.parents:
        raise ValueError(f"Invalid session image path: {name!r}")
    return path


def session_image_path(session: Path, name: str) -> Path:
    """Resolve an existing regular file confined to the session directory."""
    path = _image_location(session, name)
    if not path.is_file():
        raise ValueError(f"Missing session image: {name!r}")
    return path


def _image_names(record: dict) -> set[str]:
    frames = record.get("camera_frames", {})
    if not isinstance(frames, dict):
        raise TypeError("Expected camera frames keyed by camera ID")
    names = {frame["path"] for frame in frames.values()}
    if record.get("head_image") is not None:
        names.add(record["head_image"]["path"])
    return names


def _image_digest(session: Path, name: str) -> str:
    with session_image_path(session, name).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Episodes:
    def __init__(self) -> None:
        self.active: str | None = None
        self.seen: set[str] = set()

    def accept(self, record: dict) -> None:
        kind = record.get("type")
        if not isinstance(kind, str) or not kind:
            raise ValueError("Missing record type")
        if kind == "episode_start":
            eid = record.get("episode_id")
            if (
                not isinstance(eid, str)
                or not eid
                or self.active is not None
                or eid in self.seen
            ):
                raise ValueError(f"Invalid episode start: {eid!r}")
            self.active = eid
            self.seen.add(eid)
        elif kind in ("tick", "episode_end", "annotation"):
            if self.active is None or record.get("episode_id") != self.active:
                raise ValueError(f"{kind} outside its episode")
            if kind == "episode_end":
                self.active = None


class SessionWriter:
    """Snapshot and enqueue a record without waiting for disk or queue space.

    The first lost required record poisons the session, even if append's caller
    catches the exception. The submitted and written counts bound its missing tail.
    """

    def __init__(
        self,
        path: Path,
        manifest: dict,
        *,
        queue_capacity: int = 256,
        max_record_bytes: int = 1024 * 1024,
        max_pending_image_bytes: int = 64 * 1024 * 1024,
        drain_timeout_s: float = 10.0,
        sealed_files: dict[str, bytes] | None = None,
    ):
        if min(queue_capacity, max_record_bytes, max_pending_image_bytes) < 1:
            raise ValueError("Recording capacity and record size must be positive")
        if not math.isfinite(drain_timeout_s) or drain_timeout_s <= 0:
            raise ValueError("A finite positive drain deadline is required")
        self.path = Path(path)
        if "metadata" in manifest:
            validate_metadata(manifest["metadata"])
        self._clock_id = manifest.get("clock_id")
        self._manifest = _encode(manifest)
        self._capacity = queue_capacity
        self._max_bytes = max_record_bytes
        self._image_limit = max_pending_image_bytes
        self._pending_image_bytes = 0
        self._timeout = drain_timeout_s
        # One extra slot guarantees that close can always enqueue the sentinel.
        self._queue: Queue[tuple[bytes, dict[str, np.ndarray] | PendingRGB] | None] = (
            Queue(queue_capacity + 1)
        )
        self._lock = Lock()
        self._abort = Event()
        self._worker = Thread(target=self._drain, name="session-writer", daemon=True)
        self._active = False
        self._failure: str | None = None
        self._submitted = 0
        self._written = 0
        self._digest = hashlib.sha256()
        self._images: dict[str, str] = {}
        self._artifacts: dict[str, str] = {}
        self._sealed_files: dict[str, bytes] = {}
        for name, data in sorted((sealed_files or {}).items()):
            _image_location(self.path, name)
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError("Sealed provenance files must be bytes")
            owned = bytes(data)
            self._sealed_files[name] = owned
            self._artifacts[name] = hashlib.sha256(owned).hexdigest()
        self._episodes = _Episodes()

    def __enter__(self) -> Self:
        self.path.mkdir(parents=True, exist_ok=False)
        _publish_status(self.path, {"status": "recording"})
        with (self.path / "manifest.json").open("xb") as stream:
            stream.write(self._manifest)
            stream.flush()
            os.fsync(stream.fileno())
        for name, data in sorted(self._sealed_files.items()):
            destination = _image_location(self.path, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        self._worker.start()
        self._active = True
        return self

    def append(
        self,
        record: dict,
        *,
        rgb_images: dict[str, np.ndarray] | PendingRGB | None = None,
    ) -> None:
        """Own a copy of the record and any RGB arrays keyed by its camera IDs."""
        with self._lock:
            if not self._active:
                raise SessionError("Session writer is closed")
            if self._failure:
                raise SessionError(self._failure)
            self._submitted += 1
            try:
                if self._queue.qsize() >= self._capacity:
                    raise ValueError("Required recording queue is full")
                if (
                    record.get("type") in ("episode_start", "episode_end")
                    and "metadata" in record
                ):
                    validate_metadata(record["metadata"])
                if record.get("type") == "annotation":
                    for key in ("name", "clock_id"):
                        value = record.get(key)
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(f"An annotation needs a nonempty {key}")
                    if type(record.get("time_ns")) is not int:
                        raise ValueError("An annotation needs integer time_ns")
                    validate_metadata(record.get("data"), "annotation data")
                line = _encode(record)
                if len(line) > self._max_bytes:
                    raise ValueError("Record exceeds max_record_bytes")
                if isinstance(rgb_images, PendingRGB):
                    self._reserve_rgb(rgb_images.nbytes)
                    images = rgb_images
                else:
                    images = self._copy_rgb(record, rgb_images) if rgb_images else {}
                self._queue.put_nowait((line, images))
            except Exception as exc:
                self._failure = str(exc)
                raise SessionError(self._failure) from exc

    def annotate(
        self,
        episode_id: str,
        name: str,
        data: dict,
        *,
        time_ns: int,
        clock_id: str | None = None,
    ) -> None:
        """Record experiment-specific data at its source time during an episode."""
        self.append(
            {
                "type": "annotation",
                "episode_id": episode_id,
                "name": name,
                "time_ns": time_ns,
                "clock_id": self._clock_id if clock_id is None else clock_id,
                "data": data,
            }
        )

    def _reserve_rgb(self, size: int) -> None:
        if size <= 0 or self._pending_image_bytes + size > self._image_limit:
            raise ValueError("Required images exceed the recording byte budget")
        self._pending_image_bytes += size

    @staticmethod
    def _rgb_paths(record: dict, rgb: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        frames = record.get("camera_frames", {})
        if set(frames) != set(rgb):
            raise ValueError("RGB data must match the referenced camera frames")
        by_path = {frames[key]["path"]: image for key, image in rgb.items()}
        if len(by_path) != len(rgb):
            raise ValueError("RGB cameras must have distinct image paths")
        if any(
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape) < 1
            for image in by_path.values()
        ):
            raise ValueError("Expected nonempty H x W x 3 RGB uint8 images")
        return by_path

    def _copy_rgb(
        self, record: dict, rgb: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        by_path = self._rgb_paths(record, rgb)
        self._reserve_rgb(sum(image.nbytes for image in by_path.values()))
        return {name: image.copy(order="C") for name, image in by_path.items()}

    def _resolve_rgb(
        self, line: bytes, pending: PendingRGB
    ) -> tuple[bytes, dict[str, np.ndarray]]:
        rgb, start, end = pending.result.result()
        record = _object(line)
        images = self._rgb_paths(record, rgb)
        if sum(image.nbytes for image in images.values()) != pending.nbytes:
            raise ValueError("Rendered images differ from reserved RGB size")
        record["host_render_interval_ns"] = [start, end]
        line = _encode(record)
        if len(line) > self._max_bytes:
            raise ValueError("Record exceeds max_record_bytes")
        return line, images

    def _write_png(self, name: str, rgb: np.ndarray) -> None:
        from PIL import Image

        destination = _image_location(self.path, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as png:
            Image.fromarray(rgb).save(png, format="PNG", compress_level=1)

    def _write_rgb(
        self, images: dict[str, np.ndarray], encoders: ThreadPoolExecutor
    ) -> None:
        if len(images) == 1:
            self._write_png(*next(iter(images.items())))
        else:
            # Only parallelize views of one tick. Propagate errors before publishing it.
            for _ in encoders.map(self._write_png, images.keys(), images.values()):
                pass
        with self._lock:
            self._pending_image_bytes -= sum(image.nbytes for image in images.values())

    def _write_record(self, stream: BinaryIO, line: bytes) -> None:
        stream.write(line)
        stream.flush()  # A process crash leaves complete lines available for inspection.
        self._written += 1
        self._digest.update(line)
        record = _object(line)
        self._episodes.accept(record)
        for name in _image_names(record):
            if name not in self._images:
                self._images[name] = _image_digest(self.path, name)

    def _drain(self) -> None:
        try:
            with (
                (self.path / "records.jsonl").open("xb") as stream,
                ThreadPoolExecutor(
                    max_workers=3, thread_name_prefix="session-png"
                ) as encoders,
            ):
                while not self._abort.is_set():
                    item = self._queue.get()
                    if item is None:
                        break
                    line, images = item
                    if isinstance(images, PendingRGB):
                        line, images = self._resolve_rgb(line, images)
                    if images:
                        self._write_rgb(images, encoders)
                    self._write_record(stream, line)
                    del item, images
                os.fsync(stream.fileno())
        except BaseException as exc:  # noqa: BLE001 - a dead writer must invalidate the receipt.
            with self._lock:
                self._failure = (
                    self._failure or f"Recording failed: {type(exc).__name__}: {exc}"
                )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        with self._lock:
            self._active = False
            self._queue.put_nowait(None)
        self._worker.join(self._timeout)
        failure = self._failure
        if self._worker.is_alive():
            self._abort.set()
            failure = failure or "Recording drain deadline exceeded"
        elif self._episodes.active is not None and exc is None:
            failure = failure or f"Unclosed episode: {self._episodes.active!r}"
        receipt = {"submitted": self._submitted, "written": self._written}
        if failure or exc is not None:
            interrupted = not failure and isinstance(
                exc, (KeyboardInterrupt, SystemExit)
            )
            _publish_status(
                self.path,
                {
                    **receipt,
                    "status": "interrupted" if interrupted else "invalid",
                    "reason": failure or f"{type(exc).__name__}: {exc}",
                },
            )
            if failure:
                if exc is None:
                    raise SessionError(failure)
                exc.add_note(failure)
            return

        _publish_status(
            self.path,
            {
                **receipt,
                "status": "complete",
                "manifest_sha256": hashlib.sha256(self._manifest).hexdigest(),
                "records_sha256": self._digest.hexdigest(),
                "images_sha256": self._images,
                "artifacts_sha256": self._artifacts,
            },
        )


def recover_records(path: Path) -> Iterator[dict]:
    """Yield the parseable, newline-terminated prefix without certifying integrity."""
    with (path / "records.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                return
            try:
                record = _object(line)
            except (UnicodeError, ValueError, TypeError):
                return
            yield record


def _declared_provenance_artifacts(manifest: dict) -> dict[str, tuple[str, int | None]]:
    provenance = manifest.get("dataflow_provenance")
    if provenance is None:
        return {}
    if not isinstance(provenance, dict):
        raise TypeError("dataflow provenance must be an object")
    raw = provenance.get("artifacts", [])
    if not isinstance(raw, list):
        raise TypeError("dataflow provenance artifacts must be a list")
    declared: dict[str, tuple[str, int | None]] = {}
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TypeError(f"provenance artifact {index} must be an object")
        name = item.get("path")
        digest = item.get("sha256")
        size = item.get("size_bytes")
        if not isinstance(name, str) or not name:
            raise ValueError(f"provenance artifact {index} needs a path")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"provenance artifact {name!r} needs a SHA-256 hex digest")
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError(f"provenance artifact {name!r} has invalid size_bytes")
        if name in declared:
            raise ValueError(f"duplicate provenance artifact {name!r}")
        declared[name] = (digest, size)
    node_sources = provenance.get("node_sources", [])
    if not isinstance(node_sources, list):
        raise TypeError("dataflow node_sources must be a list")
    for source in node_sources:
        if not isinstance(source, dict):
            raise TypeError("dataflow node source must be an object")
        name = source.get("artifact")
        if name is None and source.get("capture") != "sealed":
            continue
        if not isinstance(name, str) or name not in declared:
            raise ValueError(f"Node source references an undeclared artifact: {name!r}")
        digest, size = declared[name]
        if source.get("sha256", digest) != digest:
            raise ValueError(f"Node source checksum differs from artifact: {name!r}")
        if size is not None and source.get("size_bytes", size) != size:
            raise ValueError(f"Node source size differs from artifact: {name!r}")
    return declared


def read_session(path: Path) -> tuple[dict, list[dict]]:
    """Verify all source bytes before making any records available for replay."""
    path = Path(path)
    try:
        status = _object((path / "status.json").read_bytes())
        if status.get("format") != _FORMAT:
            raise SessionError("Unknown session format")
        if status.get("status") != "complete":
            raise SessionError(
                f"Session is {status.get('status')!r}: {status.get('reason', '')}"
            )
        data = (path / "manifest.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != status["manifest_sha256"]:
            raise SessionError("Manifest checksum mismatch")
        manifest = _object(data)
        digest = hashlib.sha256()
        images: set[str] = set()
        records = []
        with (path / "records.jsonl").open("rb") as stream:
            for line in stream:
                digest.update(line)
                if not line.endswith(b"\n"):
                    raise SessionError("Truncated record")
                record = _object(line)
                images.update(_image_names(record))
                records.append(record)
        if not (len(records) == status["written"] == status["submitted"]):
            raise SessionError("Record count mismatch")
        if digest.hexdigest() != status["records_sha256"]:
            raise SessionError("Record checksum mismatch")
        if {name: _image_digest(path, name) for name in images} != status[
            "images_sha256"
        ]:
            raise SessionError("Image checksum mismatch")
        artifacts = status.get("artifacts_sha256", {})
        if not isinstance(artifacts, dict):
            raise SessionError("Artifact checksum mismatch")
        actual_artifacts = {name: _image_digest(path, name) for name in artifacts}
        if actual_artifacts != artifacts:
            raise SessionError("Artifact checksum mismatch")
        declared = _declared_provenance_artifacts(manifest)
        for name, (expected_digest, expected_size) in declared.items():
            if artifacts.get(name) != expected_digest:
                raise SessionError(
                    f"Artifact receipt missing or inconsistent: {name!r}"
                )
            if (
                expected_size is not None
                and session_image_path(path, name).stat().st_size != expected_size
            ):
                raise SessionError(f"Artifact size mismatch: {name!r}")
        return manifest, records
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SessionError(f"Invalid session at {path}: {exc}") from exc
