"""Shared motion-capture stream frames and the single Motive receiver source.

Motive (NatNet) delivers every rigid body of every participant in one frame
with one frame number. One ``mocap_source`` node therefore receives the stream
once and fans the complete frame out as ``mocap_frame`` messages; each
participant's mocap teleoperator extracts only its own targets. Receiving at a
single place gives all participants the same frame-number synchronisation
evidence, the same receiver arrival time and simultaneous epoch changes when
the shared system restarts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from importlib import import_module
from math import isfinite
from time import monotonic_ns, time_ns
from typing import Any, Protocol, cast

from ..contracts import Pose
from ..workflow.messages import WORKFLOW_SCHEMA_VERSION, WorkflowMessageError
from .pose_envelope import RECEIVE_CLOCK_ID

MOCAP_FRAME_MESSAGE = "mocap_frame"
MOTIVE_TIME_CLOCK_ID = "motive_timestamp"
MOTIVE_CLIENT_MODULE = "optitrack_motive_client"


class MocapStreamError(ValueError):
    """A mocap frame is malformed or violates the shared stream contract."""


class MocapRuntimeUnavailable(RuntimeError):
    """The optional Motive client runtime is not installed or not configured."""


def _int(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise MocapStreamError(f"{name} must be an integer >= {minimum}")
    return value


def _optional_int(value: object, name: str) -> int | None:
    return None if value is None else _int(value, name)


@dataclass(frozen=True)
class RigidBodyState:
    """One rigid body inside one Motive frame.

    A body that Motive reports as not tracked carries no pose; consumers must
    treat it as missing instead of reusing an earlier pose.
    """

    rigid_body_id: int
    name: str | None
    pose: Pose | None
    tracking_valid: bool
    mean_error_m: float | None = None

    def __post_init__(self) -> None:
        _int(self.rigid_body_id, "rigid_body_id")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise MocapStreamError("A rigid body name must be a nonempty string")
        if type(self.tracking_valid) is not bool:
            raise MocapStreamError("tracking_valid must be a boolean")
        if self.pose is not None and not isinstance(self.pose, Pose):
            raise MocapStreamError("A rigid body pose must be a Pose")
        if self.tracking_valid and self.pose is None:
            raise MocapStreamError("A tracked rigid body needs a pose")
        if not self.tracking_valid and self.pose is not None:
            raise MocapStreamError("An untracked rigid body must not carry a pose")
        if self.mean_error_m is not None and (
            not isinstance(self.mean_error_m, int | float)
            or isinstance(self.mean_error_m, bool)
            or not isfinite(self.mean_error_m)
            or self.mean_error_m < 0
        ):
            raise MocapStreamError("mean_error_m must be finite and nonnegative")


@dataclass(frozen=True)
class MocapFrame:
    """All rigid bodies from one shared mocap frame with its receive evidence.

    ``source_epoch`` and ``sequence`` order frames emitted by one shared source
    process; ``motive_frame_number`` is Motive's own counter. ``receive_time_ns``
    is the single receiver PC's monotonic arrival time and the only time used for
    control. ``source_time_ns`` is Motive's timestamp kept as provenance.
    ``quality`` separates local receiver skips from Motive frame-number gaps.
    """

    stream_id: str
    source_epoch: int
    sequence: int
    motive_frame_number: int
    receive_time_ns: int
    rigid_bodies: tuple[RigidBodyState, ...]
    receive_clock_id: str = RECEIVE_CLOCK_ID
    source_time_ns: int | None = None
    source_clock_id: str = MOTIVE_TIME_CLOCK_ID
    quality: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.stream_id, str) or not self.stream_id:
            raise MocapStreamError("A mocap frame needs a stream_id")
        for name in ("source_epoch", "sequence", "motive_frame_number"):
            _int(getattr(self, name), name)
        _int(self.receive_time_ns, "receive_time_ns")
        _optional_int(self.source_time_ns, "source_time_ns")
        if not isinstance(self.receive_clock_id, str) or not self.receive_clock_id:
            raise MocapStreamError("A mocap frame needs a receive_clock_id")
        ids = [body.rigid_body_id for body in self.rigid_bodies]
        if len(set(ids)) != len(ids):
            raise MocapStreamError("Rigid body IDs must be unique within a frame")
        names = [body.name for body in self.rigid_bodies if body.name is not None]
        if len(set(names)) != len(names):
            raise MocapStreamError("Rigid body names must be unique within a frame")
        for key, value in self.quality.items():
            if not isinstance(key, str):
                raise MocapStreamError("Quality counter names must be strings")
            _int(value, f"quality.{key}")

    def by_id(self, rigid_body_id: int) -> RigidBodyState | None:
        return next(
            (b for b in self.rigid_bodies if b.rigid_body_id == rigid_body_id), None
        )

    def by_name(self, name: str) -> RigidBodyState | None:
        return next((b for b in self.rigid_bodies if b.name == name), None)

    @property
    def order_key(self) -> tuple[int, int]:
        return self.source_epoch, self.sequence


def encode_mocap_frame(frame: MocapFrame, *, dataflow_id: str) -> dict[str, Any]:
    """Serialise a frame into the JSON-safe ``mocap_frame`` envelope."""
    return {
        "message_type": MOCAP_FRAME_MESSAGE,
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "dataflow_id": dataflow_id,
        "producer": f"mocap_source/{frame.stream_id}",
        "stream_id": frame.stream_id,
        "source_epoch": frame.source_epoch,
        "sequence": frame.sequence,
        "motive_frame_number": frame.motive_frame_number,
        "receive_time_ns": frame.receive_time_ns,
        "receive_clock_id": frame.receive_clock_id,
        "source_time_ns": frame.source_time_ns,
        "source_clock_id": frame.source_clock_id,
        "quality": dict(frame.quality),
        "rigid_bodies": [
            {
                "rigid_body_id": body.rigid_body_id,
                "name": body.name,
                "tracking_valid": body.tracking_valid,
                "pose": asdict(body.pose) if body.pose is not None else None,
                "mean_error_m": body.mean_error_m,
            }
            for body in frame.rigid_bodies
        ],
    }


def decode_mocap_frame(
    payload: Mapping[str, Any], *, dataflow_id: str | None = None
) -> MocapFrame:
    """Validate and decode one ``mocap_frame`` envelope."""
    if payload.get("message_type") != MOCAP_FRAME_MESSAGE:
        raise MocapStreamError("expected a mocap_frame message")
    if payload.get("schema_version") != WORKFLOW_SCHEMA_VERSION:
        raise MocapStreamError("unsupported mocap_frame schema")
    if dataflow_id is not None and payload.get("dataflow_id") != dataflow_id:
        raise MocapStreamError("foreign dataflow in mocap_frame")
    raw_bodies = payload.get("rigid_bodies")
    if not isinstance(raw_bodies, list):
        raise MocapStreamError("mocap_frame needs a rigid_bodies list")
    bodies = []
    try:
        for raw in raw_bodies:
            if not isinstance(raw, Mapping):
                raise MocapStreamError("A rigid body entry must be an object")
            pose = raw.get("pose")
            bodies.append(
                RigidBodyState(
                    rigid_body_id=raw.get("rigid_body_id"),  # type: ignore[arg-type]
                    name=raw.get("name"),
                    pose=Pose(**cast(dict[str, Any], pose))
                    if pose is not None
                    else None,
                    tracking_valid=raw.get("tracking_valid"),  # type: ignore[arg-type]
                    mean_error_m=raw.get("mean_error_m"),
                )
            )
        return MocapFrame(
            stream_id=cast(str, payload.get("stream_id")),
            source_epoch=cast(int, payload.get("source_epoch")),
            sequence=cast(int, payload.get("sequence")),
            motive_frame_number=cast(int, payload.get("motive_frame_number")),
            receive_time_ns=cast(int, payload.get("receive_time_ns")),
            receive_clock_id=cast(str, payload.get("receive_clock_id")),
            source_time_ns=payload.get("source_time_ns"),
            source_clock_id=payload.get("source_clock_id", MOTIVE_TIME_CLOCK_ID),
            quality=dict(payload.get("quality") or {}),
            rigid_bodies=tuple(bodies),
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, MocapStreamError):
            raise
        raise MocapStreamError(f"malformed mocap_frame: {exc}") from exc


class MotiveReceiver(Protocol):
    """The subset of ``optitrack_motive_client.OptiTrackClient`` the source uses."""

    def start(self) -> Any: ...

    def latest_frame(self) -> Any: ...

    def close(self) -> Any: ...


@dataclass(frozen=True)
class MotiveStreamConfig:
    """Connection and naming settings for one shared Motive stream."""

    stream_id: str
    server_ip: str | None = None
    client_ip: str | None = None
    transport: str = "unicast"
    rigid_body_names: Mapping[int, str] = field(default_factory=dict)
    restart_confirmation_frames: int = 3
    project_dir: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stream_id, str) or not self.stream_id:
            raise ValueError("A Motive stream needs a stream_id")
        if self.transport not in {"unicast", "multicast"}:
            raise ValueError("Motive transport must be unicast or multicast")
        if (
            type(self.restart_confirmation_frames) is not int
            or self.restart_confirmation_frames < 1
        ):
            raise ValueError("restart_confirmation_frames must be a positive integer")
        names = dict(self.rigid_body_names)
        for key, value in names.items():
            if type(key) is not int or key < 0:
                raise ValueError("Rigid body name keys must be nonnegative IDs")
            if not isinstance(value, str) or not value:
                raise ValueError("Rigid body names must be nonempty strings")
        if len(set(names.values())) != len(names):
            raise ValueError("Rigid body names must be unique")

    @classmethod
    def from_mapping(
        cls, stream_id: str, spec: Mapping[str, Any]
    ) -> MotiveStreamConfig:
        """Build the configuration from an experiment ``streams.<id>`` entry."""
        allowed = {
            "type",
            "server_ip",
            "client_ip",
            "transport",
            "rigid_body_names",
            "restart_confirmation_frames",
            "project_dir",
        }
        if unknown := set(spec) - allowed:
            raise ValueError(f"Unknown Motive stream settings: {sorted(unknown)}")
        if spec.get("type", "mocap_motive") != "mocap_motive":
            raise ValueError(f"Stream {stream_id!r} is not a mocap_motive stream")
        return cls(
            stream_id=stream_id,
            server_ip=spec.get("server_ip"),
            client_ip=spec.get("client_ip"),
            transport=spec.get("transport", "unicast"),
            rigid_body_names={
                int(key): value
                for key, value in (spec.get("rigid_body_names") or {}).items()
            },
            restart_confirmation_frames=spec.get("restart_confirmation_frames", 3),
            project_dir=spec.get("project_dir"),
        )


def _attr(raw: Any, name: str, default: Any = None) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name, default)
    return getattr(raw, name, default)


def default_motive_receiver(config: MotiveStreamConfig) -> MotiveReceiver:
    """Construct the real Motive client, importing it only when requested."""
    try:
        module = import_module(MOTIVE_CLIENT_MODULE)
    except ImportError as exc:
        raise MocapRuntimeUnavailable(
            "optitrack-motive-client is not installed; inject a receiver or install "
            "the client to receive a live Motive stream"
        ) from exc
    if not config.server_ip or not config.client_ip:
        raise MocapRuntimeUnavailable(
            "A live Motive stream needs server_ip and client_ip"
        )
    kwargs: dict[str, Any] = {"transport": config.transport}
    if config.project_dir is not None:
        kwargs["project_dir"] = config.project_dir
    return module.OptiTrackClient(config.server_ip, config.client_ip, **kwargs)


class MotiveStreamSource:
    """Receive one Motive stream and emit complete :class:`MocapFrame` values.

    The receiver keeps only its newest frame, so frames skipped between polls
    are counted as ``receiver_skipped`` and kept separate from Motive's own
    ``motive_frame_gap``. A Motive restart resets its frame numbers; a single
    regressed frame is dropped as ``out_of_order`` and only
    ``restart_confirmation_frames`` consecutive, increasing regressed frames
    confirm a new ``source_epoch``. Reconnecting the receiver always starts a
    new epoch. Every participant consuming this source sees the same epoch
    change at the same frame.
    """

    def __init__(
        self,
        config: MotiveStreamConfig,
        *,
        receiver_factory: Callable[[MotiveStreamConfig], MotiveReceiver] = (
            default_motive_receiver
        ),
        clock: Callable[[], int] = monotonic_ns,
        initial_epoch: int | None = None,
    ) -> None:
        self.config = config
        self._factory = receiver_factory
        self._clock = clock
        self._receiver: MotiveReceiver | None = None
        self._epoch = time_ns() // 1_000_000 if initial_epoch is None else initial_epoch
        _int(self._epoch, "initial_epoch")
        self._started = False
        self._sequence = 0
        self._last_frame_number: int | None = None
        self._last_receiver_sequence: int | None = None
        self._regressed: list[int] = []
        self._quality = {
            "receiver_skipped": 0,
            "motive_frame_gap": 0,
            "out_of_order": 0,
            "epoch_changes": 0,
        }

    @property
    def source_epoch(self) -> int:
        return self._epoch

    @property
    def connected(self) -> bool:
        return self._receiver is not None

    def connect(self) -> None:
        """Open a receiver; a reconnect after a disconnect starts a new epoch."""
        if self._receiver is not None:
            return
        receiver = self._factory(self.config)
        receiver.start()
        if self._started:
            self._new_epoch()
        self._receiver = receiver
        self._started = True
        self._last_receiver_sequence = None

    def disconnect(self) -> None:
        receiver, self._receiver = self._receiver, None
        if receiver is not None:
            receiver.close()

    def _new_epoch(self) -> None:
        self._epoch += 1
        self._sequence = 0
        self._last_frame_number = None
        self._regressed.clear()
        self._quality["epoch_changes"] += 1

    def _rigid_bodies(self, raw: Any) -> tuple[RigidBodyState, ...]:
        raw_bodies = _attr(raw, "rigid_bodies", {}) or {}
        items: Iterable[Any] = (
            raw_bodies.values() if isinstance(raw_bodies, Mapping) else raw_bodies
        )
        bodies = []
        for body in items:
            body_id = _attr(body, "id")
            if body_id is None:
                body_id = _attr(body, "rigid_body_id")
            tracked = bool(_attr(body, "tracking_valid", False))
            position = _attr(body, "position_xyz")
            orientation = _attr(body, "orientation_xyzw")
            pose = None
            if tracked and position is not None and orientation is not None:
                pose = Pose(tuple(position), tuple(orientation))
            name = self.config.rigid_body_names.get(body_id) or _attr(body, "name")
            error = _attr(body, "mean_error_m")
            bodies.append(
                RigidBodyState(
                    rigid_body_id=body_id,
                    name=name or None,
                    pose=pose,
                    tracking_valid=pose is not None,
                    mean_error_m=error,
                )
            )
        return tuple(sorted(bodies, key=lambda b: b.rigid_body_id))

    def _accept_frame_number(self, frame_number: int) -> bool:
        last = self._last_frame_number
        if last is None or frame_number > last:
            if last is not None:
                self._quality["motive_frame_gap"] += max(0, frame_number - last - 1)
            self._regressed.clear()
            return True
        if frame_number == last:
            return False
        if self._regressed and frame_number <= self._regressed[-1]:
            self._regressed.clear()
        self._regressed.append(frame_number)
        if len(self._regressed) < self.config.restart_confirmation_frames:
            self._quality["out_of_order"] += 1
            return False
        self._new_epoch()
        return True

    def ingest(
        self, raw: Any, *, receive_time_ns: int | None = None
    ) -> MocapFrame | None:
        """Convert one receiver frame, or return ``None`` for a duplicate or stale one.

        The receiver's own ``received_monotonic_ns`` (stamped in the SDK callback
        on this PC) is preferred as the arrival time; otherwise the time of this
        call on the same monotonic clock is used.
        """
        receiver_sequence = _attr(raw, "sequence")
        if type(receiver_sequence) is int and self._last_receiver_sequence is not None:
            if receiver_sequence <= self._last_receiver_sequence:
                return None
            self._quality["receiver_skipped"] += (
                receiver_sequence - self._last_receiver_sequence - 1
            )
        if type(receiver_sequence) is int:
            self._last_receiver_sequence = receiver_sequence
        frame_number = _attr(raw, "frame_number")
        if type(frame_number) is not int or frame_number < 0:
            raise MocapStreamError("A Motive frame needs a nonnegative frame_number")
        if receive_time_ns is None:
            stamped = _attr(raw, "received_monotonic_ns")
            receive_time_ns = stamped if type(stamped) is int else self._clock()
        bodies = self._rigid_bodies(raw)
        if not self._accept_frame_number(frame_number):
            return None
        self._last_frame_number = frame_number
        motive_time = _attr(raw, "motive_timestamp_s")
        source_time = (
            round(motive_time * 1_000_000_000)
            if isinstance(motive_time, int | float)
            and not isinstance(motive_time, bool)
            and isfinite(motive_time)
            and motive_time >= 0
            else None
        )
        frame = MocapFrame(
            stream_id=self.config.stream_id,
            source_epoch=self._epoch,
            sequence=self._sequence,
            motive_frame_number=frame_number,
            receive_time_ns=receive_time_ns,
            source_time_ns=source_time,
            rigid_bodies=bodies,
            quality=dict(self._quality),
        )
        self._sequence += 1
        return frame

    def poll(self) -> MocapFrame | None:
        """Return the newest unseen frame from the connected receiver, if any."""
        if self._receiver is None:
            raise MocapRuntimeUnavailable("The Motive stream source is not connected")
        raw = self._receiver.latest_frame()
        return None if raw is None else self.ingest(raw)


def require_mocap_frame(payload: Mapping[str, Any], dataflow_id: str) -> MocapFrame:
    """Decode a dora ``mocap_frame`` payload into the workflow error domain."""
    try:
        return decode_mocap_frame(payload, dataflow_id=dataflow_id)
    except MocapStreamError as exc:
        raise WorkflowMessageError(str(exc)) from exc
