import json
from threading import Event

import pytest

from body_integration_toolkit.contracts import BodyState, Pose
from body_integration_toolkit.recording import (
    SessionError,
    SessionWriter,
    read_session,
    recover_records,
)

MANIFEST = {"clock_id": "sim", "period_ns": 20_000_000, "arm_ids": ["left_arm"]}
START = {"type": "episode_start", "episode_id": "e1", "task": "reach"}
END = {"type": "episode_end", "episode_id": "e1"}


def status(path):
    return json.loads((path / "status.json").read_bytes())


def test_roundtrip_snapshots_in_order_and_refuses_overwrite(tmp_path):
    session = tmp_path / "research"
    record = {"type": "tick", "episode_id": "e1", "after": BodyState(Pose())}
    with SessionWriter(session, MANIFEST) as writer:
        with pytest.raises(SessionError, match="recording"):
            read_session(session)
        for item in (START, record, END):
            writer.append(item)
        record["after"] = None

    manifest, records = read_session(session)
    assert manifest == MANIFEST
    assert [r["type"] for r in records] == ["episode_start", "tick", "episode_end"]
    assert records[1]["after"]["pose"]["quaternion_xyzw"] == [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(FileExistsError), SessionWriter(session, MANIFEST):
        pytest.fail("An existing session cannot be entered")
    assert read_session(session) == (manifest, records)


@pytest.mark.parametrize("damage", ["truncate", "substitute", "manifest", "image"])
def test_reader_checks_all_sealed_bytes(tmp_path, damage):
    session = tmp_path / "session"
    with SessionWriter(session, MANIFEST) as writer:
        (session / "head.png").write_bytes(b"original media")
        writer.append(START)
        writer.append(
            {"type": "tick", "episode_id": "e1", "head_image": {"path": "head.png"}}
        )
        writer.append(END)

    log = session / "records.jsonl"
    if damage == "truncate":
        log.write_bytes(b"".join(log.read_bytes().splitlines(keepends=True)[:-1]))
    elif damage == "substitute":
        log.write_bytes(log.read_bytes().replace(b"reach", b"touch"))
    elif damage == "manifest":
        (session / "manifest.json").write_text("{}")
    else:
        (session / "head.png").write_bytes(b"modified media")
    with pytest.raises(SessionError):
        read_session(session)


def test_interrupted_session_keeps_recoverable_prefix(tmp_path):
    session = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt), SessionWriter(session, MANIFEST) as writer:
        writer.append(START)
        raise KeyboardInterrupt
    assert status(session)["status"] == "interrupted"
    with (session / "records.jsonl").open("ab") as log:
        log.write(b'{"type":"tick"')
    assert list(recover_records(session)) == [START]
    with pytest.raises(SessionError, match="interrupted"):
        read_session(session)


def test_open_episode_never_marked_complete(tmp_path):
    session = tmp_path / "unfinished"
    with (
        pytest.raises(SessionError, match="episode"),
        SessionWriter(session, MANIFEST) as writer,
    ):
        writer.append(START)
    assert list(recover_records(session)) == [START]
    with pytest.raises(SessionError, match="invalid"):
        read_session(session)


def test_queue_overflow_is_sticky_even_if_caller_catches_it(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    original = SessionWriter._write_record

    def slow_write(self, stream, line):
        entered.set()
        assert release.wait(5)
        return original(self, stream, line)

    monkeypatch.setattr(SessionWriter, "_write_record", slow_write)
    session = tmp_path / "overload"
    with (
        pytest.raises(SessionError, match="queue"),
        SessionWriter(session, MANIFEST, queue_capacity=1) as writer,
    ):
        writer.append({"type": "sample", "sequence": 0})
        try:
            assert entered.wait(5)
            writer.append({"type": "sample", "sequence": 1})
            with pytest.raises(SessionError, match="queue"):
                writer.append({"type": "sample", "sequence": 2})
        finally:
            release.set()
    receipt = status(session)
    assert (receipt["status"], receipt["submitted"], receipt["written"]) == (
        "invalid",
        3,
        2,
    )
    assert [r["sequence"] for r in recover_records(session)] == [0, 1]


def test_disk_failure_preserves_partial_bytes_and_propagates(tmp_path, monkeypatch):
    original = SessionWriter._write_record

    def fail_second(self, stream, line):
        if line.startswith(b'{"type":"episode_end"'):
            stream.write(line[:6])
            raise OSError("simulated disk full")
        return original(self, stream, line)

    monkeypatch.setattr(SessionWriter, "_write_record", fail_second)
    session = tmp_path / "no-space"
    with (
        pytest.raises(SessionError, match="disk full"),
        SessionWriter(session, MANIFEST) as writer,
    ):
        writer.append(START)
        writer.append(END)
    assert (session / "records.jsonl").read_bytes().endswith(b'{"type')
    assert list(recover_records(session)) == [START]
    assert status(session)["written"] == 1
    with pytest.raises(SessionError, match="invalid"):
        read_session(session)


def test_drain_timeout_never_publishes_late_completion(tmp_path, monkeypatch):
    entered, release, returned = Event(), Event(), Event()
    original = SessionWriter._write_record

    def stalled(self, stream, line):
        entered.set()
        assert release.wait(5)
        original(self, stream, line)
        returned.set()

    monkeypatch.setattr(SessionWriter, "_write_record", stalled)
    session = tmp_path / "stalled"
    try:
        with (
            pytest.raises(SessionError, match="drain"),
            SessionWriter(session, MANIFEST, drain_timeout_s=0.05) as writer,
        ):
            writer.append({"type": "sample"})
            assert entered.wait(5)
    finally:
        release.set()
    assert returned.wait(5)
    assert status(session)["status"] == "invalid"
    with pytest.raises(SessionError):
        read_session(session)


def test_image_must_belong_to_session(tmp_path):
    (tmp_path / "other.png").write_bytes(b"outside session")
    with (
        pytest.raises(SessionError, match="image"),
        SessionWriter(tmp_path / "bad", MANIFEST) as writer,
    ):
        writer.append({"type": "camera", "head_image": {"path": "../other.png"}})


@pytest.mark.parametrize("damaged", ["head_left", "head_center", "head_right"])
def test_stereo_snapshot_owns_and_seals_all_three_rgb_images(tmp_path, damaged):
    import numpy as np

    image = pytest.importorskip("PIL.Image")
    directory = tmp_path / "snapshot"
    cameras = ("head_left", "head_right", "head_center")
    pixels = {
        name: np.full((4, 6, 3), [10 + i, 40, 90], dtype=np.uint8)
        for i, name in enumerate(cameras)
    }
    frames = {name: {"path": f"images/00000001/{name}.png"} for name in cameras}
    row = {
        "type": "tick",
        "episode_id": "e1",
        "camera_frames": frames,
        "head_image": frames["head_center"],
    }
    with SessionWriter(directory, MANIFEST) as writer:
        writer.append(START)
        writer.append(row, rgb_images=pixels)
        for rgb in pixels.values():
            rgb.fill(0)
        writer.append(END)
    assert read_session(directory)[1][1] == row
    assert set(status(directory)["images_sha256"]) == {
        v["path"] for v in frames.values()
    }
    for i, name in enumerate(cameras):
        with image.open(directory / frames[name]["path"]) as saved:
            assert saved.mode == "RGB" and saved.size == (6, 4)
            assert saved.getpixel((0, 0)) == (10 + i, 40, 90)
    (directory / frames[damaged]["path"]).write_bytes(b"modified")
    with pytest.raises(SessionError, match="Image checksum"):
        read_session(directory)


def test_failed_view_prevents_tick_publication(tmp_path):
    import numpy as np

    pytest.importorskip("PIL.Image")
    directory = tmp_path / "failed-view"
    frames = {eye: {"path": f"{eye}.png"} for eye in ("left", "right", "center")}
    pixels = {eye: np.zeros((2, 2, 3), dtype=np.uint8) for eye in frames}
    with (
        pytest.raises(SessionError, match="FileExistsError"),
        SessionWriter(directory, MANIFEST) as writer,
    ):
        (directory / "right.png").write_bytes(b"existing")
        writer.append(START)
        writer.append(
            {"type": "tick", "episode_id": "e1", "camera_frames": frames},
            rgb_images=pixels,
        )
    assert status(directory)["status"] == "invalid"
    assert (directory / "right.png").read_bytes() == b"existing"
    assert json.loads((directory / "records.jsonl").read_bytes()) == START


def test_rgb_bytes_are_bounded_and_cannot_write_outside_the_session(tmp_path):
    import numpy as np

    img = {"head_left": np.zeros((2, 2, 3), dtype=np.uint8)}
    for destination, limit in (("images/left.png", 8), ("../escaped.png", 100)):
        directory = tmp_path / f"bad-{limit}"
        with (
            pytest.raises(SessionError),
            SessionWriter(directory, MANIFEST, max_pending_image_bytes=limit) as writer,
        ):
            writer.append(
                {
                    "type": "camera",
                    "camera_frames": {"head_left": {"path": destination}},
                },
                rgb_images=img,
            )
        assert status(directory)["status"] == "invalid"
    assert not (tmp_path / "escaped.png").exists()


def test_provenance_artifacts_are_sealed_and_tampering_is_rejected(tmp_path):
    payload = b"print('exact node source')\n"
    name = "provenance/dora/" + "ab" * 32 + "/node.py"
    session = tmp_path / "with-artifacts"
    with SessionWriter(
        session,
        {"clock_id": "sim", "dataflow_provenance": {"artifact": name}},
        sealed_files={name: payload},
    ) as writer:
        writer.append(START)
        writer.append(END)

    manifest, _ = read_session(session)
    assert manifest["dataflow_provenance"]["artifact"] == name
    receipt = status(session)
    import hashlib

    assert receipt["artifacts_sha256"][name] == hashlib.sha256(payload).hexdigest()
    assert (session / name).read_bytes() == payload
    (session / name).write_bytes(b"print('changed later')\n")
    with pytest.raises(SessionError, match="Artifact checksum"):
        read_session(session)


def test_declared_provenance_artifacts_must_match_receipt_file_and_size(tmp_path):
    payloads = {
        "provenance/dora/" + "aa" * 32 + "/node.py": b"print('node')\n",
        "provenance/dora/" + "bb" * 32 + "/monitor.py": b"print('monitor')\n",
    }
    import hashlib

    artifacts = [
        {
            "path": name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
        for name, data in sorted(payloads.items())
    ]
    manifest = {
        "clock_id": "sim",
        "dataflow_provenance": {
            "format": "dora-dataflow-provenance/1",
            "artifacts": artifacts,
            "node_sources": [
                {"node_id": "node", "artifact": artifacts[0]["path"]},
                {"node_id": "monitor", "artifact": artifacts[1]["path"]},
            ],
        },
    }
    session = tmp_path / "declared-artifacts"
    with SessionWriter(session, manifest, sealed_files=payloads) as writer:
        writer.append(START)
        writer.append(END)
    assert read_session(session)[0] == manifest

    receipt = status(session)
    missing = artifacts[1]["path"]
    receipt["artifacts_sha256"].pop(missing)
    (session / "status.json").write_text(json.dumps(receipt) + "\n")
    with pytest.raises(SessionError, match="Artifact"):
        read_session(session)


def test_extra_generic_sealed_files_remain_compatible(tmp_path):
    payload = b"generic exact payload"
    name = "provenance/generic/payload.txt"
    session = tmp_path / "generic-artifact"
    with SessionWriter(session, MANIFEST, sealed_files={name: payload}) as writer:
        writer.append(START)
        writer.append(END)
    assert read_session(session)[1][-1] == END


@pytest.mark.parametrize("defect", ["missing_artifact_list", "node_digest_mismatch"])
def test_node_source_receipt_agrees_with_its_sealed_content(tmp_path, defect):
    import hashlib

    path = "provenance/dora/fixture/node.py"
    data = b"print(1)"
    digest = hashlib.sha256(data).hexdigest()
    provenance = {
        "node_sources": [
            {
                "node_id": "producer",
                "capture": "sealed",
                "artifact": path,
                "sha256": digest,
                "size_bytes": len(data),
            }
        ],
        "artifacts": [{"path": path, "sha256": digest, "size_bytes": len(data)}],
    }
    if defect == "missing_artifact_list":
        del provenance["artifacts"]
    else:
        provenance["node_sources"][0]["sha256"] = "ab" * 32
    with SessionWriter(
        tmp_path / "trial",
        {"dataflow_provenance": provenance},
        sealed_files={path: data},
    ) as writer:
        writer.append(START)
        writer.append(END)
    with pytest.raises(SessionError):
        read_session(tmp_path / "trial")


def test_declared_artifact_cannot_escape_the_session(tmp_path):
    name = "../outside.py"
    digest = "ab" * 32
    manifest = {
        "clock_id": "sim",
        "dataflow_provenance": {
            "format": "dora-dataflow-provenance/1",
            "artifacts": [{"path": name, "sha256": digest, "size_bytes": 1}],
        },
    }
    session = tmp_path / "escape-artifact"
    with SessionWriter(session, MANIFEST) as writer:
        writer.append(START)
        writer.append(END)
    (session / "manifest.json").write_text(json.dumps(manifest) + "\n")
    receipt = status(session)
    import hashlib

    receipt["manifest_sha256"] = hashlib.sha256(
        (session / "manifest.json").read_bytes()
    ).hexdigest()
    (session / "status.json").write_text(json.dumps(receipt) + "\n")
    with pytest.raises(SessionError):
        read_session(session)


def test_old_complete_receipt_without_artifact_hashes_still_reads(tmp_path):
    session = tmp_path / "old-log"
    old_manifest = {
        "clock_id": "sim",
        "period_ns": 20_000_000,
        "arm_ids": ["left_arm"],
        "dataflow": "nodes:\n  - id: synthetic\n",
    }
    with SessionWriter(session, old_manifest) as writer:
        writer.append(START)
        writer.append(END)
    receipt = status(session)
    assert "artifacts_sha256" in receipt
    receipt.pop("artifacts_sha256")
    (session / "status.json").write_text(json.dumps(receipt) + "\n")

    manifest, records = read_session(session)
    assert manifest == old_manifest
    assert [r["type"] for r in records] == ["episode_start", "episode_end"]


def test_pending_capture_failure_cannot_publish_a_tick(tmp_path):
    from concurrent.futures import Future

    from body_integration_toolkit.recording import PendingRGB

    result = Future()
    directory = tmp_path / "async"
    with (
        pytest.raises(SessionError, match="render failed"),
        SessionWriter(directory, MANIFEST) as writer,
    ):
        writer.append(START)
        writer.append(
            {
                "type": "tick",
                "episode_id": "e1",
                "camera_frames": {"left": {"path": "left.png"}},
            },
            rgb_images=PendingRGB(3, result),
        )
        writer.append(END)
        result.set_exception(RuntimeError("render failed"))
    assert status(directory)["status"] == "invalid"
    assert json.loads((directory / "records.jsonl").read_bytes()) == START


def test_pending_capture_reserves_bytes_until_written(tmp_path):
    from concurrent.futures import Future

    import numpy as np

    from body_integration_toolkit.recording import PendingRGB

    pytest.importorskip("PIL.Image")
    result = Future()
    directory = tmp_path / "pending"
    row = {
        "type": "tick",
        "episode_id": "e1",
        "camera_frames": {"left": {"path": "left.png"}},
    }
    with SessionWriter(directory, MANIFEST, max_pending_image_bytes=3) as writer:
        writer.append(START)
        writer.append(row, rgb_images=PendingRGB(3, result))
        writer.append(END)
        assert not (directory / "left.png").exists()
        result.set_result(({"left": np.zeros((1, 1, 3), dtype=np.uint8)}, 10, 20))
    assert read_session(directory)[1] == [
        START,
        {**row, "host_render_interval_ns": [10, 20]},
        END,
    ]

    with (
        pytest.raises(SessionError, match="byte budget"),
        SessionWriter(
            tmp_path / "overflow", MANIFEST, max_pending_image_bytes=2
        ) as writer,
    ):
        writer.append(START)
        writer.append(row, rgb_images=PendingRGB(3, Future()))
