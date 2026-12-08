import json
import subprocess
import sys

import numpy as np
import pytest

from body_integration_toolkit.capture import camera_frame_references
from body_integration_toolkit.cli import main
from body_integration_toolkit.inspection import camera_frame_evidence, inspect_session
from body_integration_toolkit.recording import SessionWriter, read_session

from .session_helpers import write_sealed_copy

CAMERAS = ("head_left", "head_center", "head_right")


def frame_record(episode, tick, time_ns, cameras=(), *, lost=(), outcome="accepted"):
    def sample(who):
        return {
            "operator_id": who,
            "source_epoch": 0,
            "sequence": tick,
            "session_time_ns": time_ns,
            "available_time_ns": time_ns,
            "pose": None
            if who in lost
            else {"position": [0.001 * tick, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
        }

    record = {
        "type": "tick",
        "episode_id": episode,
        "tick": tick,
        "time_ns": time_ns,
        "decision_ns": time_ns,
        "events": [],
        "weights": {"left_arm": {"A": 0.5, "B": 0.5}},
        "raw_inputs": {"left_arm": {who: sample(who) for who in ("A", "B")}},
        "targets": {
            "left_arm": {
                "decision": {"status": "HOLD" if lost else "CANDIDATE"},
                "command_result": {"outcome": outcome},
            }
        },
        "control_fault": None,
    }
    images = {}
    if cameras:
        record["camera_frames"] = camera_frame_references(
            {camera: np.zeros((2, 2, 3), dtype=np.uint8) for camera in cameras},
            episode_id=episode,
            tick=tick,
            source_time_ns=time_ns,
            available_time_ns=time_ns,
            clock_id="session",
        )
        if "head_center" in record["camera_frames"]:
            record["head_image"] = record["camera_frames"]["head_center"]
        images = {
            camera: np.full((2, 2, 3), index + 1, dtype=np.uint8)
            for index, camera in enumerate(cameras)
        }
    return record, images


MANIFEST = {
    "session_id": "inspection-fixture",
    "schema_version": 2,
    "backend": "mock",
    "clock_id": "session",
    "period_ns": 20_000_000,
    "selected_episodes": ["alpha", "beta", "gamma"],
}


def write_image_bytes(session, record):
    refs = record.get("camera_frames") or {}
    for camera, ref in refs.items():
        destination = session / ref["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"inspection image " + camera.encode())
    head = record.get("head_image")
    if head is not None and not refs:
        destination = session / head["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"inspection legacy image")


def write_complete(path):
    with SessionWriter(path, MANIFEST) as writer:
        writer.append({"type": "episode_start", "episode_id": "alpha"})
        record, _ = frame_record("alpha", 0, 0, CAMERAS)
        write_image_bytes(path, record)
        writer.append(record)
        writer.annotate(
            "alpha", "operator.notice", {"note": "between ticks"}, time_ns=10_000_000
        )
        record, _ = frame_record(
            "alpha", 1, 20_000_000, lost=("B",), outcome="not_sent"
        )
        writer.append(record)
        record, _ = frame_record(
            "alpha", 2, 40_000_000, lost=("B",), outcome="not_sent"
        )
        writer.append(record)
        writer.append(
            {
                "type": "episode_end",
                "episode_id": "alpha",
                "control_outcome": "held_or_rejected",
                "hold_ticks": 2,
                "rejected_commands": 0,
                "unknown_commands": 0,
                "trial_status": "completed",
                "end_reason": "input_end",
                "ticks": 3,
            }
        )
        writer.append({"type": "episode_start", "episode_id": "beta"})
        record, _ = frame_record("beta", 0, 60_000_000, ("head_left",))
        write_image_bytes(path, record)
        writer.append(record)
        writer.append(
            {
                "type": "episode_end",
                "episode_id": "beta",
                "trial_status": "stopped",
                "end_reason": "operator_stop",
                "ticks": 1,
            }
        )
        writer.append(
            {
                "type": "session_end",
                "session_status": "stopped",
                "end_reason": "operator_stop",
                "episodes": [
                    {
                        "episode_id": "alpha",
                        "trial_status": "completed",
                        "end_reason": "input_end",
                        "ticks": 3,
                        "commands": 1,
                        "rejected_commands": 0,
                    },
                    {
                        "episode_id": "beta",
                        "trial_status": "stopped",
                        "end_reason": "operator_stop",
                        "ticks": 1,
                        "commands": 1,
                        "rejected_commands": 0,
                    },
                    {
                        "episode_id": "gamma",
                        "trial_status": "not_started",
                        "end_reason": "operator_stop",
                        "ticks": 0,
                        "commands": 0,
                        "rejected_commands": 0,
                    },
                ],
            }
        )
    read_session(path)
    return path


@pytest.fixture
def complete(tmp_path):
    return write_complete(tmp_path / "complete")


def run_cli(monkeypatch, capsys, path):
    monkeypatch.setattr("sys.argv", ["body-integration", "inspect", str(path)])
    code = main()
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def by_id(report):
    return {episode["episode_id"]: episode for episode in report["episodes"]}


def codes(report, severity="error"):
    return [i["code"] for i in report["issues"] if i["severity"] == severity]


def test_complete_session_reports_episodes_inputs_cameras_and_annotations(
    complete, monkeypatch, capsys
):
    code, report, err = run_cli(monkeypatch, capsys, complete)
    assert (code, err) == (0, "")
    assert report["inspection_format"] == "body-integration-inspection/1"
    assert report["complete"] and report["verified"]
    assert report["verification_error"] is None
    assert report["recording_status"] == "complete"
    assert report["episode_ids"] == ["alpha", "beta", "gamma"]
    assert report["planned_episode_ids"] == ["alpha", "beta", "gamma"]
    assert report["schema_version"] == 2
    assert report["session_id"] == "inspection-fixture"
    assert report["records"] == {
        "source": "verified",
        "count": 10,
        "unrecovered_bytes": 0,
        "error": None,
    }
    assert report["session_end"] == {
        "session_status": "stopped",
        "end_reason": "operator_stop",
    }
    assert report["issues"] == []
    assert report["totals"]["planned_episodes"] == 3
    assert report["totals"]["recorded_episodes"] == 2
    assert report["totals"]["tick_records"] == 4
    assert report["totals"]["annotations"] == 1
    assert report["totals"]["camera_frames"] == {
        "head_center": 1,
        "head_left": 2,
        "head_right": 1,
    }

    episodes = by_id(report)
    assert list(episodes) == ["alpha", "beta", "gamma"]
    alpha = episodes["alpha"]
    assert (alpha["planned"], alpha["recorded"], alpha["closed"]) == (True, True, True)
    assert (alpha["tick_records"], alpha["first_tick"], alpha["last_tick"]) == (3, 0, 2)
    assert alpha["recorded_outcome"] == {
        "ticks": 3,
        "commands": 1,
        "accepted_commands": 1,
        "rejected_commands": 0,
        "unknown_commands": 0,
        "not_sent_commands": 2,
    }
    assert alpha["episode_end"]["trial_status"] == "completed"
    assert alpha["episode_end"]["hold_ticks"] == 2
    assert alpha["session_summary"]["commands"] == 1
    assert alpha["commands"] == {"left_arm": {"accepted": 1, "not_sent": 2}}
    assert alpha["decisions"] == {"left_arm": {"CANDIDATE": 1, "HOLD": 2}}
    assert alpha["control_faults"] == []
    assert alpha["inputs"]["left_arm"]["A"]["missing_samples"] == 0
    assert alpha["inputs"]["left_arm"]["B"] == {
        "samples": 1,
        "missing_samples": 2,
        "missing_tick_ranges": [[1, 2]],
    }
    assert alpha["annotations"] == {"count": 1, "names": {"operator.notice": 1}}
    assert alpha["ticks_with_images"] == 1
    assert alpha["capture_tick_ranges"] == [[0, 0]]
    assert alpha["cameras"]["head_left"] == {
        "frames": 1,
        "causal_frames": 1,
        "capture_ticks": 1,
        "capture_tick_ranges": [[0, 0]],
        "missing_capture_ticks": 0,
        "missing_capture_tick_ranges": [],
        "first_tick": 0,
        "last_tick": 0,
        "timing": {"session": 1},
        "rejected": {},
        "missing_files": 0,
    }
    assert set(episodes["beta"]["cameras"]) == {"head_left"}
    assert episodes["beta"]["episode_end"]["trial_status"] == "stopped"
    gamma = episodes["gamma"]
    assert (gamma["planned"], gamma["recorded"], gamma["tick_records"]) == (
        True,
        False,
        0,
    )
    assert gamma["session_summary"]["trial_status"] == "not_started"


def test_interrupted_session_reports_recovered_prefix_and_fails(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt), SessionWriter(path, MANIFEST) as writer:
        writer.append({"type": "episode_start", "episode_id": "alpha"})
        writer.append(frame_record("alpha", 0, 0)[0])
        raise KeyboardInterrupt
    code, report, err = run_cli(monkeypatch, capsys, path)
    assert code == 1
    assert "interrupted" in err and "Traceback" not in err
    assert not report["complete"] and not report["verified"]
    assert report["recording_status"] == "interrupted"
    assert report["status"]["status"] == "interrupted"
    assert report["records"]["source"] == "recovered_prefix"
    assert report["records"]["count"] == 2
    assert codes(report) == ["unverified"]
    alpha = by_id(report)["alpha"]
    assert (alpha["recorded"], alpha["closed"], alpha["tick_records"]) == (
        True,
        False,
        1,
    )


def test_invalid_session_reports_control_faults(tmp_path, monkeypatch, capsys):
    path = tmp_path / "invalid"
    fault = {
        "operation": "send",
        "target_id": "left_arm",
        "exception_type": "RuntimeError",
        "message": "link lost",
    }
    with pytest.raises(RuntimeError), SessionWriter(path, MANIFEST) as writer:
        writer.append({"type": "episode_start", "episode_id": "alpha"})
        record, _ = frame_record("alpha", 0, 0, outcome="unknown")
        writer.append({**record, "control_fault": fault})
        raise RuntimeError("link lost")
    code, report, _ = run_cli(monkeypatch, capsys, path)
    assert code == 1
    assert report["recording_status"] == "invalid"
    assert report["status"]["reason"] == "RuntimeError: link lost"
    alpha = by_id(report)["alpha"]
    assert alpha["control_faults"] == [{"tick": 0, **fault}]
    assert alpha["commands"] == {"left_arm": {"unknown": 1}}
    assert report["totals"]["control_faults"] == 1


def test_truncated_records_use_the_recoverable_prefix(complete, monkeypatch, capsys):
    with (complete / "records.jsonl").open("ab") as stream:
        stream.write(b'{"type":"tick","episode_id":')
    code, report, err = run_cli(monkeypatch, capsys, complete)
    assert code == 1 and "Traceback" not in err
    assert report["recording_status"] == "partial"
    assert report["status"]["status"] == "complete"
    assert not report["verified"]
    assert "Truncated record" in report["verification_error"]
    assert report["records"]["source"] == "recovered_prefix"
    assert report["records"]["count"] == 10
    assert report["records"]["unrecovered_bytes"] == len(
        b'{"type":"tick","episode_id":'
    )
    assert by_id(report)["alpha"]["tick_records"] == 3


def test_tampered_image_fails_verification_but_keeps_structure(
    complete, monkeypatch, capsys
):
    image = next((complete / "images").rglob("head_left.png"))
    image.write_bytes(image.read_bytes() + b"x")
    code, report, _ = run_cli(monkeypatch, capsys, complete)
    assert code == 1
    assert "Image checksum mismatch" in report["verification_error"]
    assert report["totals"]["tick_records"] == 4
    image.unlink()
    code, report, _ = run_cli(monkeypatch, capsys, complete)
    assert code == 1
    missing = {
        (episode["episode_id"], camera): stats["missing_files"]
        for episode in report["episodes"]
        for camera, stats in episode["cameras"].items()
        if stats["missing_files"]
    }
    assert len(missing) == 1 and list(missing.values()) == [1]


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: (p / "status.json").unlink(),
        lambda p: (p / "status.json").write_bytes(b"\xff not json"),
        lambda p: (p / "manifest.json").write_bytes(b"[]"),
        lambda p: (p / "records.jsonl").unlink(),
        lambda p: (p / "records.jsonl").write_bytes(b"\x00\xff garbage\n"),
    ],
    ids=["no-status", "bad-status", "bad-manifest", "no-records", "garbage-records"],
)
def test_broken_logs_still_print_json_and_fail(complete, monkeypatch, capsys, damage):
    damage(complete)
    code, report, err = run_cli(monkeypatch, capsys, complete)
    assert code == 1
    assert "Traceback" not in err
    assert report["complete"] is False and report["verified"] is False
    assert report["verification_error"]


def test_missing_status_and_unreadable_status_are_distinguished(complete):
    (complete / "status.json").unlink()
    missing = inspect_session(complete)
    assert missing["recording_status"] == "partial"
    assert missing["status"] is None and missing["status_error"] is None
    (complete / "status.json").write_text("{")
    report = inspect_session(complete)
    assert report["recording_status"] == "partial"
    assert report["status"] is None and report["status_error"]


def test_inspect_rejects_a_path_that_is_not_a_session_directory(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        "sys.argv", ["body-integration", "inspect", str(tmp_path / "absent")]
    )
    assert main() == 2
    assert "Not a session directory" in capsys.readouterr().err


def _end(records, episode_id):
    return next(
        r
        for r in records
        if r["type"] == "episode_end" and r["episode_id"] == episode_id
    )


def _summary(records, episode_id):
    terminal = next(r for r in records if r["type"] == "session_end")
    return next(e for e in terminal["episodes"] if e["episode_id"] == episode_id)


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (
            lambda rs: _end(rs, "alpha").update(ticks=2),
            "episode_end_tick_count_mismatch",
        ),
        (
            lambda rs: _summary(rs, "beta").update(ticks=5),
            "session_end_tick_count_mismatch",
        ),
        (
            lambda rs: _summary(rs, "beta").update(trial_status="completed"),
            "trial_status_mismatch",
        ),
        (
            lambda rs: _end(rs, "beta").update(trial_status="not_started"),
            "not_started_with_ticks",
        ),
        (
            lambda rs: _summary(rs, "gamma").update(episode_id="delta"),
            "unplanned_episode",
        ),
        (
            lambda rs: rs.append(dict(_end(rs, "beta"))),
            "record_after_session_end",
        ),
    ],
)
def test_verified_but_contradictory_structure_fails(
    complete, tmp_path, monkeypatch, capsys, mutate, code
):
    copy = write_sealed_copy(complete, tmp_path / "copy", mutate)
    status, report, _ = run_cli(monkeypatch, capsys, copy)
    assert report["verified"] and not report["complete"]
    assert code in codes(report)
    assert status == 1


def test_tick_discontinuity_and_missing_session_end_are_warnings(
    complete, tmp_path, monkeypatch, capsys
):
    def mutate(records):
        next(r for r in records if r["type"] == "tick" and r["tick"] == 2)["tick"] = 7
        records[:] = [r for r in records if r["type"] != "session_end"]

    copy = write_sealed_copy(complete, tmp_path / "copy", mutate)
    status, report, _ = run_cli(monkeypatch, capsys, copy)
    assert status == 0 and report["complete"]
    assert codes(report, "warning") == ["tick_discontinuity", "missing_session_end"]


def test_workflow_shutdown_after_session_end_is_reported_not_rejected(
    complete, tmp_path
):
    shutdown = {
        "type": "workflow_shutdown",
        "session_status": "complete",
        "control_complete": True,
        "end_reason": "input_end",
        "primary_error": None,
        "body_shutdown": {"operations": []},
    }
    copy = write_sealed_copy(
        complete, tmp_path / "copy", lambda rs: rs.append(shutdown)
    )
    report = inspect_session(copy)
    assert report["complete"]
    assert report["workflow_shutdown"] == {
        "session_status": "complete",
        "control_complete": True,
        "end_reason": "input_end",
        "primary_error": None,
    }


def test_image_evidence_rejects_foreign_future_and_misplaced_references():
    record, _ = frame_record("beta", 1, 60_000_000, ("head_left",))
    base = record["camera_frames"]["head_left"]

    def as_camera(key, **changes):
        return dict(
            base,
            camera_id=key,
            frame_id=f"beta/1/{key}",
            **changes,
        )

    record["camera_frames"] = {
        "good": as_camera("good"),
        "foreign": as_camera("foreign", clock_id="camera_device"),
        "future": as_camera("future", available_time_ns=80_000_000),
        "late_source": as_camera("late_source", source_time_ns=70_000_000),
        "misplaced": as_camera("misplaced", capture_id="alpha/1"),
        "encoding": as_camera("encoding", encoding="bgr8"),
    }
    evidence = camera_frame_evidence(record, MANIFEST)
    assert {key: item["reason"] for key, item in evidence.items()} == {
        "good": "",
        "foreign": "foreign_clock",
        "future": "future_image",
        "late_source": "future_image",
        "misplaced": "wrong_episode_or_tick",
        "encoding": "unsupported_encoding",
    }
    assert evidence["good"]["timing"] == "session"


def test_v2_single_camera_alias_requires_the_same_evidence_as_a_camera_frame():
    record, _ = frame_record("alpha", 0, 0, ("head_center",))
    reference = record.pop("camera_frames")["head_center"]
    expected = {
        "frame_id": "missing_frame_identity",
        "capture_id": "missing_frame_identity",
        "available_time_ns": "unknown_time",
        "clock_id": "unknown_clock",
    }
    for missing, reason in expected.items():
        record["head_image"] = {k: v for k, v in reference.items() if k != missing}
        assert camera_frame_evidence(record, MANIFEST)["head_center"]["reason"] == (
            reason
        )
    record["head_image"] = reference
    assert camera_frame_evidence(record, MANIFEST)["head_center"] == {
        "camera_id": "head_center",
        "path": reference["path"],
        "reason": "",
        "timing": "session",
    }


def test_legacy_single_head_image_is_counted_but_marked_unknown(tmp_path):
    path = tmp_path / "legacy"
    with SessionWriter(
        path, {"session_id": "legacy", "schema_version": 1, "clock_id": "session"}
    ) as writer:
        writer.append({"type": "episode_start", "episode_id": "one"})
        record, _images = frame_record("one", 0, 0, ("head_center",))
        record["head_image"] = {
            "path": record.pop("camera_frames")["head_center"]["path"]
        }
        write_image_bytes(path, record)
        writer.append(record)
        writer.append({"type": "episode_end", "episode_id": "one"})
    report = inspect_session(path)
    assert report["complete"] and report["schema_version"] == 1
    assert codes(report, "warning") == []
    camera = by_id(report)["one"]["cameras"]["head_center"]
    assert (camera["causal_frames"], camera["timing"]) == (1, {"legacy_unknown": 1})


def test_verified_unclosed_episode_is_a_structural_error(complete, tmp_path):
    def mutate(records):
        records[:] = [
            r
            for r in records
            if not (r["type"] == "episode_end" and r["episode_id"] == "beta")
        ]

    report = inspect_session(write_sealed_copy(complete, tmp_path / "copy", mutate))
    assert report["verified"] and not report["complete"]
    assert "unclosed_episode" in codes(report)


def test_v2_head_image_alias_mismatch_is_a_structural_error(complete, tmp_path):
    def mutate(records):
        tick = next(r for r in records if r.get("camera_frames"))
        tick["head_image"] = dict(tick["head_image"], capture_id="elsewhere/0")

    report = inspect_session(write_sealed_copy(complete, tmp_path / "copy", mutate))
    assert report["verified"] and not report["complete"]
    assert "head_image_mismatch" in codes(report)
    episode = by_id(report)["alpha"]
    assert episode["head_image_mismatches"] == 1


def test_malformed_annotation_names_are_counted_without_crashing(complete, tmp_path):
    def mutate(records):
        index = next(
            i
            for i, r in enumerate(records)
            if r["type"] == "episode_end" and r["episode_id"] == "alpha"
        )
        records.insert(
            index,
            {
                "type": "annotation",
                "episode_id": "alpha",
                "name": {"nested": "not-a-name"},
                "time_ns": 15_000_000,
                "clock_id": "session",
                "data": {},
            },
        )

    report = inspect_session(write_sealed_copy(complete, tmp_path / "copy", mutate))
    assert report["complete"]
    assert by_id(report)["alpha"]["annotations"]["count"] == 2


def test_retired_viewer_cli_verb_is_removed(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        ["body-integration", "play" + "back", str(tmp_path / "session")],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_recording_state_is_reported_and_fails(complete, monkeypatch, capsys):
    status = json.loads((complete / "status.json").read_text())
    status = {key: status[key] for key in ("format", "status", "submitted", "written")}
    status["status"] = "recording"
    (complete / "status.json").write_text(json.dumps(status) + "\n")
    code, report, _ = run_cli(monkeypatch, capsys, complete)
    assert code == 1
    assert report["recording_status"] == "recording"
    assert report["records"]["count"] == 10


def test_participant_input_notices_and_sequence_gaps_are_reported(complete, tmp_path):
    def mutate(records):
        tick = next(r for r in records if r["type"] == "tick" and r["tick"] == 1)
        tick["participant_inputs"] = {
            "notices": [
                {"kind": "input_discontinuity", "sequence_gap": 2},
                {"kind": "input_dropped"},
            ]
        }

    report = inspect_session(write_sealed_copy(complete, tmp_path / "copy", mutate))
    alpha = by_id(report)["alpha"]
    assert alpha["input_notices"] == {"input_discontinuity": 1, "input_dropped": 1}
    assert alpha["input_sequence_gap"] == 2


def test_camera_id_must_match_its_frame_key():
    record, _ = frame_record("beta", 1, 60_000_000, ("head_left",))
    record["camera_frames"] = {
        "head_right": dict(record["camera_frames"]["head_left"], camera_id="head_left")
    }
    evidence = camera_frame_evidence(record, MANIFEST)
    assert evidence["head_right"]["reason"] == "wrong_camera_id"


def test_rejected_image_evidence_is_counted_per_camera(complete, tmp_path):
    def mutate(records):
        tick = next(r for r in records if r.get("camera_frames") and r["tick"] == 0)
        tick["camera_frames"]["head_right"]["clock_id"] = "camera_device"

    report = inspect_session(write_sealed_copy(complete, tmp_path / "copy", mutate))
    camera = by_id(report)["alpha"]["cameras"]["head_right"]
    assert (camera["frames"], camera["causal_frames"]) == (1, 0)
    assert camera["rejected"] == {"foreign_clock": 1}
    assert report["complete"]


def test_inspection_never_imports_a_gui_toolkit(complete):
    script = (
        "import sys\n"
        "from body_integration_toolkit.cli import main\n"
        f"sys.argv = ['body-integration', 'inspect', {str(complete)!r}]\n"
        "code = main()\n"
        "assert not {'tkinter', 'glfw', 'mujoco'} & set(sys.modules), sys.modules\n"
        "raise SystemExit(code)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["complete"] is True
