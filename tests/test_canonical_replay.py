import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from body_integration_toolkit.configuration import load_experiment_config
from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.provenance import capture_dora_dataflow
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.runtime import backend_lifecycle
from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.scenario import Experiment, packets
from body_integration_toolkit.workflow.alignment import WorkflowAligner
from body_integration_toolkit.workflow.control import WorkflowControlRunner
from body_integration_toolkit.workflow.replay import (
    CANONICAL_REPLAY_INPUT_ADAPTER,
    CANONICAL_REPLAY_PACING,
    CanonicalReplayError,
    CanonicalReplayPlan,
    RecordedInputProducer,
    canonical_replay_provenance,
)
from tests.control_compare import first_control_difference
from tests.dataflow_helpers import write_dataflow_variant, write_short_dual_config
from tests.session_helpers import write_sealed_copy

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = ROOT / "configs/experiments/minimal.yaml"
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
DATAFLOW_ID = "canonical-replay-test"


def small_minimal(ticks: int = 4) -> Experiment:
    ex = Experiment.load(MINIMAL)
    ex.config["ticks_per_episode"] = ticks
    ex.validate()
    return ex


def record_minimal(path: Path, ticks: int = 4) -> Experiment:
    ex = small_minimal(ticks)
    run_session(ex, ex.episodes, packets(ex, ex.episodes), path, backend="mock")
    return ex


def tick_controls(messages):
    return [message for message in messages if message["control_kind"] == "tick"]


def test_live_and_replay_trial_controls_carry_explicit_trial_source(tmp_path):
    source = tmp_path / "source"
    ex = record_minimal(source)
    plan = CanonicalReplayPlan.load(source)

    replay_messages = plan.control_messages(ex, dataflow_id=DATAFLOW_ID)
    assert {message["trial_source"]["kind"] for message in replay_messages} == {
        "canonical_replay"
    }
    assert {
        message["trial_source"]["source_session_id"] for message in replay_messages
    } == {plan.source_session_id}

    from body_integration_toolkit.workflow.trial import trial_control_messages

    live_messages = trial_control_messages(ex, ex.episodes, dataflow_id=DATAFLOW_ID)
    assert {message["trial_source"]["kind"] for message in live_messages} == {
        "live_experiment"
    }


def test_legacy_rate_log_requires_and_supports_an_explicit_legacy_config(tmp_path):
    config = load_experiment_config(MINIMAL)
    config["period_ns"] = 20_000_000
    config["ticks_per_episode"] = 4
    config["controller"].update(
        max_age_ns=40_000_000,
        max_interval_ns=60_000_000,
        max_rotation_rad=0.2,
        max_step_m=0.008,
    )
    config["body"] = str(ROOT / "configs/bodies/left_xarm7.yaml")
    path = tmp_path / "legacy-20ms.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    legacy = Experiment.load(path)
    source = tmp_path / "legacy-source"
    run_session(
        legacy,
        legacy.episodes,
        packets(legacy, legacy.episodes),
        source,
        backend="mock",
    )
    plan = CanonicalReplayPlan.load(source)

    current = small_minimal(8)
    with pytest.raises(CanonicalReplayError, match="control period"):
        plan.validate_experiment(current, current.episodes)

    plan.validate_experiment(legacy, legacy.episodes)
    controls = tick_controls(plan.control_messages(legacy, dataflow_id=DATAFLOW_ID))
    assert [control["period_ns"] for control in controls] == [20_000_000] * len(
        controls
    )
    assert [control["time_ns"] for control in controls[:4]] == [
        0,
        20_000_000,
        40_000_000,
        60_000_000,
    ]


def zero_tick_solo_source(tmp_path: Path) -> tuple[Experiment, list[dict], Path]:
    ex = small_minimal(3)
    episodes = ex.select("solo")
    original = tmp_path / "zero-original"
    run_session(ex, episodes, packets(ex, episodes), original, backend="mock")

    def remove_ticks(records):
        records[:] = [record for record in records if record["type"] != "tick"]
        end = next(record for record in records if record["type"] == "episode_end")
        end["ticks"] = 0
        session = next(record for record in records if record["type"] == "session_end")
        summary = session["episodes"][0]
        summary["ticks"] = 0
        summary["commands"] = 0
        summary["rejected_commands"] = 0

    return (
        ex,
        episodes,
        write_sealed_copy(original, tmp_path / "zero-source", remove_ticks),
    )


def test_zero_tick_replay_boundaries_propagate_source_and_complete(tmp_path):
    ex, episodes, source = zero_tick_solo_source(tmp_path)
    plan = CanonicalReplayPlan.load(source)
    plan.validate_experiment(ex, episodes)
    messages = plan.control_messages(ex, dataflow_id=DATAFLOW_ID)

    assert [message["control_kind"] for message in messages] == [
        "episode_start",
        "episode_end",
        "session_end",
    ]

    aligner = WorkflowAligner(ex, dataflow_id=DATAFLOW_ID)
    producers = {
        who: RecordedInputProducer(plan, ex, who, dataflow_id=DATAFLOW_ID)
        for who in ("A", "B")
    }
    frames = []
    for control in messages:
        result = aligner.accept_control(control)
        if result is not None:
            frames.append(result.frame)
        for producer in producers.values():
            pose = producer.handle_control(control)
            if pose is not None:
                assembled = aligner.accept_pose(pose)
                if assembled is not None:
                    frames.append(assembled.frame)

    assert [frame["type"] for frame in frames] == [
        "episode_start",
        "episode_end",
        "session_end",
    ]
    for frame in frames:
        assert frame["trial_source"]["kind"] == "canonical_replay"
        assert frame["trial_source"]["source_session_id"] == plan.source_session_id

    records = []
    with backend_lifecycle(MockBackend(ex.body.arms)) as body:
        runner = WorkflowControlRunner(
            ex,
            episodes,
            body,
            emit_manifest=lambda _manifest: None,
            emit_record=records.append,
            emit_decision=lambda *_args: None,
        )
        runner.start()
        for frame in frames:
            runner.handle(frame)

    assert runner.finished
    assert [record["type"] for record in records] == [
        "episode_start",
        "episode_end",
        "session_end",
    ]
    assert records[1]["ticks"] == 0
    for record in records:
        assert record["trial_source"]["source_session_id"] == plan.source_session_id

    from body_integration_toolkit.workflow.replay import CanonicalReplayEvidenceTracker

    declaration = canonical_replay_provenance(source, None)
    tracker = CanonicalReplayEvidenceTracker(
        declared_source_session_id=declaration["source_session"]["session_id"]
    )
    for record in records:
        tracker.accept(record)
    evidence = tracker.finish()
    assert evidence["status"] == "confirmed"
    assert evidence["kind"] == "canonical_input_replay"
    assert evidence["confirmed_source_session_id"] == plan.source_session_id
    assert evidence["zero_tick_episodes"] == ["solo"]
    assert evidence["inputs"] == {}


def _trial_control_evidence(
    record_type: str, source_kind: str = "canonical_replay", source_id: str = "expected"
) -> dict:
    trial_source = {"kind": source_kind}
    if source_id:
        trial_source["source_session_id"] = source_id
    record = {"type": record_type, "trial_source": trial_source}
    if record_type != "session_end":
        record["episode_id"] = "episode"
    return record


def _canonical_stream_evidence(
    source_id: str, *, recorded_source_id: str | None = None
) -> dict:
    recorded_id = source_id if recorded_source_id is None else recorded_source_id
    return {
        "input_adapter": CANONICAL_REPLAY_INPUT_ADAPTER,
        "input_origin": {
            "kind": "sealed_session",
            "format": "canonical-replay-input/1",
            "source_session_id": source_id,
        },
        "recorded_input": {
            "kind": "canonical_replay",
            "source_session_id": recorded_id,
        },
    }


def _replay_evidence_records(
    streams: dict, *, trial_source_id: str = "expected"
) -> list[dict]:
    tick = _trial_control_evidence("tick", source_id=trial_source_id)
    tick["tick"] = 0
    tick["participant_inputs"] = {"streams": streams}
    return [
        _trial_control_evidence("episode_start", source_id=trial_source_id),
        tick,
        _trial_control_evidence("episode_end", source_id=trial_source_id),
        _trial_control_evidence("session_end", source_id=trial_source_id),
    ]


def _finish_replay_evidence(records: list[dict], declared: str = "expected") -> dict:
    from body_integration_toolkit.workflow.replay import CanonicalReplayEvidenceTracker

    tracker = CanonicalReplayEvidenceTracker(declared_source_session_id=declared)
    for record in records:
        tracker.accept(record)
    return tracker.finish()


def test_replay_evidence_rejects_mixed_trial_sources():
    records = _replay_evidence_records({"A": _canonical_stream_evidence("expected")})
    records[-1] = _trial_control_evidence(
        "session_end", source_kind="live_experiment", source_id=""
    )

    evidence = _finish_replay_evidence(records)

    assert evidence["status"] == "rejected"
    assert evidence["kind"] == "not_canonical_input_replay"
    assert evidence["checks"]["trial_source_consistent"] is False
    assert evidence["trial_source"]["kind"] == "mixed"


def test_replay_evidence_rejects_mixed_live_and_recorded_inputs():
    streams = {
        "A": _canonical_stream_evidence("expected"),
        "B": {
            "input_adapter": "deterministic_synthetic",
            "input_origin": {"kind": "deterministic_generator"},
        },
    }

    evidence = _finish_replay_evidence(_replay_evidence_records(streams))

    assert evidence["status"] == "rejected"
    assert evidence["inputs"]["A"]["evidence"] == "canonical_replay"
    assert evidence["inputs"]["B"]["evidence"] == "live_or_other"
    assert evidence["checks"]["consumed_inputs_consistent"] is False


def test_replay_evidence_distinguishes_mismatched_input_source_sessions():
    streams = {
        "A": _canonical_stream_evidence("expected"),
        "B": _canonical_stream_evidence("other-source"),
    }

    evidence = _finish_replay_evidence(_replay_evidence_records(streams))

    assert evidence["status"] == "rejected"
    assert evidence["inputs"]["B"]["evidence"] == "canonical_replay"
    assert evidence["inputs"]["B"]["source_session_ids"] == ["other-source"]
    assert evidence["checks"]["consumed_inputs_match_declaration"] is False


def test_replay_evidence_rejects_inconsistent_input_origin_evidence():
    streams = {
        "A": _canonical_stream_evidence(
            "expected", recorded_source_id="different-recorded-source"
        )
    }

    evidence = _finish_replay_evidence(_replay_evidence_records(streams))

    assert evidence["status"] == "rejected"
    assert evidence["inputs"]["A"]["evidence"] == "inconsistent"
    assert evidence["checks"]["input_evidence_consistent"] is False


def test_recorded_input_reemits_verbatim_samples_and_multi_episode_times(tmp_path):
    source = tmp_path / "source"
    ex = record_minimal(source)
    plan = CanonicalReplayPlan.load(source)
    plan.validate_experiment(ex, ex.episodes)
    messages = plan.control_messages(ex, dataflow_id=DATAFLOW_ID)
    controls = tick_controls(messages)
    _manifest, records = read_session(source)
    source_ticks = [record for record in records if record["type"] == "tick"]

    assert [episode.episode_id for episode in plan.episodes] == ["solo", "shared"]
    assert len(controls) == len(source_ticks) == 8
    assert [
        (c["episode_id"], c["tick"], c["time_ns"], c["decision_ns"]) for c in controls
    ] == [
        (r["episode_id"], r["tick"], r["time_ns"], r["decision_ns"])
        for r in source_ticks
    ]
    assert [message["control_kind"] for message in messages] == (
        ["episode_start"]
        + ["tick"] * 4
        + ["episode_end"]
        + ["episode_start"]
        + ["tick"] * 4
        + ["episode_end"]
        + ["session_end"]
    )

    producers = {
        who: RecordedInputProducer(plan, ex, who, dataflow_id=DATAFLOW_ID)
        for who in ("A", "B")
    }
    for control in controls:
        record = plan.tick_record(control["episode_id"], control["tick"])
        pose_a = producers["A"].handle_control(control)
        assert pose_a is not None
        expected = {arm: record["raw_inputs"][arm]["A"] for arm in ex.arm_ids}
        assert pose_a["samples"] == expected
        assert pose_a["poses"] == {
            arm: sample["pose"] for arm, sample in expected.items()
        }
        assert pose_a["input_adapter"] == CANONICAL_REPLAY_INPUT_ADAPTER
        assert pose_a["input_origin"]["source_session_id"] == plan.source_session_id
        first = next(iter(expected.values()))
        assert (
            pose_a["source_epoch"],
            pose_a["sequence"],
            pose_a["time_ns"],
            pose_a["decision_ns"],
        ) == (
            first["source_epoch"],
            first["sequence"],
            record["time_ns"],
            record["decision_ns"],
        )
        pose_b = producers["B"].handle_control(control)
        if control["episode_id"] == "solo":
            assert pose_b is None
        else:
            assert pose_b is not None
            assert pose_b["samples"] == {
                arm: record["raw_inputs"][arm]["B"] for arm in ex.arm_ids
            }


def test_replay_never_fabricates_missing_operator_input(tmp_path):
    source = tmp_path / "source"
    ex = record_minimal(source)

    def remove_b(records):
        tick = next(
            record
            for record in records
            if record["type"] == "tick"
            and record["episode_id"] == "shared"
            and record["tick"] == 1
        )
        for arm_inputs in tick["raw_inputs"].values():
            del arm_inputs["B"]

    altered = write_sealed_copy(source, tmp_path / "missing-b", remove_b)
    plan = CanonicalReplayPlan.load(altered)
    control = next(
        message
        for message in plan.control_messages(ex, dataflow_id=DATAFLOW_ID)
        if message["control_kind"] == "tick"
        and message["episode_id"] == "shared"
        and message["tick"] == 1
    )
    assert (
        RecordedInputProducer(plan, ex, "B", dataflow_id=DATAFLOW_ID).handle_control(
            control
        )
        is None
    )
    assert (
        RecordedInputProducer(plan, ex, "A", dataflow_id=DATAFLOW_ID).handle_control(
            control
        )
        is not None
    )


def test_replay_rejects_partial_input_instead_of_fabricating_an_arm(tmp_path):
    config = load_experiment_config(DUAL)
    config["ticks_per_episode"] = 3
    config["episodes"] = [
        episode for episode in config["episodes"] if episode["id"] == "equal"
    ]
    config["body"] = str(ROOT / "configs/bodies/dual_xarm7.yaml")
    path = tmp_path / "dual.yaml"
    path.write_text(yaml.safe_dump(config))
    ex = Experiment.load(path)
    source = tmp_path / "dual-source"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), source, backend="mock")

    def remove_one_arm(records):
        tick = next(record for record in records if record["type"] == "tick")
        del tick["raw_inputs"]["left_arm"]["B"]

    altered = write_sealed_copy(source, tmp_path / "partial-b", remove_one_arm)
    plan = CanonicalReplayPlan.load(altered)
    control = next(
        message
        for message in plan.control_messages(ex, dataflow_id=DATAFLOW_ID)
        if message["control_kind"] == "tick"
    )
    with pytest.raises(CanonicalReplayError, match="partial canonical input"):
        RecordedInputProducer(plan, ex, "B", dataflow_id=DATAFLOW_ID).handle_control(
            control
        )


def three_trial_source(tmp_path: Path) -> tuple[Experiment, Path]:
    ex = Experiment.load(MINIMAL)
    ex.config["ticks_per_episode"] = 3
    template = copy.deepcopy(ex.episodes[0])
    ex.config["episodes"] = []
    for index in range(1, 4):
        episode = copy.deepcopy(template)
        episode["id"] = f"trial_{index}"
        ex.config["episodes"].append(episode)
    ex.validate()
    source = tmp_path / "three-source"
    run_session(ex, ex.episodes, packets(ex, ex.episodes), source, backend="mock")
    return ex, source


def test_control_messages_reproduce_stopped_multi_episode_structure(tmp_path):
    ex, source = three_trial_source(tmp_path)

    def make_stopped(records):
        kept = []
        for record in records:
            if record.get("episode_id") == "trial_3":
                continue
            if (
                record["type"] == "tick"
                and record["episode_id"] == "trial_2"
                and record["tick"] == 2
            ):
                continue
            if record["type"] == "episode_end" and record["episode_id"] == "trial_2":
                record.update(
                    trial_status="stopped", end_reason="operator_stop", ticks=2
                )
            if record["type"] == "session_end":
                record.update(session_status="stopped", end_reason="operator_stop")
                record["episodes"] = [
                    {
                        "episode_id": "trial_1",
                        "trial_status": "completed",
                        "end_reason": "input_end",
                        "ticks": 3,
                        "commands": 0,
                        "rejected_commands": 0,
                    },
                    {
                        "episode_id": "trial_2",
                        "trial_status": "stopped",
                        "end_reason": "operator_stop",
                        "ticks": 2,
                        "commands": 0,
                        "rejected_commands": 0,
                    },
                    {
                        "episode_id": "trial_3",
                        "trial_status": "not_started",
                        "end_reason": "operator_stop",
                        "ticks": 0,
                        "commands": 0,
                        "rejected_commands": 0,
                    },
                ]
            kept.append(record)
        records[:] = kept

    stopped = write_sealed_copy(source, tmp_path / "stopped", make_stopped)
    plan = CanonicalReplayPlan.load(stopped)
    plan.validate_experiment(ex, ex.episodes)
    messages = plan.control_messages(ex, dataflow_id=DATAFLOW_ID)
    controls = tick_controls(messages)

    assert [episode.episode_id for episode in plan.episodes] == ["trial_1", "trial_2"]
    assert [(item["episode_id"], item["tick"]) for item in controls] == [
        ("trial_1", 0),
        ("trial_1", 1),
        ("trial_1", 2),
        ("trial_2", 0),
        ("trial_2", 1),
    ]
    episode_ends = [
        message for message in messages if message["control_kind"] == "episode_end"
    ]
    assert [
        (item["episode_id"], item["trial_status"], item["end_reason"])
        for item in episode_ends
    ] == [
        ("trial_1", "completed", "input_end"),
        ("trial_2", "stopped", "operator_stop"),
    ]
    final = messages[-1]
    assert final["control_kind"] == "session_end"
    assert final["session_status"] == "stopped"
    assert final["end_reason"] == "operator_stop"


def test_replay_replaced_nodes_follow_graph_and_content_after_renaming(tmp_path):
    source = tmp_path / "source"
    record_minimal(source)
    control = tmp_path / "renamed_trial_source.py"
    recorded = tmp_path / "renamed_recorded_input.py"
    align = tmp_path / "renamed_align.py"
    fusion = tmp_path / "renamed_fusion.py"
    shutil.copy(ROOT / "nodes/replay_experiment.py", control)
    shutil.copy(ROOT / "nodes/sources/replay.py", recorded)
    shutil.copy(ROOT / "nodes/align.py", align)
    shutil.copy(ROOT / "nodes/controllers/weighted_fusion_measured.py", fusion)
    descriptor = {
        "nodes": [
            {
                "id": "experiment",
                "path": str(control),
                "inputs": {"receipt": "controller/control_receipt"},
                "outputs": ["trial_control"],
            },
            {
                "id": "input_a",
                "path": str(recorded),
                "args": "A",
                "inputs": {"trial_control": "experiment/trial_control"},
                "outputs": ["participant_pose"],
            },
            {
                "id": "input_b",
                "path": str(recorded),
                "args": "B",
                "inputs": {"trial_control": "experiment/trial_control"},
                "outputs": ["participant_pose"],
            },
            {
                "id": "align",
                "path": str(align),
                "inputs": {
                    "trial_control": "experiment/trial_control",
                    "participant_pose_a": "input_a/participant_pose",
                    "participant_pose_b": "input_b/participant_pose",
                },
                "outputs": ["aligned_input"],
            },
            {
                "id": "controller",
                "path": str(fusion),
                "inputs": {"aligned_input": "align/aligned_input"},
                "outputs": ["control_receipt"],
            },
        ]
    }

    capture = capture_dora_dataflow(descriptor, cwd=tmp_path)
    provenance = canonical_replay_provenance(source, capture)
    roles = {
        (item["role"], item.get("operator_id")) for item in provenance["replaced_nodes"]
    }

    assert roles == {
        ("deterministic_trial_control", None),
        ("recorded_input", "A"),
        ("recorded_input", "B"),
        ("fusion_replacement", None),
    }
    assert all(
        item["path"].endswith(
            (
                "renamed_trial_source.py",
                "renamed_recorded_input.py",
                "renamed_fusion.py",
            )
        )
        for item in provenance["replaced_nodes"]
    )


def dora_executable() -> Path:
    executable = Path(sys.executable).with_name("dora")
    if executable.is_file():
        return executable
    found = shutil.which("dora")
    if found is None:
        pytest.skip("dora CLI is not installed")
    return Path(str(found))


def flow_with_config(base: str, config: Path, output: Path) -> Path:
    return write_dataflow_variant(
        ROOT / base,
        output,
        env={"BIT_CONFIG": config},
    )


def run_flow(
    flow: Path,
    output: Path,
    *,
    source: Path | None = None,
    episode: str = "equal",
    timeout=60,
):
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(Path(sys.executable).parent.parent)
    env["BIT_OUTPUT"] = str(output)
    env["BIT_EPISODE"] = episode
    if source is not None:
        env["BIT_REPLAY_SESSION"] = str(source)
    return subprocess.run(
        [str(dora_executable()), "run", str(flow)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def test_mock_dataflow_canonical_replay_is_deterministic_and_inspectable(tmp_path):
    config = write_short_dual_config(tmp_path, ticks=8)
    original_flow = flow_with_config(
        "dataflows/mock.yml", config, tmp_path / "original.yml"
    )
    replay_flow = flow_with_config(
        "dataflows/mock_replay.yml", config, tmp_path / "replay.yml"
    )
    original_output = tmp_path / "original-session"
    replay_output = tmp_path / "replay-session"

    original = run_flow(original_flow, original_output)
    assert original.returncode == 0, original.stdout + original.stderr
    replayed = run_flow(replay_flow, replay_output, source=original_output)
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr

    original_manifest, original_records = read_session(original_output)
    replay_manifest, replay_records = read_session(replay_output)
    assert first_control_difference(original_records, replay_records) is None
    assert [
        record["raw_inputs"] for record in original_records if record["type"] == "tick"
    ] == [record["raw_inputs"] for record in replay_records if record["type"] == "tick"]
    assert replay_manifest["replay_of"] is None

    terminal = replay_records[-1]
    evidence = terminal["replay_evidence"]
    assert terminal["type"] == "workflow_shutdown"
    assert evidence["status"] == "confirmed"
    assert evidence["kind"] == "canonical_input_replay"
    assert evidence["confirmed_source_session_id"] == original_manifest["session_id"]
    assert evidence["trial_source"]["kind"] == "canonical_replay"
    assert (
        evidence["trial_source"]["source_session_id"] == original_manifest["session_id"]
    )
    assert {who: item["evidence"] for who, item in evidence["inputs"].items()} == {
        "A": "canonical_replay",
        "B": "canonical_replay",
    }
    assert all(
        item["source_session_ids"] == [original_manifest["session_id"]]
        for item in evidence["inputs"].values()
    )

    provenance = replay_manifest["replay_provenance"]
    assert provenance["source_session"]["session_id"] == original_manifest["session_id"]
    assert provenance["source_session"]["recording_status"] == "complete"
    assert provenance["pacing"]["method"] == CANONICAL_REPLAY_PACING
    assert provenance["pacing"]["wall_clock_interactive_requests"] is False
    roles = {item["role"] for item in provenance["replaced_nodes"]}
    assert roles == {"deterministic_trial_control", "recorded_input"}
    assert {
        item.get("operator_id")
        for item in provenance["replaced_nodes"]
        if item["role"] == "recorded_input"
    } == {"A", "B"}
    assert replay_manifest["initial_state"] == original_manifest["initial_state"]
    assert (
        provenance["initial_state"]["source_manifest_initial_state"]
        == (original_manifest["initial_state"])
    )
    assert {
        stream["trajectory_generator"] for stream in replay_manifest["input_streams"]
    } == {"recorded_canonical_input"}

    inspection = subprocess.run(
        [
            sys.executable,
            "-m",
            "body_integration_toolkit.cli",
            "inspect",
            str(replay_output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert inspection.returncode == 0, inspection.stdout + inspection.stderr
    report = json.loads(inspection.stdout)
    assert report["complete"] is True
    assert report["session_id"] == replay_manifest["session_id"]
    assert report["replay_of"] == original_manifest["session_id"]
    episodes = {item["episode_id"]: item for item in report["episodes"]}
    assert episodes["equal"]["tick_records"] == 8


def test_stale_replay_session_env_is_not_confirmed_for_a_live_flow(tmp_path):
    config = write_short_dual_config(tmp_path, ticks=3)
    live_flow = flow_with_config("dataflows/mock.yml", config, tmp_path / "live.yml")
    source_output = tmp_path / "source-session"
    stale_output = tmp_path / "stale-live-session"

    source = run_flow(live_flow, source_output)
    assert source.returncode == 0, source.stdout + source.stderr
    stale = run_flow(live_flow, stale_output, source=source_output)
    assert stale.returncode == 0, stale.stdout + stale.stderr

    source_manifest, _source_records = read_session(source_output)
    manifest, records = read_session(stale_output)
    assert manifest["replay_of"] is None
    provenance = manifest["replay_provenance"]
    assert provenance["kind"] == "canonical_input_replay_declaration"
    assert provenance["confirmation"]["status"] == "pending_runtime_evidence"
    evidence = records[-1]["replay_evidence"]
    assert evidence["status"] == "rejected"
    assert evidence["kind"] == "not_canonical_input_replay"
    assert evidence["declared_source_session_id"] == source_manifest["session_id"]
    assert evidence["confirmed_source_session_id"] is None
    assert evidence["trial_source"]["kind"] == "live_experiment"
    assert {who: item["evidence"] for who, item in evidence["inputs"].items()} == {
        "A": "live_or_other",
        "B": "live_or_other",
    }


def test_renamed_replay_nodes_are_confirmed_by_runtime_evidence(tmp_path):
    config = write_short_dual_config(tmp_path, ticks=3)
    original_flow = flow_with_config(
        "dataflows/mock.yml", config, tmp_path / "original.yml"
    )
    original_output = tmp_path / "original-session"
    original = run_flow(original_flow, original_output)
    assert original.returncode == 0, original.stdout + original.stderr

    fork_nodes = tmp_path / "fork-nodes"
    shutil.copytree(ROOT / "nodes", fork_nodes)
    (fork_nodes / "replay_experiment.py").rename(fork_nodes / "renamed_trial_source.py")
    (fork_nodes / "sources" / "replay.py").rename(
        fork_nodes / "sources" / "renamed_recorded_input.py"
    )
    replay_flow = flow_with_config(
        "dataflows/mock_replay.yml", config, tmp_path / "renamed-replay.yml"
    )
    text = replay_flow.read_text().replace(str(ROOT / "nodes"), str(fork_nodes))
    text = text.replace("replay_experiment.py", "renamed_trial_source.py")
    text = text.replace("sources/replay.py", "sources/renamed_recorded_input.py")
    replay_flow.write_text(text)
    replay_output = tmp_path / "renamed-replay-session"
    replayed = run_flow(replay_flow, replay_output, source=original_output)
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr

    original_manifest, _ = read_session(original_output)
    replay_manifest, replay_records = read_session(replay_output)
    evidence = replay_records[-1]["replay_evidence"]
    assert evidence["status"] == "confirmed"
    assert evidence["confirmed_source_session_id"] == original_manifest["session_id"]
    implementations = {
        (item["role"], item.get("operator_id")): item["implementation"]
        for item in replay_manifest["replay_provenance"]["replaced_nodes"]
    }
    assert implementations[("deterministic_trial_control", None)] == (
        "canonical_replay_trial_control"
    )
    assert implementations[("recorded_input", "A")] == "canonical_replay_input"
    assert implementations[("recorded_input", "B")] == "canonical_replay_input"


def test_zero_tick_source_completes_in_the_replay_dataflow(tmp_path):
    _ex, _episodes, source = zero_tick_solo_source(tmp_path)
    config_data = load_experiment_config(ROOT / "configs/experiments/minimal.yaml")
    config_data["body"] = str(ROOT / "configs/bodies/left_xarm7.yaml")
    config = tmp_path / "zero-config.yml"
    config.write_text(yaml.safe_dump(config_data))
    flow = flow_with_config(
        "dataflows/mock_replay.yml", config, tmp_path / "zero-replay.yml"
    )
    output = tmp_path / "zero-replay-session"

    completed = run_flow(flow, output, source=source, episode="solo")
    assert completed.returncode == 0, completed.stdout + completed.stderr

    manifest, records = read_session(output)
    assert manifest["replay_of"] is None
    evidence = records[-1]["replay_evidence"]
    assert evidence["status"] == "confirmed"
    assert (
        evidence["confirmed_source_session_id"]
        == manifest["replay_provenance"]["source_session"]["session_id"]
    )
    assert evidence["zero_tick_episodes"] == ["solo"]
    episode_end = next(record for record in records if record["type"] == "episode_end")
    assert episode_end["ticks"] == 0
