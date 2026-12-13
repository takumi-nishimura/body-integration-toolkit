import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from body_integration_toolkit.recording import read_session, recover_records
from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.scenario import Experiment, packets
from tests.control_compare import first_control_difference
from tests.dataflow_helpers import (
    DATAFLOW_BASELINE_FILES,
    write_dataflow_variant,
    write_short_dual_config,
)

ROOT = Path(__file__).resolve().parents[1]
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
FLOWS = list(DATAFLOW_BASELINE_FILES)


def dora_executable():
    executable = Path(sys.executable).with_name("dora")
    if executable.is_file():
        return executable
    found = shutil.which("dora")
    if found is None:
        pytest.skip("dora CLI is not installed")
    return Path(str(found))


def dora_env(output: Path, monitor: Path | None = None, **extra):
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(Path(sys.executable).parent.parent)
    env["BIT_OUTPUT"] = str(output)
    env["BIT_EPISODE"] = "equal"
    if monitor is not None:
        env["BIT_MONITOR_OUTPUT"] = str(monitor)
    env.update(extra)
    return env


def run_flow(flow: Path, env, timeout=90):
    return subprocess.run(
        [str(dora_executable()), "run", str(flow)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def offscreen_renderer_unavailable_reason() -> str | None:
    try:
        mujoco = pytest.importorskip("mujoco")
        renderer = mujoco.Renderer(
            mujoco.MjModel.from_xml_string("<mujoco/>"), height=1, width=1
        )
    except Exception as exc:  # noqa: BLE001
        return f"offscreen OpenGL is unavailable: {exc}"
    renderer.close()
    return None


def test_offscreen_renderer_probe_reports_creation_failures(monkeypatch):
    import mujoco

    def broken_renderer(*args, **kwargs):
        raise RuntimeError("CGLError: invalid pixel format")

    monkeypatch.setattr(mujoco, "Renderer", broken_renderer)
    reason = offscreen_renderer_unavailable_reason()
    assert reason is not None
    assert "invalid pixel format" in reason


@pytest.mark.parametrize("flow", FLOWS)
def test_workflow_dataflows_validate(flow):
    result = subprocess.run(
        [str(dora_executable()), "validate", str(ROOT / flow)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reused_output_directory_fails_with_an_actionable_recorder_error(tmp_path):
    output = tmp_path / "occupied"
    output.mkdir()
    result = run_flow(ROOT / "dataflows/mock.yml", dora_env(output), timeout=30)
    combined = result.stdout + result.stderr

    assert result.returncode != 0
    assert "Choose a new session directory" in combined
    assert "recorder rejected control_manifest record 0: FileExistsError" in combined
    assert "Errno 17" not in combined
    assert "'accepted': False" not in combined
    assert "workflow shutdown record failed" not in combined
    assert "cannot join thread before it is started" not in combined
    assert "Could not initiate node" not in combined


def test_actual_modular_mock_run_matches_direct_replay_monitor_and_provenance(tmp_path):
    workflow_output = tmp_path / "workflow"
    monitor_path = tmp_path / "monitor.jsonl"
    result = run_flow(
        ROOT / "dataflows/mock.yml", dora_env(workflow_output, monitor_path)
    )
    assert result.returncode == 0, result.stdout + result.stderr

    direct_output = tmp_path / "direct"
    ex = Experiment.load(DUAL)
    episodes = ex.select("equal")
    run_session(ex, episodes, packets(ex, episodes), direct_output, backend="mock")
    _, direct_records = read_session(direct_output)
    manifest, workflow_records = read_session(workflow_output)
    assert manifest["initial_hands"] == workflow_records[0]["initial_hands"]
    assert "workflow/control.py" in manifest["code"]["files"]
    assert first_control_difference(direct_records, workflow_records) is None
    assert manifest["transport"] == "dora"
    assert len(manifest["dataflow_provenance"]["descriptor"]["nodes"]) == 8
    assert {
        item["node_id"] for item in manifest["dataflow_provenance"]["node_sources"]
    } == {
        "experiment",
        "input_a",
        "input_b",
        "align",
        "controller",
        "backend",
        "recorder",
        "monitor",
    }

    monitor = [json.loads(line) for line in monitor_path.read_text().splitlines()]
    candidates = [
        item["message"] for item in monitor if item["port"] == "fusion_candidate"
    ]
    receipts = [
        item["message"] for item in monitor if item["port"] == "control_receipt"
    ]
    body_results = [
        item["message"] for item in monitor if item["port"] == "body_result"
    ]
    body_states = [item["message"] for item in monitor if item["port"] == "body_state"]
    ticks = [record for record in workflow_records if record["type"] == "tick"]
    assert len(candidates) == 400
    assert len(receipts) == 203
    assert len(body_states) >= 400
    first = candidates[0]
    logged = ticks[first["tick"]]["targets"][first["target_id"]]["decision"]
    assert first["decision"]["raw_target"] == logged["raw_target"]
    assert first["decision"]["limited_target"] == logged["limited_target"]
    hand_states = [
        item
        for item in body_states
        if item.get("hand_states") and item.get("tick") is not None
    ]
    assert len(hand_states) == 400
    first_hand = hand_states[0]
    logged_hand = ticks[first_hand["tick"]]["hands"]["left_arm"]["observed_before"]
    assert (
        first_hand["hand_states"]["left_arm"]["opening_fraction"]
        == logged_hand["opening_fraction"]
    )
    accepted = [
        item
        for item in body_results
        if item.get("operation") == "send"
        and (item.get("send_result") or {}).get("accepted_target")
    ]
    logged_ids = {
        target["command_result"]["command_id"]
        for tick in ticks
        for target in tick["targets"].values()
        if target["command_result"]["command_id"] is not None
    }
    assert {item.get("command_id") for item in accepted} <= logged_ids
    terminal = workflow_records[-1]
    assert terminal["type"] == "workflow_shutdown"
    assert terminal["session_status"] == "complete"
    assert terminal["control_complete"] is True
    receipt = json.loads((workflow_output / "status.json").read_text())
    assert receipt["status"] == "complete"
    assert receipt["submitted"] == receipt["written"] == len(workflow_records)


@pytest.mark.parametrize("metadata", [None, {"rating": 4, "notes": ["安定", None]}])
def test_episode_end_metadata_matches_direct_and_lerobot(
    tmp_path, monkeypatch, metadata
):
    tick_count = 8
    config = write_short_dual_config(tmp_path, ticks=tick_count)
    ex = Experiment.load(config)
    episodes = ex.select("equal")
    end_fields = {"metadata": metadata} if metadata is not None else {}

    def rated_packets():
        for packet in packets(ex, episodes):
            if packet["type"] == "episode_end":
                packet.update(end_fields)
            yield packet

    direct = tmp_path / "direct"
    run_session(ex, episodes, rated_packets(), direct, backend="mock")

    script = tmp_path / "rated_experiment.py"
    script.write_text(
        "from runpy import run_path\n"
        "from body_integration_toolkit.workflow import trial\n"
        "original = trial.iter_trial_control_messages\n"
        "def rated_controls(*args, **kwargs):\n"
        "    for control in original(*args, **kwargs):\n"
        "        if control['control_kind'] == 'episode_end':\n"
        f"            control.update({end_fields!r})\n"
        "        yield control\n"
        "trial.iter_trial_control_messages = rated_controls\n"
        f"run_path({str(ROOT / 'nodes/experiment.py')!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    flow = write_dataflow_variant(
        ROOT / "dataflows/mock.yml",
        tmp_path / "rated.yml",
        env={"BIT_CONFIG": config},
        node_updates={"experiment": {"path": script}},
    )
    workflow = tmp_path / "workflow"
    result = run_flow(flow, dora_env(workflow), timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr

    tool = ROOT / "tools/lerobot"
    monkeypatch.syspath_prepend(str(tool))
    export_plan = importlib.import_module("export_plan")
    research = importlib.import_module("research_metadata")
    export_config = json.loads((tool / "mock.json").read_text())
    for output in (direct, workflow):
        manifest, records = read_session(output)
        ticks = [record for record in records if record["type"] == "tick"]
        assert [(tick["tick"], tick["time_ns"]) for tick in ticks] == [
            (index, index * ex.config["period_ns"]) for index in range(tick_count)
        ], output
        (end,) = [record for record in records if record["type"] == "episode_end"]
        assert end["ticks"] == tick_count, output
        assert ("metadata" in end) == (metadata is not None), output
        assert end.get("metadata") == metadata, output
        schema = export_plan.ExportSchema(manifest, export_config)
        plan = export_plan.plan_episodes(records, schema)
        (entry,) = research.research_metadata(manifest, records, plan)["episodes"]
        assert entry["end_metadata"] == end_fields.get("metadata", {})
        assert entry["outcome"]["ticks"] == tick_count, output


def test_alternate_b_producer_changes_only_b_inputs_and_accepted_targets(tmp_path):
    standard_output = tmp_path / "standard"
    alternate_output = tmp_path / "alternate"
    for output, flow in (
        (standard_output, "dataflows/mock.yml"),
        (alternate_output, "dataflows/mock_b_alternate.yml"),
    ):
        # The replacement example intentionally keeps the backend kind fixed in YAML;
        # a mock execution of the same wiring is not needed for this contract check.
        result = run_flow(ROOT / flow, dora_env(output), timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    _, standard = read_session(standard_output)
    _, alternate = read_session(alternate_output)
    left_a_standard = []
    left_a_alternate = []
    left_b_standard = []
    left_b_alternate = []
    accepted_standard = []
    accepted_alternate = []
    for s, a in zip(
        [r for r in standard if r["type"] == "tick"],
        [r for r in alternate if r["type"] == "tick"],
        strict=True,
    ):
        left_a_standard.append(s["raw_inputs"]["left_arm"]["A"])
        left_a_alternate.append(a["raw_inputs"]["left_arm"]["A"])
        left_b_standard.append(s["raw_inputs"]["left_arm"]["B"])
        left_b_alternate.append(a["raw_inputs"]["left_arm"]["B"])
        accepted_standard.append(
            s["targets"]["left_arm"]["command_result"]["accepted_target"]
        )
        accepted_alternate.append(
            a["targets"]["left_arm"]["command_result"]["accepted_target"]
        )
    assert left_a_standard == left_a_alternate
    assert left_b_standard != left_b_alternate
    assert accepted_standard != accepted_alternate


def test_fusion_replacement_runs_shared_workflow_in_measured_pose_mode(tmp_path):
    config = write_short_dual_config(tmp_path, ticks=4)
    flow = write_dataflow_variant(
        ROOT / "dataflows/dual_xarm7_mujoco_fusion_replace.yml",
        tmp_path / "fusion-replacement.yml",
        env={"BIT_CONFIG": config},
        node_updates={"backend": {"path": ROOT / "nodes/backends/mock.py"}},
    )
    output = tmp_path / "fusion-replacement-session"

    result = run_flow(flow, dora_env(output), timeout=60)

    assert result.returncode == 0, result.stdout + result.stderr
    manifest, records = read_session(output)
    ticks = [record for record in records if record["type"] == "tick"]
    assert manifest["control"]["mode"] == "measured_pose"
    assert len(ticks) == 4
    assert records[-1]["type"] == "workflow_shutdown"
    assert records[-1]["session_status"] == "complete"


def test_worker_failure_makes_the_dataflow_fail_instead_of_silently_completing(
    tmp_path,
):
    broken = write_dataflow_variant(
        ROOT / "dataflows/mock.yml",
        tmp_path / "broken.yml",
        node_updates={"input_b": {"args": "C"}},
    )
    result = run_flow(
        broken,
        dora_env(tmp_path / "session", BIT_CONTROL_TIMEOUT_S="2"),
        timeout=30,
    )
    assert result.returncode != 0
    assert "Unknown input participant" in result.stdout + result.stderr


def replacement_flow(
    tmp_path: Path,
    *,
    base: str,
    config: Path,
    body_script: Path | None = None,
    backend_kind: str | None = None,
    name: str = "flow.yml",
) -> Path:
    node_updates = None
    if body_script is not None:
        update: dict[str, object] = {"path": body_script}
        if backend_kind is not None:
            update["env"] = {"BIT_BACKEND_KIND": backend_kind}
        node_updates = {"backend": update}
    return write_dataflow_variant(
        ROOT / base,
        tmp_path / name,
        env={"BIT_CONFIG": config},
        node_updates=node_updates,
    )


def write_send_fault_body(tmp_path: Path, backend_class: str) -> Path:
    script = tmp_path / "fault_body.py"
    module = "backends.mock" if backend_class == "mock" else "backends.sim.mujoco"
    backend_node = (
        ROOT / "nodes/backends/mock.py"
        if backend_class == "mock"
        else ROOT / "nodes/backends/sim/mujoco.py"
    )
    script.write_text(
        "from runpy import run_path\n"
        f"from body_integration_toolkit.{module} import "
        + (
            "MockBackend as Backend\n"
            if backend_class == "mock"
            else "MujocoBackend as Backend\n"
        )
        + "attempts = 0\n"
        + (
            "original = Backend.send\n"
            if backend_class == "mock"
            else "original = Backend._write_arm_batch\n"
        )
        + (
            "def injected(self, target_id, target):\n"
            "    global attempts\n"
            "    if target_id == 'right_arm':\n"
            "        attempts += 1\n"
            "        if attempts == 3:\n"
            "            raise RuntimeError('verification: right-arm transport failed after left acceptance')\n"
            "    return original(self, target_id, target)\n"
            "Backend.send = injected\n"
            if backend_class == "mock"
            else "def injected(self, arm, target, ctrl):\n"
            "    global attempts\n"
            "    if arm is self._arms['right_arm']:\n"
            "        attempts += 1\n"
            "        if attempts == 3:\n"
            "            raise RuntimeError('verification: right-arm transport failed after left acceptance')\n"
            "    return original(self, arm, target, ctrl)\n"
            "Backend._write_arm_batch = injected\n"
        )
        + f"run_path({str(backend_node)!r}, run_name='__main__')\n"
    )
    return script


@pytest.mark.parametrize(
    ("backend_class", "base"),
    [
        ("mock", "dataflows/mock.yml"),
        ("mujoco", "dataflows/dual_xarm7_mujoco.yml"),
    ],
)
def test_right_send_failure_preserves_partial_acceptance_and_unknown(
    tmp_path, backend_class, base
):
    config = write_short_dual_config(tmp_path)
    body_script = write_send_fault_body(tmp_path, backend_class)
    flow = replacement_flow(
        tmp_path,
        base=base,
        config=config,
        body_script=body_script,
        backend_kind="mock" if backend_class == "mock" else "sim/mujoco",
    )
    output = tmp_path / "session"
    result = run_flow(flow, dora_env(output, BIT_CONTROL_TIMEOUT_S="5"), timeout=30)

    assert result.returncode != 0
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "invalid"
    assert "right-arm transport failed after left acceptance" in status["reason"]
    rows = list(recover_records(output))
    assert [row["type"] for row in rows] == [
        "episode_start",
        "tick",
        "tick",
        "tick",
        "workflow_shutdown",
    ]
    tick = rows[-2]
    assert tick["tick"] == 2
    assert tick["targets"]["left_arm"]["command_result"]["outcome"] == "accepted"
    assert tick["targets"]["right_arm"]["command_result"]["outcome"] == "unknown"
    assert rows[-1]["session_status"] == "invalid"
    assert rows[-1]["primary_error"]["type"] == "ControlExecutionError"
    with pytest.raises(Exception, match="invalid"):
        read_session(output)


def test_disconnect_failure_invalidates_session_and_close_is_not_repeated(tmp_path):
    count_path = tmp_path / "disconnect-count.txt"
    script = tmp_path / "fail_disconnect.py"
    script.write_text(
        "import os\n"
        "from runpy import run_path\n"
        "from body_integration_toolkit.backends.mock import MockBackend\n"
        "original = MockBackend.disconnect\n"
        "path = os.environ.get('BIT_DISCONNECT_COUNT')\n"
        "def fail_disconnect(self):\n"
        "    with open(path, 'a') as stream:\n"
        "        stream.write('disconnect\\n')\n"
        "    original(self)\n"
        "    raise RuntimeError('simulated final disconnect failure')\n"
        "MockBackend.disconnect = fail_disconnect\n"
        f"run_path({str(ROOT / 'nodes/backends/mock.py')!r}, run_name='__main__')\n"
    )
    config = write_short_dual_config(tmp_path)
    flow = replacement_flow(
        tmp_path,
        base="dataflows/mock.yml",
        config=config,
        body_script=script,
        backend_kind="mock",
    )
    output = tmp_path / "session"
    result = run_flow(
        flow,
        dora_env(
            output,
            BIT_CONTROL_TIMEOUT_S="5",
            BIT_DISCONNECT_COUNT=str(count_path),
        ),
        timeout=30,
    )

    assert result.returncode != 0
    assert count_path.read_text().splitlines() == ["disconnect"]
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "invalid"
    assert "simulated final disconnect failure" in status["reason"]
    rows = list(recover_records(output))
    assert len(rows) == 34
    assert rows[-1]["type"] == "workflow_shutdown"
    assert rows[-1]["session_status"] == "invalid"
    assert rows[-1]["control_complete"] is True
    with pytest.raises(Exception, match="invalid"):
        read_session(output)


def test_recorder_open_failure_prevents_enable_and_any_send(tmp_path):
    config = write_short_dual_config(tmp_path)
    flow = replacement_flow(tmp_path, base="dataflows/mock.yml", config=config)
    output = tmp_path / "session"
    output.mkdir()
    monitor = tmp_path / "monitor.jsonl"
    result = run_flow(
        flow,
        dora_env(output, monitor, BIT_CONTROL_TIMEOUT_S="2"),
        timeout=20,
    )

    assert result.returncode != 0
    operations = []
    if monitor.is_file():
        operations = [
            item["message"].get("operation")
            for line in monitor.read_text().splitlines()
            if (item := json.loads(line))["port"] == "body_result"
        ]
    assert "send" not in operations
    assert "enable" not in operations


def test_mujoco_dora_run_seals_shutdown_and_camera_evidence(tmp_path):
    unavailable = offscreen_renderer_unavailable_reason()
    if unavailable is not None:
        pytest.skip(unavailable)
    config = write_short_dual_config(tmp_path)
    flow = replacement_flow(
        tmp_path, base="dataflows/dual_xarm7_mujoco.yml", config=config
    )
    output = tmp_path / "session"
    result = run_flow(
        flow,
        dora_env(output, BIT_CAPTURE_EVERY="10", BIT_CONTROL_TIMEOUT_S="10"),
        timeout=90,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    manifest, records = read_session(output)
    assert records[-1]["type"] == "workflow_shutdown"
    assert records[-1]["session_status"] == "complete"
    camera_ticks = [record["tick"] for record in records if record.get("camera_frames")]
    assert camera_ticks == [0, 10, 20]
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "complete"
    assert len(status["images_sha256"]) == 9
    first = next(record for record in records if record.get("camera_frames"))
    for camera, ref in first["camera_frames"].items():
        assert ref["capture_id"] == f"equal/{first['tick']}"
        assert ref["frame_id"] == f"equal/{first['tick']}/{camera}"
        assert len(ref["rgb_sha256"]) == 64
        assert (output / ref["path"]).is_file()
    assert manifest["transport"] == "dora"
