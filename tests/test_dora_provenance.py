import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from body_integration_toolkit.provenance import capture_dora_dataflow
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.scenario import Experiment, packets

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = ROOT / "configs/experiments/minimal.yaml"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_capture_uses_runtime_descriptor_and_seales_relative_node_sources(tmp_path):
    flowdir = tmp_path / "flow"
    flowdir.mkdir()
    node_source = b"print('dirty local node')\n"
    monitor_source = b"print('monitor')\n"
    (flowdir / "local_node.py").write_bytes(node_source)
    (flowdir / "monitor.py").write_bytes(monitor_source)
    descriptor = {
        "env": {
            "BIT_CONFIG": "configs/experiments/minimal.yaml",
            "SECRET_TOKEN": "super-secret-value",
        },
        "nodes": [
            {
                "id": "synthetic",
                "path": "local_node.py",
                "args": "source wrong-name.yml",
                "inputs": {},
                "outputs": ["packet"],
                "env": {"LOCAL_SECRET": "node-secret"},
            },
            {
                "id": "controller",
                "path": "local_node.py",
                "args": "controller wrong-name.yml",
                "inputs": {"packet": "synthetic/packet"},
                "outputs": ["receipt"],
            },
            {
                "id": "audit-monitor",
                "path": "monitor.py",
                "inputs": {
                    "packet": {
                        "source": "synthetic/packet",
                        "queue_size": 100,
                        "queue_policy": "backpressure",
                    },
                    "receipt": "controller/receipt",
                },
                "outputs": [],
            },
        ],
    }

    capture = capture_dora_dataflow(descriptor, cwd=flowdir, dataflow_id="flow-1")
    provenance = capture.provenance

    assert provenance["format"] == "dora-dataflow-provenance/1"
    assert provenance["dataflow_id"] == "flow-1"
    assert len(provenance["descriptor"]["nodes"]) == 3
    assert provenance["descriptor"]["nodes"][2]["inputs"]["packet"] == {
        "source": "synthetic/packet",
        "queue_size": 100,
        "queue_policy": "backpressure",
    }
    assert provenance["descriptor"]["env"]["BIT_CONFIG"] == (
        "configs/experiments/minimal.yaml"
    )
    assert provenance["descriptor"]["env"]["SECRET_TOKEN"] == {
        "capture": "redacted",
        "length": 18,
    }
    assert provenance["descriptor"]["nodes"][0]["env"]["LOCAL_SECRET"] == {
        "capture": "redacted",
        "length": 11,
    }
    encoded = json.dumps(provenance, ensure_ascii=False)
    assert "super-secret-value" not in encoded
    assert "node-secret" not in encoded

    sources = {
        (item["node_id"], item["field"]): item for item in provenance["node_sources"]
    }
    synthetic = sources[("synthetic", "path")]
    controller = sources[("controller", "path")]
    monitor = sources[("audit-monitor", "path")]
    assert synthetic["declared_path"] == "local_node.py"
    assert Path(synthetic["resolved_path"]) == flowdir.resolve() / "local_node.py"
    assert synthetic["sha256"] == sha256(node_source)
    assert synthetic["capture"] == "sealed"
    assert synthetic["artifact"] in capture.sealed_files
    assert capture.sealed_files[synthetic["artifact"]] == node_source
    assert controller["artifact"] == synthetic["artifact"]
    assert capture.sealed_files[monitor["artifact"]] == monitor_source
    assert monitor["git"]["repository"] is None
    assert monitor["git"]["repo_relative_path"] is None
    assert monitor["git"]["tracked"] is False

    connections = {
        (item["target_node"], item["target_input"], item["source"])
        for item in provenance["connections"]
    }
    assert ("controller", "packet", "synthetic/packet") in connections
    assert ("audit-monitor", "packet", "synthetic/packet") in connections
    assert ("audit-monitor", "receipt", "controller/receipt") in connections


def test_same_relative_name_is_resolved_against_each_capture_cwd(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    first_bytes = b"print('first')\n"
    second_bytes = b"print('second')\n"
    (first / "node.py").write_bytes(first_bytes)
    (second / "node.py").write_bytes(second_bytes)
    descriptor = {
        "nodes": [{"id": "one", "path": "node.py", "inputs": {}, "outputs": []}]
    }

    one = capture_dora_dataflow(descriptor, cwd=first)
    two = capture_dora_dataflow(descriptor, cwd=second)
    one_source = one.provenance["node_sources"][0]
    two_source = two.provenance["node_sources"][0]

    assert one_source["sha256"] != two_source["sha256"]
    assert one.sealed_files[one_source["artifact"]] == first_bytes
    assert two.sealed_files[two_source["artifact"]] == second_bytes
    assert Path(one_source["resolved_path"]) == first.resolve() / "node.py"
    assert Path(two_source["resolved_path"]) == second.resolve() / "node.py"


def test_git_identity_reports_dirty_content_and_external_files_are_sealed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    tracked = repo / "node.py"
    tracked.write_text("print('committed')\n")
    subprocess.run(["git", "add", "node.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            "initial",
        ],
        cwd=repo,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    dirty_bytes = b"print('uncommitted')\n"
    tracked.write_bytes(dirty_bytes)
    external = tmp_path / "external"
    external.mkdir()
    external_bytes = b"print('outside any repository')\n"
    (external / "external_node.py").write_bytes(external_bytes)
    descriptor = {
        "nodes": [
            {"id": "dirty", "path": "node.py", "inputs": {}, "outputs": []},
            {
                "id": "external",
                "path": str(external / "external_node.py"),
                "inputs": {},
                "outputs": [],
            },
        ]
    }

    capture = capture_dora_dataflow(descriptor, cwd=repo)
    entries = {item["node_id"]: item for item in capture.provenance["node_sources"]}
    dirty = entries["dirty"]
    outside = entries["external"]

    assert dirty["git"]["repository"] == str(repo.resolve())
    assert dirty["git"]["repo_relative_path"] == "node.py"
    assert dirty["git"]["commit"] == commit
    assert dirty["git"]["tracked"] is True
    assert dirty["git"]["file_dirty"] is True
    assert dirty["git"]["worktree_dirty"] is True
    assert dirty["sha256"] == sha256(dirty_bytes)
    assert capture.sealed_files[dirty["artifact"]] == dirty_bytes
    assert outside["git"]["repository"] is None
    assert outside["git"]["repo_relative_path"] is None
    assert outside["git"]["tracked"] is False
    assert capture.sealed_files[outside["artifact"]] == external_bytes


def test_binary_or_non_utf8_node_is_hashed_but_not_copied(tmp_path):
    payload = b"\x00\x01\xffbinary"
    (tmp_path / "binary_node").write_bytes(payload)
    descriptor = {
        "nodes": [{"id": "binary", "path": "binary_node", "inputs": {}, "outputs": []}]
    }

    capture = capture_dora_dataflow(descriptor, cwd=tmp_path)
    entry = capture.provenance["node_sources"][0]

    assert entry["capture"] == "hash-only"
    assert entry["content_kind"] == "binary-or-non-utf8"
    assert entry["artifact"] is None
    assert entry["sha256"] == sha256(payload)
    assert capture.sealed_files == {}
    assert any("binary" in item for item in capture.provenance["limitations"])
    assert any("dynamic" in item.lower() for item in capture.provenance["limitations"])


def test_run_session_embeds_capture_and_seales_its_files(tmp_path):
    flowdir = tmp_path / "flow"
    flowdir.mkdir()
    source = b"print('captured')\n"
    (flowdir / "node.py").write_bytes(source)
    descriptor = {
        "nodes": [
            {
                "id": "controller",
                "path": "node.py",
                "inputs": {"packet": "synthetic/packet"},
                "outputs": ["receipt"],
            }
        ]
    }
    capture = capture_dora_dataflow(descriptor, cwd=flowdir, dataflow_id="unit-flow")
    from body_integration_toolkit.runtime import run_session

    ex = Experiment.load(MINIMAL)
    episodes = ex.select("solo")
    output = tmp_path / "session"
    run_session(ex, episodes, packets(ex, episodes), output, dataflow=capture)

    manifest, _ = read_session(output)
    provenance = manifest["dataflow_provenance"]
    assert manifest["dataflow"] is None
    assert provenance["dataflow_id"] == "unit-flow"
    assert len(provenance["descriptor"]["nodes"]) == 1
    entry = provenance["node_sources"][0]
    artifact = output / entry["artifact"]
    assert artifact.read_bytes() == source
    receipt = json.loads((output / "status.json").read_text())
    assert receipt["artifacts_sha256"][entry["artifact"]] == sha256(source)
    assert receipt["manifest_sha256"] == sha256((output / "manifest.json").read_bytes())


def test_actual_dora_run_records_renamed_flow_third_node_and_connections(tmp_path):
    pytest.importorskip("dora")
    executable = Path(sys.executable).with_name("dora")
    if not executable.is_file():
        found = shutil.which("dora")
        if found is None:
            pytest.skip("dora CLI is not installed")
        assert found is not None
        executable = Path(found)

    fork = tmp_path / "fork"
    shutil.copytree(ROOT / "nodes", fork / "nodes")
    shutil.copytree(ROOT / "configs", fork / "configs")
    shutil.copy(
        ROOT / "tests/fixtures/provenance_probe.py", fork / "nodes/provenance_probe.py"
    )
    flowdir = fork / "dataflows"
    flowdir.mkdir(parents=True)
    external = tmp_path / "external"
    external.mkdir()
    monitor = external / "audit_monitor.py"
    monitor.write_text(
        "from dora import Node\n"
        "node = Node()\n"
        "for event in node:\n"
        "    if event['type'] in {'INPUT_CLOSED', 'STOP', 'ERROR'}:\n"
        "        break\n"
    )
    flow = flowdir / "renamed_audit_flow.yml"
    flow.write_text(
        "env:\n"
        "  BIT_CONFIG: configs/experiments/minimal.yaml\n"
        "  BIT_BACKEND: mock\n"
        "nodes:\n"
        "  - id: synthetic\n"
        "    path: ../nodes/provenance_probe.py\n"
        "    args: source unrelated_original.yml\n"
        "    inputs:\n"
        "      receipt: controller/receipt\n"
        "    outputs: [packet]\n"
        "  - id: controller\n"
        "    path: ../nodes/provenance_probe.py\n"
        "    args: controller unrelated_original.yml\n"
        "    inputs:\n"
        "      packet: synthetic/packet\n"
        "    outputs: [receipt]\n"
        "  - id: audit-monitor\n"
        "    path: ../../external/audit_monitor.py\n"
        "    inputs:\n"
        "      packet: synthetic/packet\n"
        "      receipt: controller/receipt\n"
        "    outputs: []\n"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    output = tmp_path / "dora-session"
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(Path(sys.executable).parent.parent)
    env["BIT_OUTPUT"] = str(output)
    env["BIT_EPISODE"] = "solo"
    result = subprocess.run(
        [str(executable), "run", str(flow)],
        cwd=elsewhere,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    manifest, _ = read_session(output)
    provenance = manifest["dataflow_provenance"]
    assert len(provenance["descriptor"]["nodes"]) == 3
    assert {node["id"] for node in provenance["descriptor"]["nodes"]} == {
        "synthetic",
        "controller",
        "audit-monitor",
    }
    entries = {item["node_id"]: item for item in provenance["node_sources"]}
    assert entries["audit-monitor"]["sha256"] == sha256(monitor.read_bytes())
    artifact = output / entries["audit-monitor"]["artifact"]
    assert artifact.read_bytes() == monitor.read_bytes()
    connections = {
        (item["target_node"], item["target_input"], item["source"])
        for item in provenance["connections"]
    }
    assert ("audit-monitor", "packet", "synthetic/packet") in connections
    assert ("audit-monitor", "receipt", "controller/receipt") in connections
    assert ("controller", "packet", "synthetic/packet") in connections
    receipt = json.loads((output / "status.json").read_text())
    assert receipt["artifacts_sha256"][entries["audit-monitor"]["artifact"]] == sha256(
        monitor.read_bytes()
    )
