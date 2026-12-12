import importlib
import math
from pathlib import Path
from typing import Any

import pytest

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.controllers import (
    Controller,
    ControllerConfig,
    WeightedFusion,
    controller_types,
    create_controller,
    resolve_controller_type,
)
from body_integration_toolkit.controllers import runner as controller_runner
from body_integration_toolkit.controllers.weighted_fusion import Sample
from body_integration_toolkit.recording import SessionError
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.sources import ScriptedSource
from body_integration_toolkit.transport import arrow_packet
from body_integration_toolkit.workflow.alignment import WorkflowAligner
from body_integration_toolkit.workflow.backend_client import RemoteBackendError
from body_integration_toolkit.workflow.body_server import (
    BODY_RESULT_MESSAGE,
    WorkflowBodyServer,
)
from body_integration_toolkit.workflow.control import WORKFLOW_SHUTDOWN_RECORD
from body_integration_toolkit.workflow.messages import (
    WorkflowMessageError,
    WorkflowShutdown,
)
from body_integration_toolkit.workflow.recorder import RecordRejected, receipt_for
from body_integration_toolkit.workflow.trial import trial_control_messages
from tests.dataflow_helpers import write_short_dual_config

ROOT = Path(__file__).resolve().parents[1]
DATAFLOW_ID = "controller-runner-test"
LIMITS: dict[str, Any] = {
    "max_age_ns": 15,
    "max_interval_ns": 20,
    "max_rotation_rad": 2.0,
    "max_step_m": 0.5,
}
MODES = ("previous_target", "measured_pose")


def pose(x: float, y: float = 0.0, z: float = 0.0, q=(0.0, 0.0, 0.0, 1.0)) -> Pose:
    return Pose((x, y, z), q)


def sample(op: str, t: int, p: Pose | None, *, epoch: int = 0) -> Sample:
    return Sample(op, epoch, t, t, t, p)


H = math.sqrt(0.5)


# --- Configuration and registry ------------------------------------------------------


def test_controller_config_defaults_and_control_mapping():
    config = ControllerConfig()
    assert (config.controller_type, config.mode, config.parameters) == (
        "weighted_fusion",
        "previous_target",
        {},
    )
    control = {"mode": "previous_target", **LIMITS}
    built = ControllerConfig.from_control(control)
    assert built.mode == "previous_target"
    assert built.parameters == LIMITS
    assert built.controller_kwargs() == control
    measured = ControllerConfig.from_control(control, mode_override="measured_pose")
    assert measured.mode == "measured_pose"
    assert control["mode"] == "previous_target"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"controller_type": ""},
        {"mode": ""},
        {"controller_type": None},
        {"parameters": {"mode": "measured_pose"}},
    ],
)
def test_controller_config_rejects_malformed_slots(kwargs):
    with pytest.raises(ValueError):
        ControllerConfig(**kwargs)


@pytest.mark.parametrize("mode", MODES)
def test_create_controller_resolves_weighted_fusion(mode):
    config = ControllerConfig(mode=mode, parameters=LIMITS)
    controller = create_controller(config)
    assert type(controller) is WeightedFusion
    assert isinstance(controller, Controller)
    assert resolve_controller_type("weighted_fusion") is WeightedFusion
    assert controller_types() == ("weighted_fusion",)
    assert (
        WeightedFusion.from_config(config).__dict__.keys() == controller.__dict__.keys()
    )
    overridden = create_controller(config, max_step_m=0.01)
    d = overridden.propose(0, {"a": sample("a", 0, pose(0))}, {"a": 1}, pose(0))
    assert overridden.acknowledge(d.command_id or 0, d.limited_target)
    d = overridden.propose(1, {"a": sample("a", 1, pose(1))}, {"a": 1}, pose(0))
    assert d.limited_target is not None
    assert d.limited_target.position == pytest.approx((0.01, 0, 0))


@pytest.mark.parametrize("name", ["learned_policy", "WeightedFusion", "", None])
def test_create_controller_rejects_unknown_types(name):
    with pytest.raises(ValueError, match="Unknown controller type"):
        resolve_controller_type(name)  # type: ignore[arg-type]
    if isinstance(name, str) and name:
        with pytest.raises(ValueError, match="Unknown controller type"):
            create_controller(ControllerConfig(name, parameters=LIMITS))


def test_create_controller_rejects_bad_modes_and_mode_overrides():
    with pytest.raises(ValueError, match="reference mode"):
        create_controller(ControllerConfig(mode="adaptive", parameters=LIMITS))
    with pytest.raises(ValueError, match="ControllerConfig.mode"):
        create_controller(ControllerConfig(parameters=LIMITS), mode="measured_pose")
    with pytest.raises(ValueError, match="cannot use"):
        WeightedFusion.from_config(ControllerConfig("learned_policy"))


# --- Runner boundary -----------------------------------------------------------------


def aligned_inputs(ex: Experiment, episodes: list[dict]) -> list[dict]:
    controls = trial_control_messages(ex, episodes, dataflow_id=DATAFLOW_ID)
    producers = {
        who: ScriptedSource.from_experiment(ex, who, dataflow_id=DATAFLOW_ID)
        for who in ("A", "B")
    }
    aligner = WorkflowAligner(ex, dataflow_id=DATAFLOW_ID)
    inputs = []

    def keep(result):
        if result is not None:
            inputs.append(
                WorkflowAligner.envelope(result.frame, result.control, DATAFLOW_ID)
            )

    for control in controls:
        keep(aligner.accept_control(control))
        for producer in producers.values():
            participant_pose = producer.handle_control(control)
            if participant_pose:
                keep(aligner.accept_pose(participant_pose))
    return inputs


class Harness:
    """In-process dora stand-in wiring a controller node to a real body server."""

    def __init__(
        self,
        ex: Experiment,
        inputs: list[dict],
        *,
        backend_producer: str,
        body: MockBackend | None = None,
        reject_manifest: bool = False,
    ):
        self.body = body or MockBackend(
            ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0
        )
        self.server = WorkflowBodyServer(self.body)
        self.inputs = inputs
        self.backend_producer = backend_producer
        self.reject_manifest = reject_manifest
        self.nodes: list = []

    @property
    def sent(self) -> list[tuple[str, dict]]:
        from body_integration_toolkit.transport import decode_arrow_packet

        assert len(self.nodes) == 1
        return [
            (port, decode_arrow_packet(packet)) for port, packet in self.nodes[0].sent
        ]

    def node_type(self):
        harness = self

        class FakeNode:
            def __init__(self):
                self.sent = []
                harness.nodes.append(self)

            def dataflow_id(self):
                return DATAFLOW_ID

            def send_output(self, port, packet):
                self.sent.append((port, packet))

        return FakeNode

    def mux_type(self):
        harness = self

        class HarnessMux:
            def __init__(self, node, *, dataflow_id):
                self.node = node
                self.dataflow_id = dataflow_id
                self.inputs = list(harness.inputs)

            def output(self, port):
                from body_integration_toolkit.transport import decode_arrow_packet

                for candidate, packet in reversed(self.node.sent):
                    if candidate == port:
                        return decode_arrow_packet(packet)
                raise AssertionError(f"controller did not send {port}")

            def body_result(self):
                request = self.output("body_request")
                exchange = harness.server.handle(request)
                return {
                    "message_type": BODY_RESULT_MESSAGE,
                    "schema_version": 1,
                    "dataflow_id": self.dataflow_id,
                    "producer": harness.backend_producer,
                    "request_id": request["request_id"],
                    **exchange.response,
                }

            def record_receipt(self):
                message = self.output("record")
                record = message.get("record")
                if record is None and harness.reject_manifest:
                    return receipt_for(
                        message,
                        dataflow_id=self.dataflow_id,
                        accepted=False,
                        error={"type": "ValueError", "message": "manifest refused"},
                    )
                terminal = record is not None and (
                    record.get("type") == WORKFLOW_SHUTDOWN_RECORD
                )
                return receipt_for(
                    message,
                    dataflow_id=self.dataflow_id,
                    session_status=record.get("session_status") if terminal else None,
                    sealed=terminal,
                )

            def wait_input(self, port, predicate=lambda _payload: True, *, timeout_s):
                if port == "aligned_input":
                    if not self.inputs:
                        raise AssertionError("controller requested another input")
                    payload = self.inputs.pop(0)
                elif port == "body_result":
                    payload = self.body_result()
                elif port == "record_receipt":
                    payload = self.record_receipt()
                else:
                    raise AssertionError(f"unexpected input wait for {port}")
                if not predicate(payload):
                    raise AssertionError(f"{port} does not match its predicate")
                return payload

            def wait_closed(self, port, *, timeout_s):
                return None

        return HarnessMux


@pytest.fixture
def short_experiment(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    config = write_short_dual_config(tmp_path, ticks=4)
    monkeypatch.setenv("BIT_CONFIG", str(config))
    monkeypatch.delenv("BIT_EPISODE", raising=False)
    monkeypatch.delenv("BIT_CAPTURE_EVERY", raising=False)
    monkeypatch.delenv("BIT_FUSION_MODE", raising=False)
    monkeypatch.delenv("BIT_FUSION_CONTROLLER", raising=False)
    monkeypatch.setenv("BIT_CONTROL_TIMEOUT_S", "1")
    ex = Experiment.load(config)
    return ex, ex.select(None)


def install_runner(monkeypatch, harness: Harness) -> None:
    node_type = harness.node_type()
    monkeypatch.setattr(controller_runner, "_create_node", node_type)
    monkeypatch.setattr(controller_runner, "DoraInputMux", harness.mux_type())


def without_host_times(value):
    """Drop host wall-clock fields, which differ between any two executions."""
    if isinstance(value, dict):
        return {
            key: without_host_times(item)
            for key, item in value.items()
            if not key.startswith("host_")
        }
    if isinstance(value, list):
        return [without_host_times(item) for item in value]
    return value


def comparable(sent, *, producer_map=None) -> list[tuple[str, dict]]:
    producer_map = producer_map or {}
    result = []
    for port, original in sent:
        payload = without_host_times(original)
        payload.pop("fusion_controller", None)
        if payload.get("producer") in producer_map:
            payload["producer"] = producer_map[payload["producer"]]
        result.append((port, payload))
    return result


def controller_identity(sent) -> dict:
    manifests = [p for port, p in sent if port == "record" and "record" not in p]
    assert len(manifests) == 1
    return manifests[0]["fusion_controller"]


def test_runner_uses_explicit_producers_and_completes(monkeypatch, short_experiment):
    ex, episodes = short_experiment
    harness = Harness(ex, aligned_inputs(ex, episodes), backend_producer="backend")
    install_runner(monkeypatch, harness)
    controller_runner.run_controller_node(
        "weighted_fusion", controller_producer="controller", backend_producer="backend"
    )
    current = harness.sent
    assert controller_identity(current)["name"].endswith(".WeightedFusion")
    ports = {port for port, _ in current}
    assert ports == {"body_request", "record", "fusion_candidate", "control_receipt"}
    assert {p.get("producer") for _, p in current if "producer" in p} == {"controller"}
    final = current[-1][1]["record"]
    assert final["type"] == WORKFLOW_SHUTDOWN_RECORD
    assert final["session_status"] == "complete"


def test_measured_node_uses_parameterized_producers_and_measured_mode(
    monkeypatch, short_experiment
):
    ex, episodes = short_experiment
    harness = Harness(ex, aligned_inputs(ex, episodes), backend_producer="backend")
    install_runner(monkeypatch, harness)
    importlib.import_module("nodes.controllers.weighted_fusion_measured").main()
    current = harness.sent
    controller_producers = {
        payload["producer"]
        for port, payload in current
        if port in {"body_request", "record", "fusion_candidate", "control_receipt"}
    }
    assert controller_producers == {"controller"}
    decisions = [p["decision"] for port, p in current if port == "fusion_candidate"]
    assert decisions and {d["mode"] for d in decisions} == {"measured_pose"}


def test_standard_node_runs_previous_target_with_default_producers(
    monkeypatch, short_experiment
):
    ex, episodes = short_experiment
    harness = Harness(ex, aligned_inputs(ex, episodes), backend_producer="backend")
    install_runner(monkeypatch, harness)
    importlib.import_module("nodes.controllers.weighted_fusion").main()
    decisions = [
        p["decision"] for port, p in harness.sent if port == "fusion_candidate"
    ]
    assert decisions and {d["mode"] for d in decisions} == {"previous_target"}
    assert harness.sent[-1][1]["record"]["session_status"] == "complete"


def test_runner_rejects_body_results_from_an_unexpected_backend_producer(
    monkeypatch, short_experiment
):
    ex, episodes = short_experiment
    harness = Harness(ex, aligned_inputs(ex, episodes), backend_producer="intruder")
    install_runner(monkeypatch, harness)
    with pytest.raises(RemoteBackendError, match="producer"):
        controller_runner.run_controller_node()
    assert all(port == "body_request" for port, _ in harness.sent)
    assert all(payload["producer"] == "controller" for _, payload in harness.sent)


@pytest.mark.parametrize(
    ("controller_producer", "backend_producer"),
    [("", "backend"), ("controller", ""), ("same", "same"), (None, "backend")],
)
def test_runner_rejects_inconsistent_producers_before_creating_a_node(
    monkeypatch, short_experiment, controller_producer, backend_producer
):
    def forbidden():
        raise AssertionError("a node must not be created")

    monkeypatch.setattr(controller_runner, "_create_node", forbidden)
    with pytest.raises(ValueError, match="producer"):
        controller_runner.run_controller_node(
            controller_producer=controller_producer,  # type: ignore[arg-type]
            backend_producer=backend_producer,
        )


@pytest.mark.parametrize(
    ("controller_type", "mode", "match"),
    [
        ("learned_policy", None, "Unknown controller type"),
        ("weighted_fusion", "adaptive", "reference mode"),
    ],
)
def test_runner_rejects_unknown_controllers_before_creating_a_node(
    monkeypatch, short_experiment, controller_type, mode, match
):
    def forbidden():
        raise AssertionError("a node must not be created")

    monkeypatch.setattr(controller_runner, "_create_node", forbidden)
    with pytest.raises(ValueError, match=match):
        controller_runner.run_controller_node(controller_type, mode_override=mode)


def test_runner_rejects_aligned_envelope_frame_tick_mismatch_before_control(
    monkeypatch, short_experiment
):
    ex, episodes = short_experiment
    inputs = aligned_inputs(ex, episodes)
    assert inputs[1]["tick"] == 0
    inputs = [inputs[0], {**inputs[1], "tick": inputs[1]["tick"] + 1}]
    harness = Harness(ex, inputs, backend_producer="backend")
    install_runner(monkeypatch, harness)
    with pytest.raises(WorkflowMessageError, match="aligned input.*mismatch"):
        controller_runner.run_controller_node()
    operations = [p["operation"] for port, p in harness.sent if port == "body_request"]
    receipts = [p for port, p in harness.sent if port == "control_receipt"]
    assert "send" not in operations and "advance" not in operations
    assert [r["control_kind"] for r in receipts] == ["episode_start"]
    assert receipts[0]["producer"] == "controller"
    final = harness.sent[-1][1]["record"]
    assert final["type"] == WORKFLOW_SHUTDOWN_RECORD
    assert final["session_status"] == "invalid"


def test_runner_never_enables_or_seals_after_a_rejected_manifest(
    monkeypatch, short_experiment
):
    ex, episodes = short_experiment
    harness = Harness(
        ex,
        aligned_inputs(ex, episodes),
        backend_producer="backend",
        reject_manifest=True,
    )
    install_runner(monkeypatch, harness)
    with pytest.raises(RecordRejected, match="manifest refused"):
        controller_runner.run_controller_node()
    operations = [p["operation"] for port, p in harness.sent if port == "body_request"]
    assert "enable" not in operations
    assert operations[-1] == "disconnect"
    assert [p.get("record") for port, p in harness.sent if port == "record"] == [None]


@pytest.mark.parametrize(
    ("config_name", "input_source"),
    [("keyboard_dual", "keyboard"), ("keyboard_synthetic", "mixed")],
)
def test_runner_stops_when_aligned_input_closed_during_manifest_receipt(
    monkeypatch, short_experiment, config_name, input_source
):
    config = ROOT / "configs/experiments" / f"{config_name}.yaml"
    monkeypatch.setenv("BIT_CONFIG", str(config))
    ex = Experiment.load(config)
    assert ex.input_source == input_source
    harness = Harness(ex, [], backend_producer="backend")
    responses = harness.mux_type()

    class Node(harness.node_type()):
        def __init__(self):
            super().__init__()
            self.responses = responses(self, dataflow_id=DATAFLOW_ID)
            self.input_closed = False

        def next(self, timeout=None):
            assert timeout is not None, "controller attempted an unbounded node.next()"
            output, _ = self.sent[-1]
            if output == "record":
                message = self.responses.output("record")
                if "record" not in message and not self.input_closed:
                    self.input_closed = True
                    return {"type": "INPUT_CLOSED", "id": "aligned_input"}
                port = "record_receipt"
                payload = self.responses.record_receipt()
            else:
                assert output == "body_request"
                port = "body_result"
                payload = self.responses.body_result()
            return {"type": "INPUT", "id": port, "value": arrow_packet(payload)}

    monkeypatch.setattr(controller_runner, "_create_node", Node)
    with pytest.raises(
        WorkflowShutdown, match="INPUT_CLOSED while waiting for aligned_input"
    ):
        controller_runner.run_controller_node()


class FailingDisconnectBackend(MockBackend):
    def disconnect(self) -> None:
        super().disconnect()
        raise RuntimeError("disconnect acknowledgement lost")


def test_runner_seals_a_failed_disconnect_as_invalid(monkeypatch, short_experiment):
    ex, episodes = short_experiment
    body = FailingDisconnectBackend(
        ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0
    )
    harness = Harness(
        ex, aligned_inputs(ex, episodes), backend_producer="backend", body=body
    )
    install_runner(monkeypatch, harness)
    with pytest.raises((RemoteBackendError, SessionError)):
        controller_runner.run_controller_node()
    final = harness.sent[-1][1]["record"]
    assert final["type"] == WORKFLOW_SHUTDOWN_RECORD
    assert final["control_complete"] is True
    assert final["session_status"] == "invalid"


# --- Thin dora nodes -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("module_name", "mode"),
    [
        ("nodes.controllers.weighted_fusion", None),
        ("nodes.controllers.weighted_fusion_measured", "measured_pose"),
    ],
)
def test_controller_nodes_import_and_resolve_the_checkout(module_name, mode):
    module = importlib.import_module(module_name)
    assert module.ROOT == ROOT
    assert (module.ROOT / "configs").is_dir()
    assert resolve_controller_type(module.CONTROLLER_TYPE) is WeightedFusion
    assert getattr(module, "MODE", None) == mode
    assert mode is None or mode in WeightedFusion.modes
    assert module.run_controller_node is controller_runner.run_controller_node
    assert controller_runner.CHECKOUT == ROOT
