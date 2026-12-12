import gc
import tracemalloc
from itertools import islice
from pathlib import Path

import pytest

import body_integration_toolkit.workflow.trial as trial_module
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.sources import ScriptedSource
from body_integration_toolkit.workflow.alignment import WorkflowAligner
from body_integration_toolkit.workflow.messages import WorkflowMessageError
from body_integration_toolkit.workflow.trial import trial_control_messages

CONFIG = Path("configs/experiments/dual_xarm7_demo.yaml")


def experiment(ticks_per_episode=100):
    ex = Experiment.load(CONFIG)
    ex.config["ticks_per_episode"] = ticks_per_episode
    for episode in ex.config["episodes"]:
        for change in episode.get("weight_changes", ()):
            if change["tick"] == 100 and ticks_per_episode == 100:
                change["tick"] = 50
    return ex


def producers(ex):
    return {
        who: ScriptedSource.from_experiment(ex, who, dataflow_id="test")
        for who in ("A", "B")
    }


def align_control(aligner, operator_producers, control):
    result = aligner.accept_control(control)
    frame = result.frame if result is not None else None
    for producer in operator_producers.values():
        pose = producer.handle_control(control)
        if pose is not None:
            assembled = aligner.accept_pose(pose)
            if assembled is not None:
                frame = assembled.frame
    return frame


def test_canonical_control_stream_keeps_seven_trials_and_trial_changes():
    ex = experiment()
    messages = trial_control_messages(ex, ex.episodes, dataflow_id="test")

    assert isinstance(messages, list)
    assert len(messages) == 7 * (100 + 2) + 1
    assert [message["control_sequence"] for message in messages] == list(range(715))
    ticks = [message for message in messages if message["control_kind"] == "tick"]
    assert len(ticks) == 700
    for episode in ex.episodes:
        episode_ticks = [
            message for message in ticks if message["episode_id"] == episode["id"]
        ]
        assert len(episode_ticks) == 100
        assert [message["tick"] for message in episode_ticks] == list(range(100))

    change_ticks = [
        message
        for message in ticks
        if message["episode_id"] == "change_at_rest" and message["tick"] in {49, 50}
    ]
    assert change_ticks[0]["weights"]["left_arm"]["A"] == pytest.approx(0.5)
    assert change_ticks[1]["weights"]["left_arm"]["A"] == pytest.approx(0.25)
    assert change_ticks[1]["weights"]["left_arm"]["B"] == pytest.approx(0.75)


def test_trial_control_message_stream_is_lazy_before_the_first_emit():
    ex = experiment(30_000)
    episodes = ex.select("equal")

    tracemalloc.start()
    stream = trial_module.iter_trial_control_messages(ex, episodes, dataflow_id="test")
    first = next(stream)
    second = next(stream)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert first["control_kind"] == "episode_start"
    assert second["control_kind"] == "tick"
    assert second["tick"] == 0
    assert current < 256 * 1024
    assert peak < 256 * 1024


def test_experiment_node_consumes_the_control_stream_lazily(monkeypatch):
    pytest.importorskip("pyarrow")
    dora_module = pytest.importorskip("dora")
    import importlib.util

    from body_integration_toolkit.transport import decode_arrow_packet

    node_instances = []
    created_on_send = []
    created = 0

    class FakeNode:
        def __init__(self):
            self.sent = []
            node_instances.append(self)

        def dataflow_id(self):
            return "test-flow"

        def send_output(self, port, packet):
            created_on_send.append(created)
            self.sent.append((port, packet))

    monkeypatch.setattr(dora_module, "Node", FakeNode)
    spec = importlib.util.spec_from_file_location(
        "experiment_node_test", Path("nodes/experiment.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    real_iterator = module.iter_trial_control_messages

    def counting_iterator(*args, **kwargs):
        nonlocal created
        for control in real_iterator(*args, **kwargs):
            created += 1
            yield control

    class ImmediateReceiptMux:
        def __init__(self, node, *, dataflow_id):
            self.node = node

        def wait_input(self, port, predicate, *, timeout_s):
            control = decode_arrow_packet(self.node.sent[-1][1])
            probe = {"control_sequence": control["control_sequence"]}
            if port != "receipt" or not predicate(probe):
                raise AssertionError("experiment did not wait for the streamed control")
            return {
                **{
                    k: control.get(k)
                    for k in (
                        "control_kind",
                        "episode_id",
                        "tick",
                        "dataflow_id",
                        "schema_version",
                    )
                },
                "producer": "controller",
                "message_type": "control_receipt",
                "accepted": True,
                "control_sequence": control["control_sequence"],
            }

    monkeypatch.setattr(module, "iter_trial_control_messages", counting_iterator)
    monkeypatch.setattr(module, "DoraInputMux", ImmediateReceiptMux)
    monkeypatch.setenv("BIT_CONFIG", "configs/experiments/dual_xarm7_demo.yaml")
    monkeypatch.setenv("BIT_EPISODE", "equal")

    module.main()

    assert len(node_instances) == 1
    assert len(node_instances[0].sent) == 203
    assert created == 203
    assert created_on_send[0] == 1


def test_pose_before_control_for_the_current_expected_tick_is_valid():
    ex = experiment()
    controls = trial_control_messages(ex, ex.select("equal"), dataflow_id="test")
    start = controls[0]
    operator_producers = producers(ex)
    for producer in operator_producers.values():
        producer.handle_control(start)

    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    for tick in controls[1:4]:
        poses = [
            producer.handle_control(tick) for producer in operator_producers.values()
        ]
        assert all(pose is not None for pose in poses)
        assert aligner.accept_pose(poses[0]) is None
        assert aligner.accept_pose(poses[1]) is None
        result = aligner.accept_control(tick)

        assert result is not None
        assert result.control == tick
        frame = result.frame
        assert frame["type"] == "tick"
        assert frame["tick"] == tick["tick"]
        assert set(frame["samples"]["left_arm"]) == {"A", "B"}


def test_wrong_episode_pose_is_rejected_instead_of_buffered():
    ex = experiment()
    controls = trial_control_messages(ex, ex.select("equal"), dataflow_id="test")
    start, tick = controls[:2]
    producer = ScriptedSource.from_experiment(ex, "A", dataflow_id="test")
    producer.handle_control(start)
    pose = producer.handle_control(tick)
    assert pose is not None

    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    aligner.accept_control(tick)
    foreign = {**pose, "episode_id": "unequal"}
    with pytest.raises(WorkflowMessageError, match="wrong episode|foreign episode"):
        aligner.accept_pose(foreign)


@pytest.mark.parametrize("pose_first", [False, True])
def test_duplicate_pose_and_replayed_control_are_rejected_in_either_arrival_order(
    pose_first,
):
    ex = experiment()
    controls = trial_control_messages(ex, ex.select("equal"), dataflow_id="test")
    start, tick = controls[:2]
    operator_producers = producers(ex)
    for producer in operator_producers.values():
        producer.handle_control(start)
    poses = [producer.handle_control(tick) for producer in operator_producers.values()]
    assert all(pose is not None for pose in poses)

    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    if pose_first:
        assert aligner.accept_pose(poses[0]) is None
        with pytest.raises(WorkflowMessageError, match="duplicate operator pose"):
            aligner.accept_pose(poses[0])
        assert aligner.accept_control(tick) is None
        result = aligner.accept_pose(poses[1])
    else:
        assert aligner.accept_control(tick) is None
        assert aligner.accept_pose(poses[0]) is None
        with pytest.raises(WorkflowMessageError, match="duplicate operator pose"):
            aligner.accept_pose(poses[0])
        result = aligner.accept_pose(poses[1])

    assert result is not None
    assert result.control == tick
    assert result.frame["type"] == "tick"
    with pytest.raises(WorkflowMessageError, match="replayed|out-of-order|duplicate"):
        aligner.accept_control(tick)


def test_future_control_is_rejected_without_consuming_the_current_tick():
    ex = experiment()
    controls = trial_control_messages(ex, ex.select("equal"), dataflow_id="test")
    start, tick0, tick1 = controls[:3]

    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    with pytest.raises(WorkflowMessageError, match="out-of-order|future"):
        aligner.accept_control(tick1)
    assert aligner.accept_control(tick0) is None


def test_future_pose_cannot_be_buffered_before_the_current_tick():
    ex = experiment()
    controls = trial_control_messages(ex, ex.select("equal"), dataflow_id="test")
    start, _tick0, tick1 = controls[:3]
    producer = ScriptedSource.from_experiment(ex, "A", dataflow_id="test")
    producer.handle_control(start)
    future = producer.handle_control(tick1)
    assert future is not None

    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    with pytest.raises(WorkflowMessageError, match="out-of-order|future"):
        aligner.accept_pose(future)


def test_episode_boundary_rejects_stale_and_future_evidence_without_poisoning_next_trial():
    ex = experiment(3)
    episodes = [ex.episodes[2], ex.episodes[3]]
    controls = trial_control_messages(ex, episodes, dataflow_id="test")
    operator_producers = producers(ex)
    aligner = WorkflowAligner(ex, dataflow_id="test")
    first_episode_poses = []

    for control in controls[:5]:
        aligner.accept_control(control)
        for producer in operator_producers.values():
            pose = producer.handle_control(control)
            if pose is not None:
                first_episode_poses.append(pose)
                aligner.accept_pose(pose)

    stale = dict(first_episode_poses[0])
    with pytest.raises(
        WorkflowMessageError, match="outside an episode|no open episode"
    ):
        aligner.accept_pose(stale)

    second_start, second_tick0, second_tick1 = controls[5], controls[6], controls[7]
    for producer in operator_producers.values():
        producer.handle_control(second_start)
    aligner.accept_control(second_start)
    with pytest.raises(WorkflowMessageError, match="wrong episode|foreign episode"):
        aligner.accept_pose(stale)

    future = operator_producers["A"].handle_control(second_tick1)
    assert future is not None
    with pytest.raises(WorkflowMessageError, match="out-of-order|future"):
        aligner.accept_pose(future)

    current_poses = [
        operator_producers[who].handle_control(second_tick0) for who in ("A", "B")
    ]
    assert all(pose is not None for pose in current_poses)
    assert aligner.accept_pose(current_poses[0]) is None
    assert aligner.accept_pose(current_poses[1]) is None
    result = aligner.accept_control(second_tick0)
    assert result is not None
    assert result.control == second_tick0
    assert result.frame["episode_id"] == episodes[1]["id"]
    assert result.frame["tick"] == 0


def test_alignment_state_is_bounded_across_a_long_trial():
    ex = experiment(30_000)
    stream = trial_module.iter_trial_control_messages(
        ex, ex.select("equal"), dataflow_id="test"
    )
    operator_producers = producers(ex)
    aligner = WorkflowAligner(ex, dataflow_id="test")

    align_control(aligner, operator_producers, next(stream))
    for control in islice(stream, 1000):
        align_control(aligner, operator_producers, control)

    gc.collect()
    tracemalloc.start()
    for control in islice(stream, 1000):
        align_control(aligner, operator_producers, control)
    gc.collect()
    first_current = tracemalloc.get_traced_memory()[0]
    for control in islice(stream, 1000):
        align_control(aligner, operator_producers, control)
    gc.collect()
    second_current, _peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert second_current - first_current < 64 * 1024
