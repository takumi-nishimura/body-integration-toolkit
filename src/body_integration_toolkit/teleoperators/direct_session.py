"""Interactive dual-arm control with synchronized head camera observations."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, closing
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import monotonic_ns, sleep

from .._resources import DEFAULT_MODELS
from ..backends.sim.mujoco import MujocoBackend
from ..bodies.assets import ensure_body_assets
from ..capture import (
    camera_frame_references,
    capture_head_views,
    capture_manifest,
    positive_capture_interval,
)
from ..contracts import BodyBackend
from ..controllers.weighted_fusion import WeightedFusion
from ..provenance import controller_identity, make_manifest
from ..runtime import (
    ControlEpisode,
    open_backend,
    raise_if_control_fault,
    recorded_control_session,
)
from ..scenario import Experiment, SyntheticInput
from ..trials import (
    TRIAL_BOUNDARY,
    episode_end_record,
    episode_summary,
    session_end_record,
)
from .keyboard_input import KeyboardInput
from .teleop_window import TeleopWindow


class _KeyboardClock:
    """Pace fixed simulation ticks against absolute monotonic deadlines.

    Input polling is cheap compared with the control work, so every tick reads
    the window even when the control deadline is already behind. A stall is
    therefore an input observation gap (for example a blocking capture), not
    ordinary deadline debt. Short deadline debt is still serviced one logical
    period at a time so a slow draw cannot become one oversized command step.
    After a true input gap the caller receives at most one period of held
    integration time and must resynchronize the continuous key state instead
    of replaying the unobserved interval.
    """

    def __init__(self, period_ns: int):
        self.period_ns = period_ns
        self.stall_ns = max(250_000_000, 2 * period_ns)
        self.deadline_ns = self.poll_ns = self.sample_ns = monotonic_ns()
        self.host_poll_ns = self.poll_ns

    def read(
        self, window: TeleopWindow, *, waiting: bool
    ) -> tuple[list[tuple[str, bool]], int, int]:
        """Return edges, the effective held interval and any input gap."""
        now = monotonic_ns()
        if now < self.deadline_ns:
            sleep((self.deadline_ns - now) / 1e9)
        previous_host_poll = self.host_poll_ns
        keys = window.poll()
        polled = monotonic_ns()
        input_gap = polled - previous_host_poll
        stall = input_gap if not waiting and input_gap > self.stall_ns else 0
        if waiting or stall:
            self.deadline_ns = polled

        behind = (
            not waiting and not stall and self.deadline_ns + self.period_ns <= polled
        )
        if behind and not keys:
            # Keep an input-only catch-up tick on the next outstanding control
            # deadline. The freshly polled key state is still applied every
            # tick, but this pacing spreads short host jitter over multiple
            # simulation steps instead of emitting one clamped large step.
            # Edge-bearing polls use their physical observation time so press
            # and release evidence remains honest.
            end = max(self.sample_ns, self.deadline_ns)
        else:
            end = polled
        elapsed = max(0, end - self.sample_ns)
        if stall:
            # Events and held state cannot be placed inside an unobserved gap.
            # Crediting at most one period keeps a currently held key responsive
            # without turning the gap into a large unbounded motion step.
            elapsed = min(elapsed, self.period_ns)
        # poll_ns remains the timestamp of the logical input sample consumed by
        # the control loop. host_poll_ns is the physical GLFW poll and is used
        # only to detect input observation gaps.
        self.poll_ns = end
        self.host_poll_ns = polled
        self.sample_ns = end
        self.deadline_ns += self.period_ns
        return keys, elapsed, stall


class _ReferencePlayback:
    """Advance at most one logical interval per tick. Pause all references together."""

    def __init__(self, controllers: list[SyntheticInput]):
        self.controllers = controllers
        self.tick = 0
        self.last_tick = max(c.trajectory_ticks for c in controllers) - 1
        self.paused = False

    @property
    def state(self) -> str:
        if self.tick == self.last_tick:
            return "complete"
        return "paused" if self.paused else "playing"

    def add_samples(
        self,
        samples: dict,
        *,
        tick: int,
        time_ns: int,
        resume: bool,
        sequence: int | None = None,
    ) -> dict:
        if tick > 0 and not self.paused:
            self.tick = min(self.tick + 1, self.last_tick)
        if sequence is None:
            sequence = tick
        for controller in self.controllers:
            sample = controller.sample(self.tick, sequence, time_ns)
            for arm_inputs in samples.values():
                arm_inputs[controller.operator_id] = sample
        # The resume edge opens the next interval at the held pose.
        if resume:
            self.paused = False
        return {"tick": self.tick, "state": self.state}

    def status_text(self, blocked: list[str]) -> str:
        if self.state == "paused":
            action = (
                "Enter to rearm, then Enter to resume" if blocked else "Enter to resume"
            )
            return f"Reference paused - {action}"
        return f"Reference {self.state} ({self.tick}/{self.last_tick})"


def _feedback_reason(reason: str) -> str:
    compact = reason.removeprefix("send_rejected:").removeprefix("send_not_sent:")
    if compact == "ik_no_convergence":
        return "unreachable target"
    if compact == "batch_rejected_by_other_arm":
        return "held with the other arm"
    return compact


def _mapping(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if isfinite(value) else None


def _evidence_prediction(result: Mapping) -> Mapping:
    """Return collision prediction evidence across the sim and hardware layouts."""
    evidence = _mapping(result.get("evidence"))
    guard = _mapping(evidence.get("collision_guard"))
    prediction = guard.get("prediction")
    if isinstance(prediction, Mapping):
        return prediction
    inspection = evidence.get("batch_inspection")
    if isinstance(inspection, Mapping):
        return inspection
    return guard if "batch" in guard else {}


def _prediction_batch(prediction: Mapping) -> Mapping:
    batch = prediction.get("batch")
    if isinstance(batch, Mapping):
        return batch
    # Unit tests and older recordings may store the batch evidence directly.
    if any(
        key in prediction
        for key in (
            "collision_pair",
            "worst_pair",
            "collision_model",
            "minimum_certified_clearance_m",
        )
    ):
        return prediction
    return {}


def _prediction_scaling(prediction: Mapping) -> Mapping:
    scaling = prediction.get("motion_scaling")
    if isinstance(scaling, Mapping):
        return scaling
    return _mapping(_prediction_batch(prediction).get("motion_scaling"))


def _prediction_escape(prediction: Mapping) -> Mapping:
    escape = prediction.get("escape_acceptance")
    if isinstance(escape, Mapping):
        return escape
    return _mapping(_prediction_batch(prediction).get("escape_acceptance"))


def _closest_pair(prediction: Mapping) -> Mapping:
    batch = _prediction_batch(prediction)
    for key in ("collision_pair", "worst_pair"):
        pair = batch.get(key)
        if isinstance(pair, Mapping):
            return pair
    return {}


def _target_reason(target: Mapping, result: Mapping, decision: Mapping) -> str:
    sent = target.get("command")
    reason = decision["reason"] if decision.get("status") == "HOLD" else ""
    if result and result.get("outcome") not in (None, "accepted"):
        reason = result.get("reason") or result["outcome"]
    elif isinstance(sent, Mapping) and sent.get("accepted_target") is None:
        reason = sent.get("reason") or "send_unconfirmed"
    return str(reason or "")


def _compact_reason(reason: str) -> str:
    return reason.removeprefix("send_rejected:").removeprefix("send_not_sent:")


_WALL_REASONS = frozenset(
    {
        "path_clearance_violation",
        "tcp_outside_workspace_bounds",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
        "batch_rejected_by_other_arm",
    }
)


def _arm_status(target: Mapping, prediction: Mapping, reason: str) -> str:
    compact = _compact_reason(reason)
    # Specific causes are more useful than the bare latch state. In particular,
    # an unreachable target normally latches, but the operator needs to know
    # that the cause was an IK limit rather than a generic HOLD.
    if "ik_no_convergence" in compact:
        return "IK_LIMIT"
    if compact in _WALL_REASONS:
        return "WALL"
    escape = _prediction_escape(prediction)
    acceptance = _mapping(prediction.get("acceptance"))
    if escape or acceptance.get("kind") == "escape_non_worsening":
        return "ESCAPE"
    fraction = _finite_number(_prediction_scaling(prediction).get("fraction"))
    if fraction is not None and fraction < 1.0:
        return "SCALED"
    lifecycle = _mapping(target.get("lifecycle"))
    if lifecycle.get("state_after") == "HOLD":
        return "HOLD"
    return "OK"


def _evidence_details(status: str, prediction: Mapping) -> str:
    details = [status]
    batch = _prediction_batch(prediction)
    pair = _closest_pair(prediction)
    distance = _finite_number(pair.get("distance_m"))
    if distance is not None:
        details.append(f"d={1000 * distance:.1f}mm")
    clearance = _finite_number(pair.get("certified_clearance_m"))
    if clearance is None:
        clearance = _finite_number(batch.get("minimum_certified_clearance_m"))
    if clearance is not None:
        details.append(f"clear={1000 * clearance:.1f}mm")
    geom1, geom2 = pair.get("geom1"), pair.get("geom2")
    if isinstance(geom1, str) and geom1 and isinstance(geom2, str) and geom2:
        details.append(f"{geom1}<>{geom2}")
    model = _mapping(batch.get("collision_model")).get("gripper_motion_model")
    if not isinstance(model, str) or not model:
        fallback = batch.get("gripper_motion_model")
        model = fallback if isinstance(fallback, str) else ""
    if model:
        details.append(f"grip={model}")
    return " ".join(details)


def _feedback(targets: dict) -> tuple[list[str], str]:
    blocked, lines = [], []
    for arm, target in targets.items():
        result = _mapping(target.get("command_result"))
        decision = _mapping(target.get("decision"))
        lifecycle = _mapping(target.get("lifecycle"))
        reason = _target_reason(target, result, decision)
        state_after = lifecycle.get("state_after")
        # Real records always carry lifecycle state. The decision-status fallback
        # only keeps older unit fixtures interpretable; it cannot turn an
        # operational rejection with lifecycle RUNNING into a HOLD banner.
        latched = state_after == "HOLD" or (
            state_after is None and decision.get("status") == "HOLD"
        )
        if latched:
            blocked.append(arm)
        prediction = _evidence_prediction(result)
        status = _arm_status(target, prediction, reason)
        details = _evidence_details(status, prediction)
        if reason:
            compact = _compact_reason(reason)
            lines.append(f"{arm}: {_feedback_reason(reason)} ({compact}) [{details}]")
        else:
            xyz = target["after"]["pose"]["position"]
            lines.append(
                f"{arm} ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) m [{details}]"
            )
    if blocked:
        lines.insert(0, "HOLD - release motion keys, then press Enter to rearm")
    return blocked, "\n".join(lines)


def _closest_pair_overlay(targets: dict) -> dict | None:
    """Select the most constrained certified pair across per-arm evidence copies."""
    best = None
    best_key = None
    for target in targets.values():
        prediction = _evidence_prediction(_mapping(target.get("command_result")))
        batch = _prediction_batch(prediction)
        pair = _closest_pair(prediction)
        if not pair:
            continue
        distance = _finite_number(pair.get("distance_m"))
        clearance = _finite_number(pair.get("certified_clearance_m"))
        if clearance is None:
            clearance = _finite_number(batch.get("minimum_certified_clearance_m"))
        key = (
            clearance if clearance is not None else float("inf"),
            distance if distance is not None else float("inf"),
        )
        if best_key is None or key < best_key:
            selected = dict(pair)
            if clearance is not None:
                selected["certified_clearance_m"] = clearance
            best = selected
            best_key = key
    return best


def _stop_reason(key: str, started: bool) -> tuple[str, str]:
    base = "window_close" if key == "CLOSE" else "operator_stop"
    if started:
        return "stopped", base
    return "not_started", f"{base}_before_start"


def run_keyboard(
    ex: Experiment,
    output: Path,
    *,
    assets: Path = DEFAULT_MODELS,
    max_ticks: int | None = None,
    capture_every: int | None = None,
) -> dict:
    """Drive the common control loop from focused window events until the operator finishes."""
    if ex.input_source not in {"keyboard", "mixed"} or not ex.episodes:
        raise ValueError("Select one keyboard operator and at least one episode")
    if ex.head_camera is None:
        raise ValueError("The keyboard window needs a configured head camera rig")
    if max_ticks is None:
        max_ticks = ex.config.get("ticks_per_episode")
    if max_ticks is not None and (type(max_ticks) is not int or max_ticks < 1):
        raise ValueError("--ticks must be a positive integer")
    capture_every = positive_capture_interval(capture_every, "--capture-every")
    if capture_every is None:
        capture_every = positive_capture_interval(
            ex.config.get("capture_every_ticks"), "capture_every_ticks"
        )
    keyboard_profiles = [
        (who, spec)
        for who in ex.config["participants"]
        for kind, spec in [ex.participant_assignment(ex.config, who)]
        if kind == "teleoperator" and spec.get("type") == "keyboard"
    ]
    if len(keyboard_profiles) != 1:
        raise ValueError(
            "The direct keyboard window represents exactly one keyboard participant"
        )
    who, profile = keyboard_profiles[0]
    for episode in ex.episodes:
        if who not in episode["weights"]:
            raise ValueError("The keyboard operator must participate in every episode")
    period = ex.config["period_ns"]
    control = ex.control_parameters
    episodes = ex.episodes
    body_assets = ensure_body_assets(assets, ex.body, ex.head_camera)
    manifest = make_manifest(
        ex, "mujoco", "direct", control, episodes, body_assets, None, None
    )
    manifest["fusion_controller"] = controller_identity(WeightedFusion)
    manifest["camera_capture"] = capture_manifest(capture_every, snapshot_key="P")
    manifest["trial_boundary"] = dict(TRIAL_BOUNDARY)
    manifest["tick_limit"] = max_ticks
    total_commands = total_rejected = total_rgb_sets = 0
    session_tick = 0
    episode_summaries = []
    episode_records_started = 0
    session_stop_reason = None
    window: TeleopWindow | None = None

    def configure(active: BodyBackend) -> None:
        nonlocal window
        assert isinstance(active, MujocoBackend)
        window = windows.enter_context(closing(TeleopWindow(active, ex.body.safety)))
        manifest["camera_calibration"] = active.head_camera_calibration()
        if hasattr(window, "start_rendering"):
            manifest["camera_capture"]["rendering"] = "asynchronous_snapshot"

    # Release the offscreen sensor renderer before destroying the window's GLFW context.
    with (
        ExitStack() as windows,
        recorded_control_session(
            open_backend(
                ex,
                "mujoco",
                body_assets,
                clock_id=manifest["clock_id"],
                clock_epoch=manifest["clock_epoch"],
            ),
            output,
            manifest,
            configure=configure,
        ) as (body, writer, _close_backend),
        ExitStack() as rendering,
    ):
        assert window is not None
        assert isinstance(body, MujocoBackend)
        renderer = (
            rendering.enter_context(closing(window.start_rendering()))
            if hasattr(window, "start_rendering")
            else None
        )
        draw = renderer.draw if renderer else window.draw
        camera_names = tuple(manifest["camera_calibration"])
        body.enable()
        for episode_index, episode in enumerate(episodes):
            episode_id = episode["id"]
            hand_states = body.observe_hands() if hasattr(body, "observe_hands") else {}
            gripper_ids = [arm.id for arm in ex.body.arms if arm.gripper is not None]
            adapter = KeyboardInput(
                ex.arm_ids,
                operator_id=who,
                linear_speed_m_s=profile.get("linear_speed_m_s", 0.10),
                angular_speed_rad_s=profile.get("angular_speed_rad_s", 0.50),
                grippers=gripper_ids,
                gripper_speed_fraction_s=profile.get("gripper_speed_fraction_s", 0.5),
                initial_opening_fractions={
                    arm: hand_states[arm].opening_fraction for arm in gripper_ids
                },
            )
            partners = ex.synthetic_inputs(episode)
            reference = _ReferencePlayback(partners) if partners else None
            trial = ControlEpisode(
                ex,
                control,
                clock_id=manifest["clock_id"],
                clock_epoch=manifest["clock_epoch"],
            )
            weights = ex.target_weights(episode)
            start_record = {
                "type": "episode_start",
                "episode_id": episode_id,
                "task": episode.get("task", episode_id),
                "metadata": episode.get("metadata", {}),
                "initial_state": {
                    arm: asdict(state) for arm, state in body.observe().items()
                },
            }
            if hand_states:
                start_record["initial_hands"] = {
                    arm: asdict(state) for arm, state in hand_states.items()
                }
            writer.append(start_record)
            tick = snapshots = 0
            blocked: list[str] = []
            last_snapshot = "none"
            next_draw = 0
            requires_start_key = episode_index > 0
            waiting = requires_start_key or (
                max_ticks is None and capture_every is None
            )
            trial_started = not waiting
            clock = _KeyboardClock(period)
            timing_notice = ""
            end_action = None
            end_key = ""
            while max_ticks is None or tick < max_ticks:
                if renderer:
                    renderer.check()
                keys, elapsed, stall = clock.read(window, waiting=waiting)
                input_record = {
                    "keyboard_operator_id": who,
                    "host_poll_ns": clock.poll_ns,
                    "host_input_sample_ns": clock.sample_ns,
                    "key_events": [{"key": key, "pressed": down} for key, down in keys],
                }
                active_keys = []
                close_key = ""
                for key, down in keys:
                    if down and key in {"ESCAPE", "CLOSE"}:
                        close_key = key
                        break
                    active_keys.append((key, down))
                finish = bool(close_key)
                next_pressed = ("N", True) in active_keys
                start_with_next = waiting and requires_start_key and next_pressed
                advance_trial = not waiting and next_pressed
                ending = finish or advance_trial
                if finish:
                    end_action = "stop"
                    end_key = close_key
                elif advance_trial:
                    end_action = "next"

                if waiting and requires_start_key and not start_with_next:
                    if keys or stall:
                        writer.append(
                            {
                                "type": "keyboard_events",
                                "episode_id": episode_id,
                                "next_tick": tick,
                                "events": [],
                                **input_record,
                            }
                        )
                    if finish:
                        break
                    if clock.poll_ns >= next_draw:
                        draw(
                            f"Ready {episode_id} - press N to start this trial\n"
                            "Esc finishes the session. Motion keys stay released "
                            "until after N.\n"
                            f"{adapter.status_text()}"
                        )
                        next_draw = monotonic_ns() + 100_000_000
                    continue

                capture = ("P", True) in active_keys or (
                    not ending
                    and capture_every is not None
                    and tick % capture_every == 0
                )
                time_ns = session_tick * period
                images = None
                refs = None
                if capture and renderer:
                    capture_start = monotonic_ns()
                    images = renderer.capture(camera_names)
                    input_record["host_snapshot_interval_ns"] = [
                        capture_start,
                        monotonic_ns(),
                    ]
                    refs = camera_frame_references(
                        camera_names,
                        episode_id=episode_id,
                        tick=tick,
                        source_time_ns=time_ns,
                        available_time_ns=time_ns,
                        clock_id=manifest["clock_id"],
                    )
                elif capture:
                    capture_start = monotonic_ns()
                    images, refs = capture_head_views(
                        body,
                        episode_id=episode_id,
                        tick=tick,
                        frame={"time_ns": time_ns, "decision_ns": time_ns},
                        clock_id=manifest["clock_id"],
                    )
                    input_record["host_capture_interval_ns"] = [
                        capture_start,
                        monotonic_ns(),
                    ]
                events = []
                if stall:
                    events.append({"kind": "keyboard_stall", "host_lag_ns": stall})
                # A blocking RGB capture makes this tick's control decision late.
                # Drop only the overdue integration credit; the freshly observed
                # key edges themselves remain valid input and are not discarded.
                age = monotonic_ns() - clock.host_poll_ns
                input_expired = age > clock.stall_ns
                if input_expired:
                    elapsed = 0
                    events.append(
                        {"kind": "keyboard_input_expired", "host_age_ns": age}
                    )
                if stall:
                    adapter.clear_held()
                    read_key_states = getattr(window, "key_states", None)
                    snapshot = read_key_states() if callable(read_key_states) else None
                    if snapshot is not None:
                        adapter.sync_held(snapshot)
                        timing_notice = "    Input resynchronized after host stall"
                    else:
                        # A test or embedding window may not expose physical key
                        # state. In that case only a conservative released
                        # baseline is safe; post-gap edges resume input below.
                        timing_notice = "    Input paused - press motion keys again"
                elif keys:
                    timing_notice = ""
                # Close the interval with its previously observed velocity. Edges
                # from this poll affect only time strictly after the observation.
                samples = adapter.sample(
                    tick=session_tick,
                    time_ns=time_ns,
                    period_ns=period,
                    elapsed_ns=elapsed,
                )
                focus_lost = ("FOCUS_LOST", True) in active_keys
                input_interrupted = bool(stall or input_expired)
                resume_reference = False
                if reference is not None:
                    if input_interrupted or ending or focus_lost:
                        reference.paused = True
                    elif not blocked and ("ENTER", True) in active_keys:
                        resume_reference = True
                        waiting = False
                        trial_started = True
                for key, down in active_keys:
                    if key == "N":
                        if down and waiting:
                            waiting = False
                            trial_started = True
                        continue
                    if start_with_next:
                        # Trial N is the boundary edge. Other edges in the same poll
                        # remain outside the fresh input baseline.
                        continue
                    if key == "FOCUS_LOST":
                        adapter.clear_held()
                    elif stall and KeyboardInput.is_input_key(key):
                        # The first queue drained after an unobserved gap has no
                        # edge timestamps. Continuous motion state was already
                        # resynchronized to the current snapshot (or released when
                        # no snapshot exists), so replaying these edges could
                        # resurrect stale motion. Edges observed after resync are
                        # fresh and are handled normally; discrete keys such as
                        # Enter are safe to act on even in this first batch.
                        continue
                    elif down and key == "ENTER" and blocked:
                        if reference is not None and focus_lost:
                            continue
                        adapter.clear_held()
                        events.append(
                            {
                                "kind": "rearm",
                                "targets": blocked,
                                "reason": "operator_rearm",
                            }
                        )
                    else:
                        adapter.handle_key(key, down)
                    if down and key not in {"FOCUS_LOST", "SHIFT", "ENTER"}:
                        waiting = False
                        trial_started = True
                if ending:
                    adapter.clear_held()
                if waiting or (ending and not capture):
                    if keys or stall:
                        writer.append(
                            {
                                "type": "keyboard_events",
                                "episode_id": episode_id,
                                "next_tick": tick,
                                "events": events,
                                **input_record,
                            }
                        )
                    if ending:
                        break
                    if clock.poll_ns >= next_draw:
                        start_keys = (
                            "a motion key, N or P"
                            if reference is None
                            else "Enter, a motion key, N or P"
                        )
                        draw(
                            f"Ready - press {start_keys} to start\n{adapter.status_text()}"
                        )
                        next_draw = monotonic_ns() + 100_000_000
                    continue
                frame = {
                    "type": "tick",
                    "episode_id": episode_id,
                    "tick": tick,
                    "time_ns": time_ns,
                    "decision_ns": time_ns,
                    **input_record,
                    "events": events,
                    "weights": weights,
                    "samples": samples,
                }
                if reference is not None:
                    frame["synthetic_reference"] = reference.add_samples(
                        samples,
                        tick=tick,
                        sequence=session_tick,
                        time_ns=time_ns,
                        resume=resume_reference,
                    )
                if refs:
                    if "head_center" not in refs:
                        raise ValueError("The standard capture set needs head_center")
                    frame.update(
                        camera_frames=refs,
                        head_image=refs["head_center"],
                    )
                    snapshots += 1
                    total_rgb_sets += 1
                    last_snapshot = str(tick)
                record = trial.step(frame, body)
                writer.append(record, rgb_images=images)
                raise_if_control_fault(record)
                blocked, feedback = _feedback(record["targets"])
                set_closest_pair = getattr(window, "set_closest_pair", None)
                if callable(set_closest_pair):
                    set_closest_pair(_closest_pair_overlay(record["targets"]))
                if blocked and reference is not None:
                    reference.paused = True
                now = monotonic_ns()
                if (
                    not ending
                    and next_draw <= now
                    and (now < clock.deadline_ns or input_interrupted)
                ):
                    if reference is not None:
                        feedback += "\n" + reference.status_text(blocked)
                    draw(
                        f"{feedback}\n{adapter.status_text()}\n"
                        f"{episode_id}    tick {tick}    RGB sets {snapshots}    "
                        f"last capture {last_snapshot}{timing_notice}"
                    )
                    interval = 1_000_000_000 // 30
                    if renderer:
                        # Preserve cadence across tick rounding, without catch-up bursts.
                        next_draw = (
                            next_draw + interval
                            if 0 <= now - next_draw < interval
                            else now + interval
                        )
                    else:
                        next_draw = monotonic_ns() + interval
                tick += 1
                session_tick += 1
                if ending:
                    break

            if end_action == "stop":
                trial_status, end_reason = _stop_reason(end_key, trial_started)
                session_stop_reason = (
                    "window_close" if end_key == "CLOSE" else "operator_stop"
                )
            elif end_action == "next":
                trial_status = "completed"
                end_reason = (
                    "operator_next"
                    if episode_index + 1 < len(episodes)
                    else "operator_finish"
                )
            else:
                trial_status = "completed"
                end_reason = "tick_limit"
            writer.append(
                episode_end_record(
                    {"type": "episode_end", "episode_id": episode_id},
                    trial.outcome(),
                    trial_status=trial_status,
                    end_reason=end_reason,
                    ticks=tick,
                )
            )
            episode_summaries.append(
                episode_summary(
                    episode_id,
                    trial_status=trial_status,
                    end_reason=end_reason,
                    ticks=tick,
                    commands=trial.commands,
                    rejected=trial.rejected,
                )
            )
            episode_records_started += int(trial_status != "not_started")
            total_commands += trial.commands
            total_rejected += trial.rejected
            if session_stop_reason is not None:
                break

        for episode in episodes[len(episode_summaries) :]:
            episode_summaries.append(
                episode_summary(
                    episode["id"],
                    trial_status="not_started",
                    end_reason=session_stop_reason or "not_reached",
                    ticks=0,
                )
            )
        writer.append(
            session_end_record(
                episode_summaries,
                session_status="stopped"
                if session_stop_reason is not None
                else "complete",
                end_reason=session_stop_reason or "all_episodes_completed",
            )
        )
    return {
        "session": str(output),
        "backend": "mujoco",
        "input_source": "mixed"
        if any(ex.synthetic_inputs(episode) for episode in episodes)
        else "keyboard",
        "episodes": len(episodes),
        "episodes_started": episode_records_started,
        "episodes_completed": sum(
            summary["trial_status"] == "completed" for summary in episode_summaries
        ),
        "ticks": session_tick,
        "commands": total_commands,
        "rejected": total_rejected,
        "rgb_sets": total_rgb_sets,
    }
