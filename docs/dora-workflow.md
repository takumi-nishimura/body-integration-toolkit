# Modular dora workflow

The standard dora execution is a one-stage workflow of replaceable process
boundaries. Participant-side input nodes emit the common `participant_pose`
contract, `align` correlates and retargets those samples, one `controller` node
owns fusion and command ordering, one `backend` node owns the body implementation,
and downstream recorder/monitor/feedback nodes observe the result. There is no
participant-contract bridge stage and no hidden second control path.

## Standard dataflows

The checked-in inventory is fixed by `tests/dataflow_helpers.py`:

| dataflow | purpose |
| --- | --- |
| `dataflows/mock.yml` | standard dual-arm workflow with the deterministic mock backend |
| `dataflows/mock_b_alternate.yml` | mock example in which only input B uses the alternate scripted trajectory |
| `dataflows/mock_replay.yml` | canonical replay into the mock backend |
| `dataflows/dual_xarm7_mujoco.yml` | standard dual-arm workflow with the MuJoCo backend |
| `dataflows/dual_xarm7_mujoco_b_alternate.yml` | MuJoCo example in which only input B uses the alternate scripted trajectory |
| `dataflows/dual_xarm7_mujoco_fusion_replace.yml` | controller replacement example using `nodes/controllers/weighted_fusion_measured.py` |
| `dataflows/dual_xarm7_mujoco_replay.yml` | canonical replay into the MuJoCo backend |
| `dataflows/dual_xarm7_mujoco_replay_fusion_replace.yml` | canonical replay with only the controller implementation replaced |
| `dataflows/dual_xarm7_mujoco_keyboard_a.yml` | manual keyboard teleoperator A plus scripted source B on the MuJoCo backend |
| `dataflows/examples/keyboard_a_scripted_mujoco.yml` | finite scripted keyboard input A plus scripted source B, headless |
| `dataflows/examples/feedback_screen_mock.yml` | independent screen-feedback consumer attached to backend outputs |

### Generated shared-graph variants

These eight files share the same eight-node wiring and differ only in the backend
or in the implementation assigned to a replaceable node position:

- `dataflows/mock.yml`
- `dataflows/mock_b_alternate.yml`
- `dataflows/mock_replay.yml`
- `dataflows/dual_xarm7_mujoco.yml`
- `dataflows/dual_xarm7_mujoco_b_alternate.yml`
- `dataflows/dual_xarm7_mujoco_fusion_replace.yml`
- `dataflows/dual_xarm7_mujoco_replay.yml`
- `dataflows/dual_xarm7_mujoco_replay_fusion_replace.yml`

`scripts/generate_standard_dataflows.py` is their source of truth. The script
keeps the actual nodes and connections explicit in `build_standard_dataflow()`;
the variant table selects the backend kind and the implementation paths for
`experiment`, `input_a`, `input_b` and `controller`. Backend selection is visible
in the node path (`nodes/backends/mock.py` or `nodes/backends/sim/mujoco.py`).
There is no `BIT_BACKEND` selection variable. If a forked backend cannot be
identified from its node path, declare `BIT_BACKEND_KIND` in that backend node's
`env` so the recorder can normalize the manifest backend kind.

The generated YAML files are committed deliberately. Existing launch examples can
therefore keep referencing dataflow paths directly, and a fresh checkout can still
run `dora run dataflows/mock.yml` without a generation step. After editing the
generator, regenerate the ordinary YAML files and review their diff:

```bash
uv run --frozen --offline --no-sync python scripts/generate_standard_dataflows.py
uv run --frozen --offline --no-sync python scripts/generate_standard_dataflows.py --check
```

The `--check` mode verifies that the committed files are current generator output.
`tests/test_standard_dataflow_generation.py` also parses the generated YAML and
compares it with each public file through the canonicalization in
`tests/dataflow_helpers.py`, including environment values, resolved node paths,
arguments, inputs and outputs.

The remaining descriptors are hand-maintained because their graphs are not the
shared eight-node graph: manual keyboard entry, finite scripted keyboard entry and
the independent screen-feedback example.

Validate and run bounded selections with:

```bash
uv sync --frozen --all-extras
uv run --frozen --offline --no-sync dora validate dataflows/mock.yml
BIT_EPISODE=equal BIT_OUTPUT=/tmp/bit-session \
  uv run --no-sync dora run dataflows/mock.yml
BIT_EPISODE=equal BIT_OUTPUT=/tmp/bit-mujoco \
  uv run --no-sync dora run dataflows/dual_xarm7_mujoco.yml
```

`BIT_OUTPUT` never overwrites an existing research log; choose a fresh directory
for every run. `BIT_EPISODE=equal` selects one configured trial.
`BIT_CAPTURE_EVERY=20` enables the standard head-camera capture cadence where the
backend supports it. The direct CLI remains available; the workflow is an
additional transport composition over the same `ControlEpisode`, controller,
backend, recording and replay implementation.

## Actors, authority and synchronization

| actor | authority | synchronization |
| --- | --- | --- |
| `experiment` | session/episode/tick boundaries, logical time, events, active targets, weights | sends exactly one `trial_control` at a time and waits for the same `control_sequence` in `controller/control_receipt` |
| `input_a`, `input_b` | participant pose and hand target, source epoch, sequence, source clock, input adapter, optional button/key evidence | consume `trial_control`; each emits at most one `participant_pose` for one `(episode_id,tick)` |
| `align` | correlation and retargeting only | joins explicit `(episode_id,tick,participant)` keys, never arrival order; duplicate keys, wrong participant sets or control-sequence mismatch are errors |
| `controller` | shared `ControlEpisode` and controller implementation, decision publication, backend RPC ordering, record ordering | processes one aligned control at a time; emits `fusion_candidate` before backend submission; waits for the recorder's manifest acknowledgement before `enable`, and waits for correlated backend RPC replies and record receipts |
| `backend` | one real mock, MuJoCo or xArm backend object, lifecycle, commands, measurements, optional camera pixels | request/reply `body_request`/`body_result`; strict request/dataflow/operation/target/command/tick correlation; exact replays are cached and logical send/advance duplicates are rejected without reexecution |
| `recorder` | append-only session writer, image persistence, manifest finalization and checksum sealing | acknowledges every contiguous `record` with `record_receipt`; `session_end` alone does not seal, and sealing is ordered only after validated terminal stop/disconnect evidence |
| `monitor` | passive external observation only | subscribes to public ports and has no control authority |
| `feedback/*` | participant-facing presentation only | consumes `camera_frame` and `body_state`; no control-loop input waits for it |

Shutdown is ordered by explicit acknowledgements rather than by input-close order.
After the control input completes, the controller performs the required backend
`stop` and `disconnect` once through the backend RPC boundary. The controller then
appends a terminal `workflow_shutdown` record containing the client-observed
lifecycle evidence. The recorder validates that evidence, finishes or invalidates
the `SessionWriter`, and only then sends the final receipt. Missing or ambiguous
acknowledgements are never treated as success: the terminal session becomes
`invalid` (or `interrupted` for an interrupt), while already written ticks and
accepted commands remain recoverable. A worker exception exits its process and
makes the dataflow fail rather than silently completing.

## Message and port contract

All payloads use the repository's versioned Arrow envelope. Common fields are
`message_type`, `schema_version: 1`, `dataflow_id` and `producer`. In the standard
graph the control producer is `controller` and the backend producer is `backend`;
the retired `fusion` and `body` producer identities are not part of the wire
contract.

### `trial_control`

Port: `experiment/trial_control`.

For a tick:

```yaml
control_sequence: integer
control_kind: tick
episode_id: string
tick: integer
time_ns: integer
decision_ns: integer
period_ns: integer
events: list
weights: {target: {participant: weight}}
active_targets: [target]
participants: [participant]
```

Episode boundaries use `episode_start` and `episode_end`; the final boundary is
`session_end`. Pose values are not part of this message. Interactive keyboard
entry additionally wires `keyboard_a/trial_request` into the experiment node's
`trial_request` input so operator requests can advance or stop trials explicitly.

### `participant_pose`

Each independent participant producer exposes one output port named
`participant_pose`. The wiring uses different input names (`participant_pose_a`,
`participant_pose_b`) only at the receiving `align` node. A tick payload carries:

```yaml
control_sequence: integer
episode_id: string
tick: integer
time_ns/decision_ns: integer
participant_id: A-or-B
input_kind: teleoperator-or-policy-or-source
input_adapter: string
input_origin: object
source_epoch/source_time_ns/source_clock_id: integer/string-or-null
sequence: nonnegative integer-or-null
available_time_ns/available_clock_id: integer/string-or-null
poses: {target: pose-or-null}
hand_targets: {target: hand-target}
samples: {target: sample-record}
key_events: list
input_metadata: object
```

The per-target sample record is authoritative. It carries `operator_id` for
compatibility with the alignment library, the source epoch/sequence, session-clock
`session_time_ns` and `available_time_ns`, receiver-clock evidence when relevant,
the pose or explicit `null`, optional gripper data and target-specific validity.
Optional target-level fields such as a gripper opening are part of
`samples[target]` and are retargeted/recorded without a separate backend or
controller implementation.

### `aligned_input`

`align/aligned_input` contains the experiment frame plus:

- `samples`: raw per-target/per-participant input records;
- `mapped_samples`: retargeted samples;
- `applied_rebases`: newly applied `(target,participant,revision)` identities, so
  the controller process can preserve controller weight continuity even though
  alignment happens upstream.

### Controller, backend, state and recording ports

- `controller/fusion_candidate`: every arm decision before submission, including
  raw, limited and constrained target data, weights, clock/epoch evidence,
  HOLD/rearm reason and command ID when assigned.
- `controller/body_request` and `backend/body_result`: lifecycle, `send`,
  `observe`, `observe_hands`, `send_hand`, `advance` and optional `capture` RPCs.
  Requests use one contiguous `request_id` sequence. Replies must echo the same
  dataflow, operation, request ID, trial correlation and, for commands,
  `target_id` and `command_id`; a mismatched reply is transport ambiguity, not
  acceptance. Exact request replays return the cached exchange, while a reused
  request ID or repeated logical send/advance is rejected without another physical
  execution. Errors preserve the remote exception type and message so
  `ControlEpisode` can keep unknown-command and one-arm-already-sent accounting.
- `backend/body_state`: public measured arm `states` and hand `hand_states`
  whenever an observation RPC executes.
- `controller/record`: control manifest at `record_sequence` 0, then
  per-boundary/tick session records and one terminal `workflow_shutdown` record in
  a contiguous sequence. Tick records include raw input, retargeted input, arm
  target entries and `hands[].command_result` plus
  `observed_before`/`observed_after` where a hand model exists.
  `workflow_shutdown` carries control completion, the original error type/message
  when present, and compact stop/disconnect acknowledgement evidence.
- `backend/camera_frame`: PNG bytes plus the capture reference, a contiguous
  `camera_sequence`, image dimensions and the RGB SHA-256 digest. The recorder
  checks duplicate/gapped sequences, frame/capture/tick identity and pixel digest;
  at most one camera-bearing record may be pending because the controller is
  normally one record in flight.
- `recorder/record_receipt`: append acknowledgement by exact `record_sequence`,
  record type, control sequence, episode and tick. Non-terminal receipts must be
  unsealed; the terminal receipt is sent only after writer finalization and carries
  the resulting session status.
- `controller/control_receipt`: experiment pacing acknowledgement by
  `control_sequence`.

`fusion_candidate`, `body_result`, `body_state` and `control_receipt` are public
forkable observation ports. `nodes/monitor.py` is a passive example that writes
them as JSON Lines through `BIT_MONITOR_OUTPUT`.

## Replacing one input

Copy a standard YAML and replace only the producer node. Keep `align`,
`controller`, `backend` and `recorder` unchanged:

```yaml
- id: input_b
  path: ../nodes/sources/scripted.py
  args: B --alternate
  inputs:
    trial_control: experiment/trial_control
  outputs: [participant_pose]
```

The replacement must emit the same `participant_pose` contract. The included
`--alternate` scripted source is deterministic but follows a different trajectory,
so B raw samples and accepted targets change while A samples and all downstream
wiring remain fixed. A custom source, teleoperator or policy can use the same
shape: consume experiment-owned `trial_control` and emit at most one correlated
`participant_pose` for each tick in which its participant is active.

## Teleoperator, policy and shared-source inputs

The participant-side node families share the same output contract:

- `nodes/teleop/keyboard.py`: focus-bound human keyboard input. It may also
  consume `backend/camera_frame` and `backend/body_state` for its local feedback
  window, and emits `trial_request` for explicit trial start/end, rearm and stop.
- `nodes/teleop/mocap.py`: extracts one participant's arm targets from shared
  `mocap_frame` messages. `nodes/mocap_source.py` owns the shared Motive receiver
  and broadcasts complete frames; participant nodes only filter their configured
  rigid bodies.
- `nodes/teleop/xr_controller.py`: runtime-neutral XR controller adapter. Missing
  XR runtimes fail explicitly at connect rather than publishing fabricated poses.
- `nodes/policies/lerobot.py`: observes camera/body messages and emits participant
  actions on experiment ticks. The LeRobot runtime is loaded lazily.
- `nodes/sources/scripted.py`: deterministic trajectory input.
- `nodes/sources/replay.py`: canonical recorded input.

### keyboard A + scripted B

`dataflows/dual_xarm7_mujoco_keyboard_a.yml` uses
`configs/experiments/keyboard_synthetic.yaml`. A is the human keyboard
teleoperator and B is the deterministic scripted source. Physics, fusion,
HOLD/rearm, backend RPC and recording use the same controller/backend/recorder
implementations as the canonical dataflow; only the A input node is replaced.

```bash
uv sync --frozen --all-extras
BIT_OUTPUT=/tmp/bit-keyboard \
  uv run --no-sync dora run dataflows/dual_xarm7_mujoco_keyboard_a.yml
```

The keyboard node opens one verification/control window. It does not open the
four-pane simulator view. Before trial start it shows a black waiting image and
instructions. After `N` starts the trial, the image is the selected real backend
head camera received through `backend/camera_frame`, and the status line uses
`backend/body_state`. `BIT_KEYBOARD_CAMERA` selects `head_left`, `head_right` or
`head_center`. Between captures, the window shows the newest received image and
its trial/tick. Key edges are captured only while the window has focus; focus loss
releases held keys. The input period is the experiment `period_ns` (10 ms, 100 Hz in this
configuration), and without input the pose does not advance.

| key | target | meaning |
| --- | --- | --- |
| `W/S`, `A/D`, `Q/E` | left arm | torso x/y/z translation |
| `I/K`, `J/L`, `O/U` | right arm | torso x/y/z translation |
| Shift + the above | each arm | rotation about the same axis |
| `R/F` | left gripper | open/close |
| `Y/H` | right gripper | open/close |
| `N` | trial boundary | start while waiting, finish while active |
| Enter | rearm | request rearm for held targets |
| Esc or window close | session | explicit stop |

`N`, Enter, Esc and close are emitted as `trial_request` messages. The experiment
node validates their operator, request sequence, input epoch/sequence and key
evidence before advancing trial state. Start evidence is recorded in
`episode_start.start_request`; end and rearm evidence is recorded in
`episode_end.operator_requests`. A stop before the first trial remains visible in
`session_end.operator_requests`.

Finite scripts are distinct from human input.
`examples/workflow_keyboard_script_a.json` is a `finite-keyboard-script/1` object
with an un timed start `N` and `{at,key,pressed}` events addressed by episode tick.
The checked-in values are for the standard 10 ms period; they are twice the former
20 ms tick numbers so the key-hold durations and resulting trajectory stay the same
in seconds. Scripts written for another period keep their own tick meaning and must
be scaled or run with an explicitly matching configuration, not retimed implicitly.
`nodes/teleop/keyboard.py` integrates one tick of `period_ns` only when
`trial_control` arrives. Each packet sequence matches the corresponding
`control_sequence`; key edges carry scripted-file origin, script SHA-256/path,
source epoch/sequence, script clock and intended tick. An edge affects the
integration interval after the tick at which it is recorded. The headless example
is `dataflows/examples/keyboard_a_scripted_mujoco.yml`, whose environment contains
`BIT_KEYBOARD_WINDOW=headless`. For GUI-in-the-loop validation only,
`BIT_KEYBOARD_VALIDATION_EVENTS=examples/workflow_keyboard_validation_events.json`
injects additional validation events and records their injection origin and hash.

Each tick record's `participant_inputs.streams[operator]` contains the newest
input packet's producer, input adapter, origin, epoch/sequence, client clock/time
when present, receiver host time, session-clock mapping evidence and staleness
evidence. `participant_inputs.key_events` contains the PRESS/RELEASE edges consumed
for that tick. Old packets are not retimed to hide staleness; missing/stale input
and tracking-loss HOLD decisions remain in the controller. The manifest's input
stream entries are derived from the runtime dora descriptor and the actual node
content, so a renamed scripted, keyboard or foreign implementation is not misreported
as the default generator.

## Replacing only the controller

A replacement controller node must consume `aligned_input`, `body_result` and
`record_receipt`, and emit `control_receipt`, `fusion_candidate`, `body_request`
and `record` with the contracts above. It should reuse `ControlEpisode` unless the
research question is specifically the control state machine.

The included node-file replacement example is
`nodes/controllers/weighted_fusion_measured.py`. It keeps the weighted-fusion
implementation but selects the `measured_pose` reference mode.
`dataflows/dual_xarm7_mujoco_fusion_replace.yml` wires that file in place of
`nodes/controllers/weighted_fusion.py`, demonstrating replacement of the node
boundary without forking backend, recording or input implementations. New controller
implementations should be explicit node files registered in the forked dataflow;
there is no environment-variable class loader in the standard node.

## Feedback composition

Feedback nodes are downstream consumers, not inputs to the control loop. They
subscribe to backend outputs and may emit optional `feedback_ack` evidence, but no
controller or experiment input waits for them. This makes adding, removing or
delaying a presentation condition a dataflow edit rather than a control-law change.

`dataflows/examples/feedback_screen_mock.yml` adds:

```yaml
- id: feedback_screen_a
  path: ../../nodes/feedback/screen.py
  args: A --camera head_center --headless
  inputs:
    camera_frame: backend/camera_frame
    body_state: backend/body_state
  outputs: []
```

Remove `--headless` in a copied descriptor to open a local screen window where the
platform supports it. `nodes/feedback/hmd.py` and `nodes/feedback/haptic.py` expose
the same downstream boundary for future XR and haptic devices; without headless
mode they fail explicitly until a real runtime/driver is selected.

## Recording, provenance and canonical replay

The recorder is the only writer owner. It seals `manifest.json`, `records.jsonl`,
`status.json`, image checksums and embedded dora provenance. The manifest records
the runtime descriptor, exact connections, redacted environment and per-node source
hashes/copies. Correlation IDs include `dataflow_id`, `control_sequence`,
`record_sequence`, `request_id`, episode/tick and backend command IDs.

Validate and inspect a session without opening a display:

```bash
uv run --frozen --offline --no-sync body-integration inspect /tmp/bit-session
```

Canonical replay is a dataflow composition, not a CLI verb. Set
`BIT_REPLAY_SESSION` to a verified complete source session and run
`dataflows/mock_replay.yml` or `dataflows/dual_xarm7_mujoco_replay.yml` with a
fresh `BIT_OUTPUT`. The replay dataflow must use experiment settings equivalent to
the source recording, including the same `BIT_EPISODE` selection and the recorded
control period. The former 20 ms and participant 40 ms control conditions remain in
`experiment_compositions.yaml` for this purpose; select a configuration using one of
those explicit legacy periods when replaying an older log rather than rewriting its
timestamps. The replay plan
rejects visible mismatches rather than fabricating missing episodes or inputs.
`nodes/replay_experiment.py` derives episode boundaries, stops, session end and
exact logical tick times from sealed records, while `nodes/sources/replay.py` emits
each recorded canonical participant sample verbatim at the same episode/tick
correspondence. Wall-clock interactive requests are not injected; controller
receipts retain the normal backpressure discipline. The new manifest records
`replay_provenance` as a startup declaration, including source identity/checksums,
pacing, statically identified replaced nodes and initial-state evidence. The
terminal `workflow_shutdown` record separately carries `replay_evidence`: the
trial-control source and every consumed input must carry the same source session ID
before the execution is confirmed as `canonical_input_replay`. Inspection reports
that confirmed source as `replay_of`; a stale `BIT_REPLAY_SESSION` on a live flow
remains a rejected declaration rather than replay lineage.

`dataflows/dual_xarm7_mujoco_replay_fusion_replace.yml` demonstrates replacing
only the controller node while retaining the same recorded input. Comparing or
interpreting the resulting sessions is intentionally left to research forks. For
control-sequence comparisons inside tests use
`tests.control_compare.first_control_difference`; it compares raw inputs,
retargeted samples, arm fusion/command/lifecycle/measurement entries, hand command
and observation entries, weights, events and control faults while excluding
host-wall-clock and transport timing.
