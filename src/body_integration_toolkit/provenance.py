"""Content identities and clock conventions for the device-free execution path."""

import hashlib
import inspect
import json
import platform
import re
import shlex
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import cast

from ._resources import CHECKOUT, PACKAGE_DIR
from .bodies.assets import BodyAssets, ensure_body_assets
from .participants import participant_for_port
from .scenario import Experiment

_GENERATORS = {
    "keyboard": "keyboard_pose_input",
    "participant": "participant_keyboard_stream",
    "synthetic": "deterministic_cosine_with_dwell",
}

DORA_PROVENANCE_FORMAT = "dora-dataflow-provenance/1"
DORA_ARTIFACT_ROOT = "provenance/dora"
MAX_CAPTURE_FILE_BYTES = 256 * 1024
MAX_CAPTURE_TOTAL_BYTES = 2 * 1024 * 1024
_INLINE_ENV_KEYS = frozenset(
    {
        "BIT_BACKEND_KIND",
        "BIT_CONFIG",
        "BIT_EPISODE",
        "BIT_OUTPUT",
        "BIT_REPLAY_SESSION",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    }
)
_DYNAMIC_DEPENDENCY_LIMITATION = (
    "Declared local files are captured exactly, but dynamic imports, runtime-generated "
    "modules, binary dependencies, and external data files are not inferred."
)


@dataclass(frozen=True)
class DataflowCapture:
    """A runtime dora descriptor plus exact byte copies that must be session-sealed."""

    provenance: dict
    sealed_files: dict[str, bytes]


_WORKFLOW_NODE_IMPLEMENTATION_FILES = {
    "align.py": "align",
    "experiment.py": "live_trial_control",
    "replay_experiment.py": "canonical_replay_trial_control",
    "sources/scripted.py": "synthetic_input",
    "sources/replay.py": "canonical_replay_input",
    "teleop/keyboard.py": "keyboard_input",
    "controllers/weighted_fusion.py": "controller",
    "controllers/weighted_fusion_measured.py": "measured_controller",
}


def workflow_node_content_identities() -> dict[str, str]:
    """Map exact repository node content digests to implementation identities."""
    if CHECKOUT is None:
        return {}
    identities = {}
    for filename, implementation in _WORKFLOW_NODE_IMPLEMENTATION_FILES.items():
        path = CHECKOUT / "nodes" / filename
        if path.is_file():
            identities[_file_digest(path)] = implementation
    return identities


def workflow_node_content_digests(dataflow: DataflowCapture) -> dict[str, str]:
    """Return captured path digests by node ID, independent of node filenames."""
    digests = {}
    for item in dataflow.provenance.get("node_sources", []):
        if (
            isinstance(item, dict)
            and item.get("field") == "path"
            and isinstance(item.get("node_id"), str)
            and isinstance(item.get("sha256"), str)
        ):
            digests[item["node_id"]] = item["sha256"]
    return digests


def _workflow_input_identities(
    dataflow: DataflowCapture | None, operators: tuple[str, ...]
) -> dict[str, dict]:
    """Infer wired standard-workflow producers from graph role and file content."""
    if dataflow is None:
        return {}
    nodes = {
        node.get("id"): node
        for node in (dataflow.provenance.get("descriptor") or {}).get("nodes", [])
        if isinstance(node, dict) and node.get("id")
    }
    align_candidates = []
    for node in nodes.values():
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict) or "trial_control" not in inputs:
            continue
        if any(
            participant_for_port(input_name, "participant_pose_", operators) is not None
            for input_name in inputs
        ):
            align_candidates.append(node)
    if len(align_candidates) != 1:
        return {}
    align = align_candidates[0]

    content_identities = workflow_node_content_identities()
    content_digests = workflow_node_content_digests(dataflow)

    def endpoint_node(value):
        return (_input_source(value) or "").partition("/")[0]

    def implementation(node: dict) -> str | None:
        return content_identities.get(content_digests.get(str(node.get("id")), ""))

    identities = {}
    for input_name, endpoint in (align.get("inputs") or {}).items():
        operator = participant_for_port(input_name, "participant_pose_", operators)
        if operator is None:
            continue
        immediate = nodes.get(endpoint_node(endpoint))
        if immediate is None:
            continue
        producer_node = immediate
        chain = [immediate.get("id")]
        if implementation(immediate) in {
            "participant_input_bridge",
            "finite_input_bridge",
        }:
            upstream = nodes.get(
                endpoint_node((immediate.get("inputs") or {}).get("live_input"))
            )
            if upstream is not None:
                producer_node = upstream
                chain.append(upstream.get("id"))
        producer_args = shlex.split(str(producer_node.get("args") or ""))
        implementation_id = implementation(producer_node)
        digest = content_digests.get(str(producer_node.get("id")))
        scripted = any(
            item.endswith(".json")
            for item in producer_args[1:]
            if not item.startswith("--")
        )
        if implementation_id == "keyboard_input":
            generator = (
                "participant_scripted_keyboard_stream"
                if scripted
                else "keyboard_pose_input"
            )
            source_id = f"keyboard/{operator}"
        elif implementation_id == "finite_keyboard_input":
            generator = "finite_scripted_keyboard_stream"
            source_id = f"keyboard/{operator}"
        elif implementation_id in {"synthetic_input", "alternate_input_wrapper"}:
            alternate = (
                implementation_id == "alternate_input_wrapper"
                or "--alternate" in producer_args
            )
            generator = (
                "alternate_deterministic" if alternate else _GENERATORS["synthetic"]
            )
            source_id = f"synthetic/{operator}"
        elif implementation_id == "canonical_replay_input":
            generator = "recorded_canonical_input"
            source_id = f"recorded/{operator}"
        elif implementation_id == "participant_input_bridge":
            generator = "participant_input_bridge"
            source_id = f"participant/{operator}"
        else:
            generator = (
                f"external_content:{digest[:16]}"
                if digest
                else "external_unidentified_input"
            )
            source_id = f"external/{operator}"
        identities[operator] = {
            "source_id": source_id,
            "trajectory_generator": generator,
            "producer": {
                "node_id": producer_node.get("id"),
                "path": producer_node.get("path"),
                "args": producer_node.get("args", ""),
                "via": chain,
                "implementation": implementation_id or "unrecognized_content",
                "implementation_sha256": digest,
                "capture": "runtime_dora_descriptor_static_launch_intent",
                "settings": "static_plan_not_enumerated_runtime_state",
            },
        }
    return identities


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(values: dict) -> str:
    encoded = json.dumps(values, allow_nan=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _asset_digests(files: tuple[Path, ...], base: Path) -> dict[str, str]:
    digests = {}
    for path in sorted(files, key=lambda item: item.as_posix()):
        try:
            key = path.relative_to(base).as_posix()
        except ValueError:
            key = path.as_posix()
        digests[key] = _file_digest(path)
    return digests


def controller_identity(controller_type: type) -> dict:
    filename = inspect.getsourcefile(controller_type)
    return {
        "name": f"{controller_type.__module__}.{controller_type.__qualname__}",
        "sha256": _file_digest(Path(filename))
        if filename and Path(filename).is_file()
        else None,
    }


def _redacted_env_value(value: object) -> dict:
    if isinstance(value, str):
        length = len(value)
    else:
        length = len(_canonical_json(value).decode("utf-8"))
    return {"capture": "redacted", "length": length}


def _redact_env_map(
    env: object, prefix: str, captured: list[str], redacted: list[str]
) -> object:
    if not isinstance(env, dict):
        return env
    result = {}
    for key, value in env.items():
        location = f"{prefix}.{key}"
        if key in _INLINE_ENV_KEYS and (
            value is None or isinstance(value, (str, int, bool))
        ):
            result[key] = value
            captured.append(location)
        else:
            result[key] = _redacted_env_value(value)
            redacted.append(location)
    return result


def _redact_descriptor_env(descriptor: dict) -> tuple[dict, dict]:
    try:
        copied = json.loads(_canonical_json(descriptor))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "The runtime dora descriptor must be finite JSON data"
        ) from exc
    if not isinstance(copied, dict):
        raise TypeError("The runtime dora descriptor must be a JSON object")
    captured: list[str] = []
    redacted: list[str] = []
    if "env" in copied:
        copied["env"] = _redact_env_map(copied["env"], "env", captured, redacted)
    nodes = copied.get("nodes", [])
    if not isinstance(nodes, list):
        raise TypeError("The runtime dora descriptor nodes must be a list")
    for index, node in enumerate(nodes):
        if isinstance(node, dict) and "env" in node:
            node["env"] = _redact_env_map(
                node["env"], f"nodes[{index}].env", captured, redacted
            )
    policy = {
        "inline_keys": sorted(captured),
        "redacted_keys": sorted(redacted),
        "policy": (
            "Only designated non-secret execution keys are inline; all other "
            "environment values are omitted. Process environments are not collected."
        ),
    }
    return copied, policy


def _input_source(spec: object) -> str | None:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        mapping = cast(dict[object, object], spec)
        source = mapping.get("source")
        if isinstance(source, str):
            return source
    return None


def _connections(nodes: list) -> list[dict]:
    connections = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        target = node.get("id")
        inputs = node.get("inputs") or {}
        if not isinstance(target, str) or not isinstance(inputs, dict):
            continue
        for input_name, spec in inputs.items():
            source = _input_source(spec)
            if source is None:
                continue
            source_node, separator, source_output = source.partition("/")
            connections.append(
                {
                    "target_node": target,
                    "target_input": str(input_name),
                    "source": source,
                    "source_node": source_node if separator else None,
                    "source_output": source_output if separator else None,
                }
            )
    return connections


def _local_reference(raw: object) -> bool:
    return isinstance(raw, str) and bool(raw) and "://" not in raw


def _reference_fields(node: dict) -> list[tuple[str, str]]:
    references = []
    if _local_reference(node.get("path")):
        references.append(("path", node["path"]))
    operators = node.get("operators")
    if isinstance(operators, list):
        for index, operator in enumerate(operators):
            if not isinstance(operator, dict):
                continue
            for name in ("python", "shared_library", "shared-library"):
                if _local_reference(operator.get(name)):
                    references.append((f"operators[{index}].{name}", operator[name]))
    return references


def _read_for_capture(path: Path, limit: int) -> tuple[str, int, bytes, bool]:
    digest = hashlib.sha256()
    prefix = bytearray()
    total = 0
    with path.open("rb") as stream:
        while chunk := stream.read(64 * 1024):
            total += len(chunk)
            digest.update(chunk)
            remaining = limit + 1 - len(prefix)
            if remaining > 0:
                prefix.extend(chunk[:remaining])
    return digest.hexdigest(), total, bytes(prefix), total <= limit


def _text_content(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "source"


def _git_output(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _git_success(args: list[str], cwd: Path) -> bool:
    try:
        return (
            subprocess.run(
                ["git", *args],
                cwd=cwd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
    except OSError:
        return False


class _GitInspector:
    def __init__(self) -> None:
        self._roots: dict[Path, Path | None] = {}
        self._repos: dict[Path, dict] = {}

    def _root(self, directory: Path) -> Path | None:
        directory = directory.resolve()
        if directory not in self._roots:
            output = _git_output(["rev-parse", "--show-toplevel"], directory)
            self._roots[directory] = (
                Path(output.strip()).resolve() if output and output.strip() else None
            )
        return self._roots[directory]

    def _repo(self, root: Path) -> dict:
        if root not in self._repos:
            commit = _git_output(["rev-parse", "HEAD"], root)
            status = _git_output(["status", "--porcelain"], root)
            self._repos[root] = {
                "commit": commit.strip() if commit else None,
                "worktree_dirty": bool(status and status.strip()),
            }
        return self._repos[root]

    def identity(self, path: Path) -> dict:
        root = self._root(path.parent)
        if root is None:
            return {
                "repository": None,
                "repo_relative_path": None,
                "commit": None,
                "tracked": False,
                "file_dirty": False,
                "worktree_dirty": False,
                "status": [],
            }
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = path.name
        repo = self._repo(root)
        status = _git_output(["status", "--porcelain", "--", relative], root) or ""
        lines = [line for line in status.splitlines() if line]
        tracked = _git_success(["ls-files", "--error-unmatch", "--", relative], root)
        return {
            "repository": str(root),
            "repo_relative_path": relative,
            "commit": repo["commit"],
            "tracked": tracked,
            "file_dirty": bool(lines) or not tracked,
            "worktree_dirty": repo["worktree_dirty"],
            "status": [line[:2] for line in lines],
        }


def _capture_reference(
    node_id: object,
    field: str,
    declared: str,
    cwd: Path,
    git: _GitInspector,
    sealed_files: dict[str, bytes],
    artifact_digests: dict[str, tuple[str, int]],
    artifact_names: dict[str, str],
    capture_state: dict[str, int],
    limitations: list[str],
) -> dict:
    raw = Path(declared)
    resolved = (raw if raw.is_absolute() else cwd / raw).resolve(strict=False)
    entry = {
        "node_id": node_id if isinstance(node_id, str) else None,
        "field": field,
        "declared_path": declared,
        "resolution_base": str(cwd),
        "resolved_path": str(resolved),
        "capture": "missing",
        "content_kind": None,
        "sha256": None,
        "size_bytes": None,
        "artifact": None,
        "git": git.identity(resolved),
    }
    label = f"node {node_id!r} {field}"
    if not resolved.exists():
        limitations.append(f"The declared file for {label} is missing: {resolved}.")
        return entry
    if not resolved.is_file():
        entry["capture"] = "unsupported"
        limitations.append(
            f"The declared path for {label} is not a regular file: {resolved}."
        )
        return entry

    digest, size, prefix, complete = _read_for_capture(resolved, MAX_CAPTURE_FILE_BYTES)
    entry.update(sha256=digest, size_bytes=size)
    if not complete:
        entry["capture"] = "hash-only"
        entry["content_kind"] = "oversized"
        limitations.append(
            f"The file for {label} exceeds {MAX_CAPTURE_FILE_BYTES} bytes; only its "
            "SHA-256 is recorded."
        )
        return entry
    if not _text_content(prefix):
        entry["capture"] = "hash-only"
        entry["content_kind"] = "binary-or-non-utf8"
        limitations.append(
            f"The file for {label} is binary or non-UTF-8; only its SHA-256 is recorded."
        )
        return entry

    entry["content_kind"] = "utf-8-text"
    artifact = artifact_names.get(digest)
    if artifact is None:
        if capture_state["bytes"] + size > MAX_CAPTURE_TOTAL_BYTES:
            entry["capture"] = "hash-only"
            limitations.append(
                f"The sealed provenance byte budget is exhausted; only the SHA-256 "
                f"of {label} is recorded."
            )
            return entry
        artifact = f"{DORA_ARTIFACT_ROOT}/{digest}/{_safe_filename(resolved.name)}"
        sealed_files[artifact] = prefix
        artifact_digests[artifact] = (digest, size)
        artifact_names[digest] = artifact
        capture_state["bytes"] += size
    entry["capture"] = "sealed"
    entry["artifact"] = artifact
    return entry


def capture_dora_dataflow(
    descriptor: dict, *, cwd: Path | None = None, dataflow_id: str | None = None
) -> DataflowCapture:
    """Capture the runtime dora graph and exact declared local text sources.

    Environment values are redacted unless they are explicit non-secret execution
    settings. Binary or oversized files are identified by digest but not copied.
    """
    base = Path.cwd() if cwd is None else Path(cwd)
    base = base.resolve()
    redacted, env_capture = _redact_descriptor_env(descriptor)
    nodes = redacted.get("nodes", [])
    sealed_files: dict[str, bytes] = {}
    artifact_digests: dict[str, tuple[str, int]] = {}
    artifact_names: dict[str, str] = {}
    capture_state = {"bytes": 0}
    limitations: list[str] = []
    node_sources = []
    git = _GitInspector()
    saw_local_reference = False

    for node in nodes:
        if not isinstance(node, dict):
            limitations.append("A non-object node entry cannot be inspected.")
            continue
        references = _reference_fields(node)
        if not references:
            limitations.append(
                f"Node {node.get('id')!r} does not declare a capturable local file; "
                "hub, git, build, image, and runtime resolution are not captured."
            )
        for field, declared in references:
            saw_local_reference = True
            node_sources.append(
                _capture_reference(
                    node.get("id"),
                    field,
                    declared,
                    base,
                    git,
                    sealed_files,
                    artifact_digests,
                    artifact_names,
                    capture_state,
                    limitations,
                )
            )
    if saw_local_reference:
        limitations.append(_DYNAMIC_DEPENDENCY_LIMITATION)

    descriptor_digest = hashlib.sha256(_canonical_json(redacted)).hexdigest()
    artifacts = [
        {"path": path, "sha256": digest, "size_bytes": size}
        for path, (digest, size) in sorted(artifact_digests.items())
    ]
    provenance = {
        "format": DORA_PROVENANCE_FORMAT,
        "captured_utc": datetime.now(UTC).isoformat(),
        "capture_cwd": str(base),
        "dataflow_id": dataflow_id,
        "descriptor": redacted,
        "descriptor_sha256": descriptor_digest,
        "env_capture": env_capture,
        "connections": _connections(nodes),
        "node_sources": node_sources,
        "artifacts": artifacts,
        "limitations": limitations,
    }
    return DataflowCapture(provenance, sealed_files)


def make_manifest(
    ex: Experiment,
    backend: str,
    transport: str,
    control: dict,
    episodes: list[dict],
    assets: Path | BodyAssets,
    replay_of: str | None,
    dataflow: Path | DataflowCapture | None,
) -> dict:
    code = {
        p.relative_to(PACKAGE_DIR).as_posix(): _file_digest(p)
        for p in sorted(PACKAGE_DIR.rglob("*.py"))
    }
    source = {"sha256": _digest(code), "files": code, "commit": None, "dirty": None}
    if CHECKOUT is not None and (CHECKOUT / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            status = subprocess.check_output(
                ["git", "-C", str(CHECKOUT), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
            )
            source.update(commit=commit.decode().strip(), dirty=bool(status.strip()))
        except (OSError, subprocess.CalledProcessError):
            pass
    profiles = ex.input_profiles
    participants = {who for episode in episodes for who in episode["weights"]}

    def configured_source(who: str) -> str:
        kind, spec = ex.participant_assignment(ex.config, who)
        if kind == "teleoperator":
            return "keyboard" if spec.get("type") == "keyboard" else "participant"
        if kind == "source":
            return "recorded" if spec.get("type") == "replay" else "synthetic"
        return "participant"

    sources = {who: configured_source(who) for who in profiles if who in participants}
    live = bool({"keyboard", "participant"} & set(sources.values()))
    packages = ["body-integration-toolkit", "numpy", "scipy", "pyyaml"]
    if backend == "mujoco":
        packages.append("mujoco")
        if live:
            packages.extend(["glfw", "pillow"])
    if transport == "dora":
        packages.extend(["dora-rs", "dora-rs-cli", "pyarrow"])
    lock = CHECKOUT / "uv.lock" if CHECKOUT is not None else None
    model_assets = {}
    camera_assets = {}
    if backend == "mujoco":
        body_assets = ensure_body_assets(assets, ex.body, ex.head_camera)
        model_assets = _asset_digests(body_assets.model_files, body_assets.root)
        housing = body_assets.camera_housing
        if housing is not None:
            camera_assets = _asset_digests(body_assets.camera_files, housing.xml.parent)
    clock = ex.session_clock_id
    frame_context = ex.frame_context()
    frame_description = frame_context.describe()
    identities = _workflow_input_identities(
        dataflow if isinstance(dataflow, DataflowCapture) else None, tuple(sources)
    )
    input_streams = []
    for arm in ex.arm_ids:
        for who, source_type in sources.items():
            inferred = identities.get(who)
            generator = _GENERATORS[source_type]
            source_id = source_type + "/" + who
            if inferred is not None:
                generator = inferred["trajectory_generator"]
                source_id = inferred["source_id"]
            if generator in {
                _GENERATORS["keyboard"],
                _GENERATORS["participant"],
                "participant_scripted_keyboard_stream",
            }:
                motion_clock = "local_monotonic_ns"
            elif generator == "finite_scripted_keyboard_stream":
                motion_clock = "finite_script_logical_ns"
            elif generator in {_GENERATORS["synthetic"], "alternate_deterministic"}:
                motion_clock = clock
            else:
                motion_clock = None
            stream = {
                "operator_id": who,
                "source_id": source_id,
                "stream_id": who + "/" + arm,
                "target_id": arm,
                "source_clock_id": clock,
                # Poses carry logical timestamps. Keyboard velocity integrates host time.
                "motion_clock_id": motion_clock,
                "trajectory_generator": generator,
                "mapping": profiles[who],
                "configured_source": source_type,
                "configuration_capture": "static_experiment_plan",
            }
            if inferred is not None:
                stream["producer"] = inferred["producer"]
            input_streams.append(stream)
    actual_generators = {stream["trajectory_generator"] for stream in input_streams}
    return {
        "schema_version": 3,
        "session_id": uuid.uuid4().hex,
        "created_utc": datetime.now(UTC).isoformat(),
        "backend": backend,
        "transport": transport,
        "dataflow": dataflow.read_text() if isinstance(dataflow, Path) else None,
        "dataflow_provenance": dataflow.provenance
        if isinstance(dataflow, DataflowCapture)
        else None,
        "code": source,
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in packages},
        "lock_sha256": _file_digest(lock)
        if lock is not None and lock.is_file()
        else None,
        "clock_id": clock,
        "clock_epoch": 0,
        "clock_mapping": {
            "source": clock,
            "session": clock,
            "method": "identity",
            "epoch": 0,
            "time_unit": "ns",
            "controller_availability": "at logical tick",
            "correspondences": frame_description["clocks"],
        },
        "host_clock": "local_monotonic_ns",
        "root_frame": ex.body.root_frame,
        "units": {"position": "m", "orientation": "xyzw", "joint_position": "rad"},
        "period_ns": ex.config["period_ns"],
        "control": control,
        "tracking": ex.tracking,
        "experiment": ex.config,
        "metadata": ex.config.get("metadata", {}),
        "body": ex.body_config,
        "models": ex.body.models,
        "model_assets_sha256": model_assets,
        "camera_assets_sha256": camera_assets,
        "frame_configuration": frame_description,
        "frame_configuration_revision": frame_context.configuration_revision,
        "configuration_revision": _digest(
            {
                "experiment": ex.config,
                "body": ex.body_config,
                "models": ex.body.models,
                "control": control,
            }
        ),
        "arm_ids": ex.arm_ids,
        "joint_names": {
            a: ex.body.models[ex.body.model_ids[a]]["joint_names"] for a in ex.arm_ids
        },
        "input_streams": input_streams,
        "selected_episodes": [e["id"] for e in episodes],
        "random_seed": None,
        "trajectory_generator": next(iter(actual_generators))
        if len(actual_generators) == 1
        else "per_input_stream",
        "replay_of": replay_of,
    }
