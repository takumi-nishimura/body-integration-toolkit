"""Local entry points for validation, synthetic operation and recording inspection."""

import argparse
import json
import os
import sys
import sysconfig
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import yaml

from ._resources import DEFAULT_MODELS, config_path
from .bodies.configuration import load_body
from .scenario import Experiment, packets


def _backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=("mock", "mujoco"), default="mock")
    parser.add_argument(
        "--assets",
        type=Path,
        default=DEFAULT_MODELS,
        help="Override the standard model bundle",
    )
    parser.add_argument(
        "--view", action="store_true", help="Display the live MuJoCo scene"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New session directory"
    )


def _start_macos_viewer() -> None:
    """Start MuJoCo's Cocoa-aware interpreter with the current Python library path."""
    if sys.platform != "darwin" or os.environ.get("MJPYTHON_BIN"):
        return
    launcher = Path(sysconfig.get_path("scripts")) / "mjpython"
    if not launcher.is_file():
        raise ValueError(
            "Install body-integration-toolkit with the sim extra to use the viewer"
        )
    env = os.environ.copy()
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        fallback = env.get("DYLD_FALLBACK_LIBRARY_PATH", "/usr/local/lib:/usr/lib")
        env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join([libdir, fallback])
    os.execve(
        sys.executable,
        [
            sys.executable,
            str(launcher),
            "-m",
            "body_integration_toolkit.cli",
            *sys.argv[1:],
        ],
        env,
    )


def main() -> int:
    parser = argparse.ArgumentParser(prog="body-integration")
    sub = parser.add_subparsers(dest="operation", required=True)
    demo = sub.add_parser("demo", help="Run synthetic input through a body backend")
    demo.add_argument(
        "--config", type=Path, default=Path("configs/experiments/minimal.yaml")
    )
    demo.add_argument("--episode", help="Run only this configured episode")
    demo.add_argument("--mode", choices=("previous_target", "measured_pose"))
    demo.add_argument(
        "--capture-every",
        type=int,
        metavar="N",
        help="Save synchronized RGB sets every N control ticks when cameras exist",
    )
    _backend_args(demo)

    keyboard = sub.add_parser(
        "keyboard",
        help="Control both simulated arms with one keyboard and optional synthetic inputs",
    )
    keyboard.add_argument(
        "--config", type=Path, default=Path("configs/experiments/keyboard_dual.yaml")
    )
    keyboard.add_argument(
        "--assets",
        type=Path,
        default=DEFAULT_MODELS,
        help="Override the standard model bundle",
    )
    keyboard.add_argument(
        "--output",
        type=Path,
        help="New session directory (default: runs/keyboard-<id>)",
    )
    keyboard.add_argument(
        "--ticks",
        type=int,
        help="Stop after N control ticks (default: configured limit or Esc). Keeps the reference duration.",
    )
    keyboard.add_argument(
        "--capture-every",
        type=int,
        metavar="N",
        help="Also save a synchronized RGB set every N control ticks",
    )

    show = sub.add_parser("inspect-body", help="Resolve model joints and mount poses")
    show.add_argument("body", type=Path)
    inspect = sub.add_parser(
        "inspect",
        help=(
            "Verify a recording and print a JSON structural summary "
            "(exit 0 only for a verified complete recording)"
        ),
    )
    inspect.add_argument("session", type=Path)
    args = parser.parse_args()
    try:
        if getattr(args, "view", False) and args.backend == "mujoco":
            _start_macos_viewer()
        if args.operation == "keyboard":
            from .teleoperators.direct_session import run_keyboard

            output = args.output or Path("runs") / f"keyboard-{uuid4().hex[:12]}"
            print(f"Keyboard session: {output.resolve()}", file=sys.stderr, flush=True)
            result = run_keyboard(
                Experiment.load(config_path(args.config)),
                output,
                assets=args.assets,
                max_ticks=args.ticks,
                capture_every=args.capture_every,
            )
        elif args.operation == "demo":
            from .runtime import run_session

            ex = Experiment.load(config_path(args.config))
            if ex.input_source != "synthetic":
                raise ValueError(
                    "Use body-integration keyboard for a keyboard experiment"
                )
            episodes = ex.select(args.episode)
            result = run_session(
                ex,
                episodes,
                packets(ex, episodes),
                args.output,
                backend=args.backend,
                assets=args.assets,
                view=args.view,
                mode=args.mode,
                capture_every=args.capture_every,
            )
        elif args.operation == "inspect-body":
            result = asdict(load_body(config_path(args.body)))
        elif args.operation == "inspect":
            from .inspection import inspect_session

            result = inspect_session(args.session)
        else:
            raise ValueError(f"Unsupported operation: {args.operation}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.operation == "inspect" and not result["complete"]:
            first = result["issues"][0] if result["issues"] else {}
            reason = first.get("message") or result["recording_status"]
            print(
                f"body-integration: inspect: {result['recording_status']} session "
                f"is not a verified complete recording: {reason}",
                file=sys.stderr,
            )
            return 1
        return 0
    except KeyboardInterrupt:
        print("Session interrupted", file=sys.stderr)
        return 130
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ImportError,
        RuntimeError,
        yaml.YAMLError,
    ) as exc:
        print(f"body-integration: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
