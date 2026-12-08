import subprocess
import sys
from pathlib import Path

import pytest

from body_integration_toolkit.recording import read_session

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = ROOT / "configs" / "experiments" / "minimal.yaml"


def cli(*args, success=True):
    result = subprocess.run(
        [sys.executable, "-m", "body_integration_toolkit.cli", *map(str, args)],
        check=False,
        text=True,
        capture_output=True,
        cwd=ROOT,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


@pytest.mark.parametrize("mode", ["previous_target", "measured_pose"])
def test_cli_records_actual_feedback_and_command_results(tmp_path, mode):
    session = tmp_path / "session"
    cli("demo", "--config", MINIMAL, "--mode", mode, "--output", session)
    manifest, records = read_session(session)
    assert manifest["control"]["mode"] == mode
    assert manifest["clock_id"] and manifest["code"]["sha256"]
    assert [r["episode_id"] for r in records if r["type"] == "episode_start"] == [
        "solo",
        "shared",
    ]
    ticks = [r for r in records if r["type"] == "tick"]
    assert len(ticks) == 160
    target = ticks[7]["targets"]["left_arm"]
    assert target["observed"]["pose"] != target["command"]["accepted_target"]
    assert (
        target["available_time_ns"]
        <= ticks[7]["decision_ns"]
        <= target["command"]["sent_time_ns"]
    )
    assert target["decision"]["command_id"] == target["command"]["command_id"]
    checksum = (session / "status.json").read_bytes()
    cli("demo", "--config", MINIMAL, "--output", session, success=False)
    assert (session / "status.json").read_bytes() == checksum


def test_tracking_recovery_waits_for_explicit_rearm_then_starts_at_zero(tmp_path):
    config = MINIMAL.with_name("tracking_recovery.yaml")
    directory = tmp_path / "recovery"
    cli("demo", "--config", config, "--output", directory)
    _, records = read_session(directory)
    ticks = [r for r in records if r["type"] == "tick"]
    assert ticks[10]["samples"]["left_arm"]["B"]["pose"] is None
    assert ticks[16]["samples"]["left_arm"]["B"]["pose"] is not None
    assert all(r["targets"]["left_arm"]["command"] is None for r in ticks[10:20])
    baseline = ticks[20]["targets"]["left_arm"]
    assert baseline["decision"]["raw_target"] == baseline["observed"]["pose"]
    assert baseline["decision"]["delta_position_m"] == [0, 0, 0]
    assert ticks[21]["targets"]["left_arm"]["command"] is not None
