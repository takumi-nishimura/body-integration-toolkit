"""Episode-boundary and session-completion records shared by live and replayed runs."""

TRIAL_BOUNDARY = {
    "tick": "zero_based_per_episode",
    "time_ns": "continuous_session_clock",
    "initial_state": "inherited_from_previous_episode",
    "state_record": "episode_start.initial_state",
    "completion": "episode_end.trial_status and session_end.episodes",
}


def episode_end_record(
    base: dict, control_outcome: dict, *, trial_status: str, end_reason: str, ticks: int
) -> dict:
    """Attach execution semantics without overwriting experiment end metadata."""
    return {
        **base,
        **control_outcome,
        "trial_status": trial_status,
        "end_reason": end_reason,
        "ticks": ticks,
    }


def episode_summary(
    episode_id: str,
    *,
    trial_status: str,
    end_reason: str,
    ticks: int,
    commands: int = 0,
    rejected: int = 0,
) -> dict:
    """Summarize one planned trial independently of record implementation details."""
    return {
        "episode_id": episode_id,
        "trial_status": trial_status,
        "end_reason": end_reason,
        "ticks": ticks,
        "commands": commands,
        "rejected_commands": rejected,
    }


def session_end_record(
    episodes: list[dict], *, session_status: str, end_reason: str
) -> dict:
    """Record the execution state of every planned trial, including absent ones."""
    return {
        "type": "session_end",
        "session_status": session_status,
        "end_reason": end_reason,
        "episodes": episodes,
    }
