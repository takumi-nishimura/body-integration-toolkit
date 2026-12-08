"""Canonical replay of a sealed session as a participant-side source.

The replay source supplies, for one participant, exactly the canonical input
the recorded session consumed at each control tick. Epoch, sequence, session
and availability times, poses and key events are copied from the record, and
ticks the participant did not contribute to stay absent. Reading and checking
the sealed session is delegated to the existing canonical replay plan, so the
source and the replay experiment node share one interpretation of the record.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..workflow.replay import (
    CanonicalReplayPlan,
    RecordedInputProducer,
    resolve_replay_session,
)

REPLAY_PRODUCER_PREFIX = "source/replay"


class ReplaySource:
    """Emit one participant's recorded canonical input as ``participant_pose``."""

    def __init__(
        self,
        plan: CanonicalReplayPlan,
        ex: Any,
        participant_id: str,
        *,
        dataflow_id: str,
    ) -> None:
        self.plan = plan
        self.participant_id = participant_id
        self._recorded = RecordedInputProducer(
            plan, ex, participant_id, dataflow_id=dataflow_id
        )

    @classmethod
    def load(
        cls,
        root: Path,
        session: str | None,
        ex: Any,
        participant_id: str,
        *,
        dataflow_id: str,
    ) -> ReplaySource:
        """Resolve and load a sealed session the same way the replay workflow does."""
        plan = CanonicalReplayPlan.load(resolve_replay_session(root, session))
        return cls(plan, ex, participant_id, dataflow_id=dataflow_id)

    @property
    def source_session_id(self) -> str:
        value = self.plan.source_session_id
        if not isinstance(value, str) or not value:
            raise ValueError("canonical replay plan lacks a source session_id")
        return value

    def handle_control(
        self, control: Mapping[str, Any], *, tick_host_ns: int | None = None
    ) -> dict[str, Any] | None:
        """Return the recorded pose for a tick, or ``None`` when none was recorded.

        ``tick_host_ns`` is accepted for interface parity with live producers and
        deliberately ignored: replayed logical times are never re-derived from
        the replay pacing.
        """
        del tick_host_ns
        recorded = self._recorded.handle_control(dict(control))
        if recorded is None:
            return None
        recorded["producer"] = f"{REPLAY_PRODUCER_PREFIX}/{self.participant_id}"
        return recorded
