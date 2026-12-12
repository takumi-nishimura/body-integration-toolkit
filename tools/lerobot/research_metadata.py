"""Carry research conditions and annotations alongside the official dataset schema."""

from typing import TypedDict, cast

from export_plan import Plan


class _EpisodeResearch(TypedDict):
    source_episode_id: str
    dataset_episode_indices: list[int]
    metadata: object
    end_metadata: object
    outcome: dict[str, object]
    annotations: list[dict[str, object]]


def _session_end(records: list[dict]) -> dict | None:
    return next(
        (record for record in reversed(records) if record["type"] == "session_end"),
        None,
    )


def research_metadata(manifest: dict, records: list[dict], plan: Plan) -> dict | None:
    """Keep outcomes and annotations on their original clocks and episode IDs."""
    episodes: dict[str, _EpisodeResearch] = {}
    for source in plan.source_episodes:
        if source["selected"]:
            episode_id = cast(str, source["episode_id"])
            end = records[source["end_record_index"]]
            episodes[episode_id] = {
                "source_episode_id": episode_id,
                "dataset_episode_indices": [],
                "metadata": records[source["start_record_index"]].get("metadata", {}),
                "end_metadata": end.get("metadata", {}),
                "outcome": {
                    key: end[key]
                    for key in (
                        "control_outcome",
                        "trial_status",
                        "end_reason",
                        "ticks",
                    )
                    if key in end
                },
                "annotations": [],
            }
    for index, segment in enumerate(plan.segments):
        episodes[cast(str, segment[0].source["episode_id"])][
            "dataset_episode_indices"
        ].append(index)
    for index, record in enumerate(records):
        episode_id = record.get("episode_id")
        if (
            record["type"] == "annotation"
            and isinstance(episode_id, str)
            and episode_id in episodes
        ):
            annotation: dict[str, object] = {
                k: v for k, v in record.items() if k not in ("type", "episode_id")
            }
            annotation["source_record_index"] = index
            episodes[episode_id]["annotations"].append(annotation)
    session_end = _session_end(records)
    if (
        not manifest.get("metadata")
        and session_end is None
        and not any(
            e["metadata"] or e["end_metadata"] or e["outcome"] or e["annotations"]
            for e in episodes.values()
        )
    ):
        return None
    result = {
        "format": "body-integration-research/1",
        "source_session_id": manifest.get("session_id"),
        "metadata": manifest.get("metadata", {}),
        "episodes": list(episodes.values()),
    }
    if session_end is not None:
        result["session_end"] = session_end
    return result
