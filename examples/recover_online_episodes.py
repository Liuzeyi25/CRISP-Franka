#!/usr/bin/env python3
"""Recover online rollout snapshots into complete per-episode pickle files."""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np


SNAPSHOT_METADATA_KEY = "transition_metadata"


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    deduped: list[Path] = []
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def resolve_transition_files(path: Path, merge_step_and_time: bool = True) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if path.is_file():
        return [path]

    step_files: list[Path] = []
    by_step_dir = path / "by_step"
    if by_step_dir.is_dir():
        step_files.extend(sorted(by_step_dir.glob("transitions_step_*.pkl")))

    direct_step_files = sorted(path.glob("transitions_step_*.pkl"))
    step_files.extend(direct_step_files)

    time_files: list[Path] = []
    direct_time_files = sorted(path.glob("transitions_time_*.pkl"))
    time_files.extend(direct_time_files)

    by_time_dir = path / "by_time"
    if by_time_dir.is_dir():
        time_files.extend(sorted(by_time_dir.glob("transitions_time_*.pkl")))

    step_files = dedupe_paths(step_files)
    time_files = dedupe_paths(time_files)

    if step_files and time_files:
        if merge_step_and_time:
            return dedupe_paths(time_files + step_files)
        return step_files

    if step_files:
        return step_files

    if time_files:
        return time_files

    direct_pkl_files = sorted(path.glob("*.pkl"))
    if direct_pkl_files:
        return direct_pkl_files

    raise FileNotFoundError(f"No transition PKLs found under {path}")


def load_transition_items(files: list[Path]) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    for file in files:
        with file.open("rb") as handle:
            loaded = pickle.load(handle)

        if not isinstance(loaded, list):
            raise ValueError(f"Expected list payload in {file}, got {type(loaded).__name__}")

        for item in loaded:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected transition dict entries in {file}, got {type(item).__name__}"
                )
            transitions.append(item)
    return transitions


def transition_metadata(transition: dict[str, Any]) -> dict[str, Any] | None:
    metadata = transition.get(SNAPSHOT_METADATA_KEY)
    return metadata if isinstance(metadata, dict) else None


def transition_id(transition: dict[str, Any]) -> str | None:
    metadata = transition_metadata(transition)
    if metadata is None:
        return None
    raw_value = metadata.get("transition_id")
    return str(raw_value) if raw_value is not None else None


def transition_reward(transition: dict[str, Any]) -> float:
    if "reward" in transition:
        return float(transition["reward"])
    return float(transition.get("rewards", 0.0))


def transition_done(transition: dict[str, Any]) -> bool:
    if "done" in transition:
        return bool(transition["done"])
    return bool(transition.get("dones", False))


def transition_is_intervention(transition: dict[str, Any]) -> bool:
    if "is_human_intervented" in transition:
        return bool(transition["is_human_intervented"])
    metadata = transition_metadata(transition)
    if metadata is not None:
        return bool(metadata.get("is_intervention", False))
    return False


def infer_episode_outcome(episode: list[dict[str, Any]]) -> tuple[bool, bool]:
    if not episode:
        return False, False

    last_transition = episode[-1]
    success = bool(last_transition.get("success", False))
    failure = bool(last_transition.get("failure", False))

    if not success and not failure:
        success = bool(transition_reward(last_transition) > 0.0)
        failure = bool(transition_done(last_transition) and not success)

    return success, failure


def normalize_episode_transitions(
    episode: list[dict[str, Any]],
    gamma: float,
) -> list[dict[str, Any]]:
    normalized = [copy.deepcopy(transition) for transition in episode]
    episode_success, episode_failure = infer_episode_outcome(normalized)

    for transition in normalized:
        transition["reward"] = float(transition_reward(transition))
        transition["done"] = bool(transition_done(transition))
        transition["is_human_intervented"] = bool(
            transition.get("is_human_intervented", transition_is_intervention(transition))
        )
        transition["success"] = bool(transition.get("success", episode_success))
        transition["failure"] = bool(transition.get("failure", episode_failure))

    running_return = 0.0
    for transition in reversed(normalized):
        running_return = float(transition["reward"]) + float(gamma) * running_return * (
            1.0 - float(transition["done"])
        )
        transition["mc_return"] = float(running_return)

    return normalized


def supports_exact_recovery(transitions: list[dict[str, Any]]) -> bool:
    if not transitions:
        return False

    required_keys = {
        "transition_id",
        "episode_id",
        "global_step",
        "episode_start_step",
        "step_in_episode",
        "episode_terminal",
    }
    for transition in transitions:
        metadata = transition_metadata(transition)
        if metadata is None or not required_keys.issubset(metadata.keys()):
            return False
    return True


def build_demo_transition_id_set(
    demo_transitions: list[dict[str, Any]],
    warnings: list[str],
) -> set[str]:
    ids: set[str] = set()
    missing_metadata = 0

    for transition in demo_transitions:
        tid = transition_id(transition)
        if tid is None:
            missing_metadata += 1
            continue
        ids.add(tid)

    if missing_metadata > 0:
        warnings.append(
            "Some demo_buffer transitions are missing transition_metadata, so they "
            "cannot be matched back to buffer transitions exactly."
        )

    return ids


def summarize_episode(episode_index: int, episode: list[dict[str, Any]]) -> dict[str, Any]:
    total_return = float(sum(transition_reward(step) for step in episode))
    metadata = transition_metadata(episode[0]) if episode else None
    last_metadata = transition_metadata(episode[-1]) if episode else None
    num_intervention_steps = 0
    for step in episode:
        if transition_is_intervention(step):
            num_intervention_steps += 1

    return {
        "episode_index": episode_index,
        "episode_id": metadata.get("episode_id") if isinstance(metadata, dict) else None,
        "length": len(episode),
        "return": total_return,
        "terminal": bool(last_metadata.get("episode_terminal", False))
        if isinstance(last_metadata, dict)
        else transition_done(episode[-1]),
        "terminated": bool(last_metadata.get("terminated", False))
        if isinstance(last_metadata, dict)
        else None,
        "truncated": bool(last_metadata.get("truncated", False))
        if isinstance(last_metadata, dict)
        else None,
        "has_intervention": bool(num_intervention_steps > 0),
        "num_intervention_steps": num_intervention_steps,
    }


def recover_exact_episodes(
    buffer_transitions: list[dict[str, Any]],
    demo_transition_ids: set[str],
    warnings: list[str],
) -> list[list[dict[str, Any]]]:
    def sort_key(transition: dict[str, Any]) -> tuple[int, int, int]:
        metadata = transition_metadata(transition)
        assert metadata is not None
        return (
            int(metadata["episode_start_step"]),
            int(metadata["step_in_episode"]),
            int(metadata["global_step"]),
        )

    ordered_transitions = sorted(buffer_transitions, key=sort_key)
    seen_transition_ids: set[str] = set()
    episodes_by_id: dict[str, list[dict[str, Any]]] = {}
    episode_order: list[str] = []
    duplicate_transition_count = 0

    for transition in ordered_transitions:
        step = copy.deepcopy(transition)
        metadata = transition_metadata(step)
        assert metadata is not None

        tid = str(metadata["transition_id"])
        if tid in seen_transition_ids:
            duplicate_transition_count += 1
            continue
        seen_transition_ids.add(tid)

        if tid in demo_transition_ids:
            step["is_human_intervented"] = True

        episode_id = str(metadata["episode_id"])
        if episode_id not in episodes_by_id:
            episodes_by_id[episode_id] = []
            episode_order.append(episode_id)
        episodes_by_id[episode_id].append(step)

    episodes: list[list[dict[str, Any]]] = []
    for episode_id in episode_order:
        episode = episodes_by_id[episode_id]
        episode.sort(
            key=lambda transition: (
                int(transition_metadata(transition)["step_in_episode"]),
                int(transition_metadata(transition)["global_step"]),
            )
        )

        for expected_step, transition in enumerate(episode):
            metadata = transition_metadata(transition)
            assert metadata is not None
            actual_step = int(metadata["step_in_episode"])
            if actual_step != expected_step:
                warnings.append(
                    f"Episode {episode_id} is missing step {expected_step}; "
                    f"next available step is {actual_step}."
                )
                break

        last_metadata = transition_metadata(episode[-1])
        assert last_metadata is not None
        if not bool(last_metadata.get("episode_terminal", False)):
            warnings.append(f"Episode {episode_id} does not end with episode_terminal=True.")

        episodes.append(episode)

    if duplicate_transition_count > 0:
        warnings.append(
            f"Skipped {duplicate_transition_count} duplicated transitions while merging snapshots."
        )

    unmatched_demo_ids = sorted(demo_transition_ids - seen_transition_ids)
    if unmatched_demo_ids:
        warnings.append(
            f"{len(unmatched_demo_ids)} intervention transitions from demo_buffer did not "
            "match any transition in buffer."
        )

    return episodes


def recover_best_effort_episodes(
    buffer_transitions: list[dict[str, Any]],
    demo_transitions: list[dict[str, Any]],
    warnings: list[str],
) -> list[list[dict[str, Any]]]:
    warnings.append(
        "Input transitions do not contain the new transition_metadata fields, so "
        "recovery falls back to splitting by done=True only."
    )
    if demo_transitions:
        warnings.append(
            "demo_buffer cannot be aligned exactly for old-format snapshots, so "
            "intervention labels are omitted in best-effort mode."
        )

    episodes: list[list[dict[str, Any]]] = []
    current_episode: list[dict[str, Any]] = []

    for transition in buffer_transitions:
        current_episode.append(copy.deepcopy(transition))
        if transition_done(transition):
            episodes.append(current_episode)
            current_episode = []

    if current_episode:
        warnings.append(
            "The last saved chunk does not end with done=True; exported as a partial episode."
        )
        episodes.append(current_episode)

    return episodes


def export_episodes(
    episodes: list[list[dict[str, Any]]],
    output_dir: Path,
    gamma: float,
) -> list[dict[str, Any]]:
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for episode_index, episode in enumerate(episodes):
        normalized_episode = normalize_episode_transitions(episode, gamma=gamma)
        episode_path = episodes_dir / f"episode_{episode_index:06d}.pkl"
        with episode_path.open("wb") as handle:
            pickle.dump(normalized_episode, handle)
        summaries.append(summarize_episode(episode_index, normalized_episode))

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recover online rollout snapshots from buffer/demo_buffer into "
            "per-episode pickle files."
        )
    )
    parser.add_argument(
        "--buffer-dir",
        type=Path,
        required=True,
        help="Path to buffer, buffer/by_step, or a transition PKL file.",
    )
    parser.add_argument(
        "--demo-buffer-dir",
        type=Path,
        default=None,
        help="Optional path to demo_buffer, demo_buffer/by_step, or a transition PKL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where recovered episodes will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output_dir if it already exists.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.97,
        help="Discount used to backfill mc_return in recovered episode PKLs.",
    )
    args = parser.parse_args()

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {args.output_dir}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    buffer_files = resolve_transition_files(args.buffer_dir, merge_step_and_time=True)
    demo_files = []
    if args.demo_buffer_dir is not None:
        demo_files = resolve_transition_files(args.demo_buffer_dir, merge_step_and_time=True)

    buffer_transitions = load_transition_items(buffer_files)
    demo_transitions = load_transition_items(demo_files) if demo_files else []

    warnings: list[str] = []
    exact_recovery = supports_exact_recovery(buffer_transitions)
    if not exact_recovery:
        fallback_buffer_files = resolve_transition_files(
            args.buffer_dir, merge_step_and_time=False
        )
        fallback_demo_files = (
            resolve_transition_files(args.demo_buffer_dir, merge_step_and_time=False)
            if args.demo_buffer_dir is not None
            else []
        )
        if fallback_buffer_files != buffer_files or fallback_demo_files != demo_files:
            warnings.append(
                "Inputs do not support exact recovery; fell back to by_step-only snapshot "
                "selection to avoid duplicating old-format time snapshots."
            )
            buffer_files = fallback_buffer_files
            demo_files = fallback_demo_files
            buffer_transitions = load_transition_items(buffer_files)
            demo_transitions = load_transition_items(demo_files) if demo_files else []

    if exact_recovery:
        demo_transition_ids = build_demo_transition_id_set(demo_transitions, warnings)
        episodes = recover_exact_episodes(
            buffer_transitions=buffer_transitions,
            demo_transition_ids=demo_transition_ids,
            warnings=warnings,
        )
        recovery_mode = "exact"
    else:
        episodes = recover_best_effort_episodes(
            buffer_transitions=buffer_transitions,
            demo_transitions=demo_transitions,
            warnings=warnings,
        )
        recovery_mode = "best_effort"

    episode_summaries = export_episodes(episodes, args.output_dir, gamma=args.gamma)

    manifest = {
        "recovery_mode": recovery_mode,
        "buffer_dir": str(args.buffer_dir),
        "demo_buffer_dir": str(args.demo_buffer_dir) if args.demo_buffer_dir else None,
        "buffer_files": [str(path) for path in buffer_files],
        "demo_buffer_files": [str(path) for path in demo_files],
        "num_buffer_transitions": len(buffer_transitions),
        "num_demo_buffer_transitions": len(demo_transitions),
        "num_episodes": len(episodes),
        "gamma": args.gamma,
        "warnings": warnings,
        "episodes": episode_summaries,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(to_serializable(manifest), indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Recovery mode: {recovery_mode}")
    print(f"Recovered {len(episodes)} episodes into {args.output_dir}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
