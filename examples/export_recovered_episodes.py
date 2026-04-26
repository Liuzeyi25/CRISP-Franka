#!/usr/bin/env python3
"""Export recovered episode pickle files into videos, frames, and CSV artifacts."""

from __future__ import annotations

import argparse
import pickle
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from recover_demo_data import export_episode, write_json, write_jsonl


EPISODE_FILE_RE = re.compile(r"^episode_(\d+)\.pkl$")


def resolve_episode_files(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if path.is_file():
        return [path]

    episodes_dir = path / "episodes"
    if episodes_dir.is_dir():
        files = sorted(episodes_dir.glob("episode_*.pkl"))
        if files:
            return files

    direct_files = sorted(path.glob("episode_*.pkl"))
    if direct_files:
        return direct_files

    raise FileNotFoundError(f"No episode_*.pkl files found under {path}")


def parse_episode_index(path: Path, fallback_index: int) -> int:
    match = EPISODE_FILE_RE.match(path.name)
    if match:
        return int(match.group(1))
    return fallback_index


def load_episode(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        episode = pickle.load(handle)

    if not isinstance(episode, list):
        raise ValueError(f"Expected list payload in {path}, got {type(episode).__name__}")
    for step in episode:
        if not isinstance(step, dict):
            raise ValueError(
                f"Expected transition dict entries in {path}, got {type(step).__name__}"
            )
    return episode


def write_csv_series(path: Path, values: list[Any], fmt: str) -> None:
    array = np.asarray(values)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    np.savetxt(path, array, delimiter=",", fmt=fmt)


def transition_reward(step: dict[str, Any]) -> float:
    if "reward" in step:
        return float(step["reward"])
    return float(step.get("rewards", 0.0))


def transition_done(step: dict[str, Any]) -> bool:
    if "done" in step:
        return bool(step["done"])
    return bool(step.get("dones", False))


def transition_is_intervention(step: dict[str, Any]) -> bool:
    if "is_human_intervented" in step:
        return bool(step["is_human_intervented"])
    return bool(step.get("transition_metadata", {}).get("is_intervention", False))


def summarize_transition_metadata(episode: list[dict[str, Any]]) -> dict[str, Any]:
    first_meta = episode[0].get("transition_metadata", {}) if episode else {}
    last_meta = episode[-1].get("transition_metadata", {}) if episode else {}
    intervention_flags = [transition_is_intervention(step) for step in episode]

    return {
        "exp_name": first_meta.get("exp_name"),
        "run_id": first_meta.get("run_id"),
        "run_date": first_meta.get("run_date"),
        "episode_id": first_meta.get("episode_id"),
        "global_step_range": [
            first_meta.get("global_step"),
            last_meta.get("global_step"),
        ],
        "length": len(episode),
        "has_intervention": bool(sum(intervention_flags) > 0),
        "num_intervention_steps": int(sum(intervention_flags)),
        "terminated": bool(last_meta.get("terminated", False)),
        "truncated": bool(last_meta.get("truncated", False)),
        "episode_terminal": bool(last_meta.get("episode_terminal", False)),
    }


def export_episode_extras(
    episode: list[dict[str, Any]],
    episode_dir: Path,
) -> dict[str, Any]:
    rewards = [transition_reward(step) for step in episode]
    dones = [int(transition_done(step)) for step in episode]
    masks = [float(step.get("masks", 1.0)) for step in episode]
    mc_returns = [step.get("mc_return") for step in episode]
    intervention_flags = [int(transition_is_intervention(step)) for step in episode]
    metadata_rows = [step.get("transition_metadata", {}) for step in episode]

    write_csv_series(episode_dir / "rewards.csv", rewards, fmt="%.8f")
    write_csv_series(episode_dir / "dones.csv", dones, fmt="%d")
    write_csv_series(episode_dir / "masks.csv", masks, fmt="%.8f")
    if any(value is not None for value in mc_returns):
        write_csv_series(
            episode_dir / "mc_returns.csv",
            [float(value) if value is not None else np.nan for value in mc_returns],
            fmt="%.8f",
        )
    write_csv_series(
        episode_dir / "intervention_flags.csv",
        intervention_flags,
        fmt="%d",
    )
    write_jsonl(episode_dir / "transition_metadata.jsonl", metadata_rows)

    metadata_summary = summarize_transition_metadata(episode)
    write_json(episode_dir / "transition_metadata_summary.json", metadata_summary)
    return metadata_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export recovered episode_*.pkl files into videos, frames, CSVs, and "
            "metadata summaries."
        )
    )
    parser.add_argument(
        "episodes_path",
        type=Path,
        help="Recovered output dir, episodes dir, or a single episode_*.pkl file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Defaults to <episodes_path>/exports or "
            "<episode_parent>/<episode_stem>_exported for a single file."
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="FPS for exported MP4 videos.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optionally limit how many episodes to export.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    args = parser.parse_args()

    episode_files = resolve_episode_files(args.episodes_path)
    if args.max_episodes is not None and args.max_episodes >= 0:
        episode_files = episode_files[: args.max_episodes]

    if not episode_files:
        raise ValueError(f"No episode files selected from {args.episodes_path}")

    if args.output_dir is not None:
        output_dir = args.output_dir
    elif args.episodes_path.is_file():
        output_dir = args.episodes_path.parent / f"{args.episodes_path.stem}_exported"
    else:
        output_dir = args.episodes_path / "exports"

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for fallback_index, episode_path in enumerate(episode_files):
        episode_index = parse_episode_index(episode_path, fallback_index)
        episode = load_episode(episode_path)
        export_summary = export_episode(
            episode_index=episode_index,
            episode=episode,
            output_dir=output_dir,
            fps=args.fps,
        )
        episode_dir = output_dir / f"episode_{episode_index:04d}"
        metadata_summary = export_episode_extras(episode, episode_dir)
        summaries.append(
            {
                "source_episode_pkl": str(episode_path),
                "episode_index": episode_index,
                "export_summary": export_summary,
                "metadata_summary": metadata_summary,
            }
        )
        print(f"Exported {episode_path.name} -> {episode_dir}")

    write_json(
        output_dir / "manifest.json",
        {
            "source": str(args.episodes_path),
            "fps": args.fps,
            "num_episodes": len(summaries),
            "episodes": summaries,
        },
    )
    print(f"Exported {len(summaries)} episode(s) into {output_dir}")


if __name__ == "__main__":
    main()
