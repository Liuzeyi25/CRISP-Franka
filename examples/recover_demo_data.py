#!/usr/bin/env python3
"""Recover HIL-SERL transition demo pickle files into readable episode artifacts."""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np


TRANSITION_KEYS = {
    "observations",
    "actions",
    "next_observations",
    "rewards",
    "dones",
}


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


def describe_value(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return f"ndarray scalar dtype={value.dtype} value={value.item()}"
        if value.size <= 12:
            return (
                f"ndarray shape={value.shape} dtype={value.dtype} "
                f"value={value.tolist()}"
            )
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    if isinstance(value, dict):
        return f"dict keys={list(value.keys())}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__} len={len(value)}"
    return f"{type(value).__name__} value={value}"


def normalize_loaded_data(data: Any) -> list[Any]:
    if isinstance(data, dict):
        if "demos" in data and isinstance(data["demos"], (list, tuple)):
            return list(data["demos"])
        if "trajectories" in data and isinstance(data["trajectories"], (list, tuple)):
            return list(data["trajectories"])
        return [data]
    if isinstance(data, (list, tuple)):
        return list(data)
    return [data]


def is_transition(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    return TRANSITION_KEYS.issubset(item.keys())


def split_transition_episodes(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for item in items:
        current.append(item)
        if bool(item.get("dones", False)):
            episodes.append(current)
            current = []

    if current:
        episodes.append(current)
    return episodes


def transition_reward(step: dict[str, Any]) -> float:
    if "reward" in step:
        return float(step["reward"])
    return float(step.get("rewards", 0.0))


def transition_done(step: dict[str, Any]) -> bool:
    if "done" in step:
        return bool(step["done"])
    return bool(step.get("dones", False))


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


def normalize_demo_episode(
    episode: list[dict[str, Any]],
    gamma: float,
) -> list[dict[str, Any]]:
    normalized = [copy.deepcopy(step) for step in episode]
    episode_success, episode_failure = infer_episode_outcome(normalized)

    for step in normalized:
        step["reward"] = float(transition_reward(step))
        step["done"] = bool(transition_done(step))
        step["is_human_intervented"] = bool(step.get("is_human_intervented", True))
        step["success"] = bool(step.get("success", episode_success))
        step["failure"] = bool(step.get("failure", episode_failure))

    running_return = 0.0
    for step in reversed(normalized):
        running_return = float(step["reward"]) + float(gamma) * running_return * (
            1.0 - float(step["done"])
        )
        step["mc_return"] = float(running_return)

    return normalized


def squeeze_singleton_prefix(array: np.ndarray, target_ndim: int) -> np.ndarray:
    while array.ndim > target_ndim and array.shape[0] == 1:
        array = array[0]
    return array


def extract_image(frame_like: Any) -> np.ndarray:
    frame = np.asarray(frame_like)
    frame = squeeze_singleton_prefix(frame, 3)
    if frame.ndim != 3:
        raise ValueError(f"Expected image-like array, got shape {frame.shape}")
    return frame.astype(np.uint8, copy=False)


def extract_state_vector(state_like: Any) -> np.ndarray:
    state = np.asarray(state_like)
    state = squeeze_singleton_prefix(state, 1)
    return np.asarray(state, dtype=np.float32).reshape(-1)


def stack_optional(values: list[Any]) -> np.ndarray | None:
    arrays = [np.asarray(v) for v in values if v is not None]
    if not arrays:
        return None

    normalized = []
    for arr in arrays:
        if arr.ndim == 0:
            arr = arr.reshape(1)
        normalized.append(arr)

    try:
        return np.stack(normalized, axis=0)
    except ValueError:
        return np.array([arr.tolist() for arr in normalized], dtype=object)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(to_serializable(payload), indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(to_serializable(row), ensure_ascii=False))
            handle.write("\n")


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        return

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {path}")

    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"Inconsistent frame size for {path}: expected {(height, width)}, "
                    f"got {frame.shape[:2]}"
                )
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def print_episode_schema(episode_index: int, episode: list[dict[str, Any]]) -> None:
    first = episode[0]
    episode_return = float(sum(float(step.get("rewards", 0.0)) for step in episode))
    success = bool(episode[-1].get("rewards", 0))
    print(
        f"\nEpisode {episode_index:04d}: "
        f"length={len(episode)} return={episode_return:.2f} success={success}"
    )
    print(f"  top_level_keys={list(first.keys())}")

    observations = first.get("observations", {})
    if isinstance(observations, dict):
        print(f"  observation_keys={list(observations.keys())}")
        for key, value in observations.items():
            print(f"    observations[{key}] -> {describe_value(np.asarray(value))}")

    next_observations = first.get("next_observations", {})
    if isinstance(next_observations, dict):
        print(f"  next_observation_keys={list(next_observations.keys())}")
        for key, value in next_observations.items():
            print(f"    next_observations[{key}] -> {describe_value(np.asarray(value))}")

    infos = first.get("infos", {})
    if isinstance(infos, dict):
        print(f"  info_keys={list(infos.keys())}")
        for key, value in infos.items():
            if key == "original_state_obs" and isinstance(value, dict):
                print(f"    infos[{key}] -> dict keys={list(value.keys())}")
                for sub_key, sub_value in value.items():
                    print(
                        "      "
                        f"original_state_obs[{sub_key}] -> "
                        f"{describe_value(np.asarray(sub_value))}"
                    )
            else:
                printable = np.asarray(value) if not isinstance(value, dict) else value
                print(f"    infos[{key}] -> {describe_value(printable)}")

    print(f"  sample_action -> {describe_value(np.asarray(first.get('actions')))}")
    print(f"  sample_reward -> {first.get('rewards')}")
    print(f"  sample_done -> {first.get('dones')}")


def export_episode(
    episode_index: int,
    episode: list[dict[str, Any]],
    output_dir: Path,
    fps: float,
) -> dict[str, Any]:
    episode_dir = output_dir / f"episode_{episode_index:04d}"
    episode_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = episode_dir / "frames"
    videos_dir = episode_dir / "videos"
    frames_dir.mkdir(exist_ok=True)
    videos_dir.mkdir(exist_ok=True)

    first = episode[0]
    camera_keys = [
        key
        for key in first["observations"].keys()
        if key != "state"
    ]

    actions = np.stack([np.asarray(step["actions"], dtype=np.float32) for step in episode], axis=0)
    rewards = np.asarray([step.get("rewards", 0.0) for step in episode], dtype=np.float32)
    dones = np.asarray([bool(step.get("dones", False)) for step in episode], dtype=bool)
    masks = np.asarray([step.get("masks", 1.0) for step in episode], dtype=np.float32)
    mc_returns = None
    if any("mc_return" in step for step in episode):
        mc_returns = np.asarray(
            [step.get("mc_return", np.nan) for step in episode],
            dtype=np.float32,
        )
    processed_obs_state = np.stack(
        [extract_state_vector(step["observations"]["state"]) for step in episode],
        axis=0,
    )
    processed_next_state = np.stack(
        [extract_state_vector(step["next_observations"]["state"]) for step in episode],
        axis=0,
    )

    np.save(episode_dir / "actions.npy", actions)
    np.savetxt(episode_dir / "actions.csv", actions, delimiter=",")
    np.save(episode_dir / "rewards.npy", rewards)
    np.save(episode_dir / "dones.npy", dones)
    np.save(episode_dir / "masks.npy", masks)
    if mc_returns is not None:
        np.save(episode_dir / "mc_returns.npy", mc_returns)
    np.save(episode_dir / "processed_state_observations.npy", processed_obs_state)
    np.save(episode_dir / "processed_state_next_observations.npy", processed_next_state)

    infos_rows = [step.get("infos", {}) for step in episode]
    write_jsonl(episode_dir / "infos.jsonl", infos_rows)

    original_state_rows = [
        step.get("infos", {}).get("original_state_obs")
        for step in episode
        if isinstance(step.get("infos", {}).get("original_state_obs"), dict)
    ]
    if original_state_rows:
        original_state_dir = episode_dir / "original_state_obs"
        original_state_dir.mkdir(exist_ok=True)
        keys = sorted(
            {
                key
                for row in original_state_rows
                for key in row.keys()
            }
        )
        manifest = {}
        for key in keys:
            stacked = stack_optional([row.get(key) for row in original_state_rows])
            if stacked is None:
                continue
            file_path = original_state_dir / f"{key}.npy"
            np.save(file_path, stacked)
            manifest[key] = str(file_path.name)
        write_json(original_state_dir / "manifest.json", manifest)

    for camera_key in camera_keys:
        camera_frames = [
            extract_image(step["observations"][camera_key])
            for step in episode
        ]
        camera_frames.append(extract_image(episode[-1]["next_observations"][camera_key]))

        camera_dir = frames_dir / camera_key
        camera_dir.mkdir(exist_ok=True)
        for frame_index, frame in enumerate(camera_frames):
            frame_path = camera_dir / f"frame_{frame_index:06d}.png"
            cv2.imwrite(str(frame_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        write_video(videos_dir / f"{camera_key}.mp4", camera_frames, fps=fps)

    summary = {
        "episode_index": episode_index,
        "length": len(episode),
        "return": float(rewards.sum()),
        "success": bool(rewards[-1]) if len(rewards) else False,
        "camera_keys": camera_keys,
        "top_level_keys": list(first.keys()),
        "observation_keys": list(first["observations"].keys()),
        "info_keys": list(first.get("infos", {}).keys()),
    }
    write_json(episode_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recover HIL-SERL transition demo pickle files into videos, frames, and arrays."
    )
    parser.add_argument("demo_pkl", type=Path, help="Path to a HIL-SERL demo .pkl file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <demo_pkl_parent>/<demo_pkl_stem>_recovered.",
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
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.97,
        help="Discount used to backfill mc_return in recovered episode PKLs.",
    )
    args = parser.parse_args()

    if not args.demo_pkl.exists():
        raise FileNotFoundError(f"File not found: {args.demo_pkl}")

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.demo_pkl.parent / f"{args.demo_pkl.stem}_recovered"
    )
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with args.demo_pkl.open("rb") as handle:
        data = pickle.load(handle)

    items = normalize_loaded_data(data)
    if not items:
        raise ValueError(f"No items found in {args.demo_pkl}")

    if not all(is_transition(item) for item in items):
        raise ValueError(
            "This script currently supports transition-style demo PKLs only. "
            "Use inspect_demo_pkl.py first to inspect other formats."
        )

    episodes = split_transition_episodes(items)
    if args.max_episodes is not None and args.max_episodes >= 0:
        episodes = episodes[: args.max_episodes]
    episodes = [normalize_demo_episode(episode, gamma=args.gamma) for episode in episodes]

    print(f"Input file: {args.demo_pkl}")
    print(f"Output dir: {output_dir}")
    print(f"Detected {len(episodes)} episode(s)")

    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for episode_index, episode in enumerate(episodes):
        print_episode_schema(episode_index, episode)
        episode_pkl_path = episodes_dir / f"episode_{episode_index:04d}.pkl"
        with episode_pkl_path.open("wb") as handle:
            pickle.dump(episode, handle)
        summary = {
            "episode_pkl": str(episode_pkl_path),
            **export_episode(
                episode_index=episode_index,
                episode=episode,
                output_dir=output_dir,
                fps=args.fps,
            ),
        }
        summaries.append(summary)

    write_json(
        output_dir / "manifest.json",
        {
            "source_demo_pkl": str(args.demo_pkl),
            "num_episodes": len(episodes),
            "fps": args.fps,
            "gamma": args.gamma,
            "episodes": summaries,
        },
    )
    print(f"\nRecovered {len(episodes)} episode(s) into {output_dir}")


if __name__ == "__main__":
    main()
