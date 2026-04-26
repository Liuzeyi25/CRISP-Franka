#!/usr/bin/env python3
"""Inspect HIL-SERL demo pickle files.

This script prints:
- top-level object information
- dataset format inference (transition list vs trajectory list)
- aggregate schema statistics
- optional per-item details for selected indices
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np


CANDIDATE_TRAJ_KEYS = ("actions", "rewards", "dones", "observations", "next_observations")


def is_sequence_like(value: Any) -> bool:
    if isinstance(value, (str, bytes, dict)):
        return False
    return hasattr(value, "__len__")


def describe_array_like(value: Any) -> str:
    """Return a compact description (type/shape/dtype/len) for a value."""
    if isinstance(value, np.ndarray):
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    if isinstance(value, (list, tuple)):
        prefix = type(value).__name__
        if not value:
            return f"{prefix} len=0"
        first = value[0]
        if isinstance(first, np.ndarray):
            return f"{prefix} len={len(value)} first=ndarray{first.shape}"
        return f"{prefix} len={len(value)} first_type={type(first).__name__}"
    if isinstance(value, dict):
        return f"dict keys={list(value.keys())}"
    return type(value).__name__


def normalize_to_items(data: Any) -> list[Any]:
    """Best-effort normalization from loaded object to item list."""
    if isinstance(data, dict):
        if "demos" in data and isinstance(data["demos"], (list, tuple)):
            return list(data["demos"])
        if "trajectories" in data and isinstance(data["trajectories"], (list, tuple)):
            return list(data["trajectories"])
        return [data]

    if isinstance(data, (list, tuple)):
        return list(data)

    return [data]


def infer_item_kind(item: Any) -> str:
    """Infer whether an item is likely a transition or a trajectory."""
    if not isinstance(item, dict):
        return "unknown"

    keys = set(item.keys())
    transition_signature = {"observations", "actions", "next_observations", "rewards", "dones"}
    if transition_signature.issubset(keys):
        # Transition entries often store scalar reward/done and a fixed-size action vector.
        if np.isscalar(item.get("rewards")) and np.isscalar(item.get("dones")):
            return "transition"

    # Trajectory entries usually store per-step arrays/lists under these fields.
    sequence_hits = 0
    for k in CANDIDATE_TRAJ_KEYS:
        if k in item and is_sequence_like(item[k]):
            sequence_hits += 1
    if sequence_hits >= 2:
        return "trajectory"

    return "unknown"


def infer_trajectory_horizon(item: Any) -> tuple[int | None, str]:
    """Infer trajectory horizon if item appears trajectory-like."""
    if not isinstance(item, dict):
        return None, "not_dict"
    for key in CANDIDATE_TRAJ_KEYS:
        if key in item and is_sequence_like(item[key]):
            try:
                return len(item[key]), key
            except Exception:
                continue
    return None, "unavailable"


def summarize_item_keys(items: list[Any], sample_size: int = 100) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items[:sample_size]:
        if not isinstance(item, dict):
            continue
        for key in item.keys():
            counts[key] = counts.get(key, 0) + 1
    return counts


def to_float_scalar(value: Any) -> float | None:
    """Convert common scalar-like values to float; return None when unsupported."""
    if np.isscalar(value):
        try:
            return float(value)
        except Exception:
            return None
    return None


def split_transition_demos_by_reward_one(items: list[Any]) -> tuple[list[tuple[int, int]], list[int]]:
    """Split transition indices into demos, ending a demo when reward == 1."""
    demo_ranges: list[tuple[int, int]] = []
    reward_one_indices: list[int] = []
    start = 0

    for idx, item in enumerate(items):
        if not isinstance(item, dict) or "rewards" not in item:
            continue
        reward_value = to_float_scalar(item["rewards"])
        if reward_value is None:
            continue
        if np.isclose(reward_value, 1.0):
            demo_ranges.append((start, idx))
            reward_one_indices.append(idx)
            start = idx + 1

    return demo_ranges, reward_one_indices


def print_item_details(item: Any, item_idx: int) -> None:
    """Print schema/details for one item."""
    print(f"\nItem[{item_idx}] type={type(item).__name__}")

    kind = infer_item_kind(item)
    print(f"  inferred_kind={kind}")

    if isinstance(item, dict):
        if kind == "trajectory":
            horizon, source = infer_trajectory_horizon(item)
            if horizon is not None:
                print(f"  inferred_horizon={horizon} (source={source})")
        elif kind == "transition" and "actions" in item:
            try:
                print(f"  action_dim={len(item['actions'])}")
            except Exception:
                pass
        print(f"  keys={list(item.keys())}")
        for key, value in item.items():
            print(f"    - {key}: {describe_array_like(value)}")
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect demo pickle files.")
    parser.add_argument(
        "demo_pkl",
        nargs="?",
        type=Path,
        help="Path to .pkl file, e.g. examples/experiments/.../demo_data/*.pkl",
    )
    parser.add_argument(
        "--demo_pkl",
        dest="demo_pkl_opt",
        type=Path,
        default=None,
        help="Path to .pkl file (flag style).",
    )
    parser.add_argument(
        "--show-items",
        type=int,
        default=3,
        help="How many items to print in detail (default: 3).",
    )
    parser.add_argument(
        "--show-all-horizons",
        action="store_true",
        help="Print the full inferred horizon list for trajectory-like items.",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        default=None,
        help="Specific item indices to inspect (overrides --show-items).",
    )
    parser.add_argument(
        "--split-by-reward-one",
        action="store_true",
        help="For transition datasets, split demos by reward==1 terminal transitions.",
    )
    parser.add_argument(
        "--show-demo-boundaries",
        type=int,
        default=10,
        help="How many split demo boundaries to print when --split-by-reward-one is enabled.",
    )
    args = parser.parse_args()

    demo_pkl = args.demo_pkl_opt if args.demo_pkl_opt is not None else args.demo_pkl
    if demo_pkl is None:
        parser.error("Please provide a demo pickle path as positional 'demo_pkl' or '--demo_pkl'.")

    if not demo_pkl.exists():
        raise FileNotFoundError(f"File not found: {demo_pkl}")

    with demo_pkl.open("rb") as f:
        data = pickle.load(f)

    items = normalize_to_items(data)

    kind_counts: dict[str, int] = {"transition": 0, "trajectory": 0, "unknown": 0}
    horizons: list[int] = []
    horizon_sources: set[str] = set()
    for item in items:
        kind = infer_item_kind(item)
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        if kind == "trajectory":
            horizon, source = infer_trajectory_horizon(item)
            if horizon is not None:
                horizons.append(horizon)
                horizon_sources.add(source)

    key_counts = summarize_item_keys(items, sample_size=min(200, len(items)))

    print("=== Demo PKL Inspection ===")
    print(f"file: {demo_pkl}")
    print(f"top_level_type: {type(data).__name__}")
    print(f"num_items: {len(items)}")
    print(f"inferred_format_counts: {kind_counts}")
    if key_counts:
        print(f"sample_key_presence_counts(first_{min(200, len(items))}_items): {key_counts}")

    if horizons:
        horizon_array = np.array(horizons, dtype=np.float64)
        print(
            "trajectory_horizon_stats: "
            f"avg={horizon_array.mean():.4f}, min={int(horizon_array.min())}, "
            f"max={int(horizon_array.max())}, median={float(np.median(horizon_array)):.4f}, "
            f"std={horizon_array.std():.4f}"
        )
        print(f"trajectory_horizon_sources: {sorted(horizon_sources)}")
        if args.show_all_horizons:
            print("all_trajectory_horizons:")
            print([int(x) for x in horizon_array.tolist()])
    else:
        print("trajectory_horizon_stats: unavailable (dataset appears transition-like)")

    if args.split_by_reward_one and kind_counts.get("transition", 0) > 0:
        demo_ranges, reward_one_indices = split_transition_demos_by_reward_one(items)
        print("\n=== Transition Demo Split (reward==1) ===")
        print(f"num_reward_one_transitions: {len(reward_one_indices)}")
        print(f"num_complete_demos: {len(demo_ranges)}")

        if demo_ranges:
            demo_lengths = np.array([end - start + 1 for start, end in demo_ranges], dtype=np.float64)
            print(
                "demo_length_stats: "
                f"avg={demo_lengths.mean():.4f}, min={int(demo_lengths.min())}, "
                f"max={int(demo_lengths.max())}, median={float(np.median(demo_lengths)):.4f}, "
                f"std={demo_lengths.std():.4f}"
            )

            count_to_show = min(max(args.show_demo_boundaries, 0), len(demo_ranges))
            if count_to_show > 0:
                print(f"first_{count_to_show}_demo_ranges(start,end,len):")
                for i in range(count_to_show):
                    start_idx, end_idx = demo_ranges[i]
                    print(f"  demo[{i}]: ({start_idx}, {end_idx}, {end_idx - start_idx + 1})")

            last_end = demo_ranges[-1][1]
            if last_end < len(items) - 1:
                print(f"trailing_incomplete_segment: ({last_end + 1}, {len(items) - 1})")
            else:
                print("trailing_incomplete_segment: none")
        else:
            print("demo_length_stats: unavailable (no reward==1 transitions found)")

    if args.indices is not None and len(args.indices) > 0:
        target_indices = [idx for idx in args.indices if 0 <= idx < len(items)]
    else:
        target_indices = list(range(min(max(args.show_items, 0), len(items))))

    for idx in target_indices:
        print_item_details(items[idx], idx)


if __name__ == "__main__":
    main()
