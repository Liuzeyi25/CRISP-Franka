#!/usr/bin/env python3

import os
import pickle as pkl
from pathlib import Path

from absl import app, flags

from experiments.mappings import CONFIG_MAPPING
from grasp_penalty import DEFAULT_GRASP_PENALTY, ensure_grasp_penalty


FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Experiment name to backfill grasp_penalty for.")
flags.DEFINE_boolean("dry_run", False, "Inspect files without writing updates.")


def _iter_transition_files(task_root: Path):
    offline_root = task_root / "datasets" / "offline_demos"
    if offline_root.exists():
        for path in sorted(offline_root.rglob("*.pkl")):
            yield path

    online_root = task_root / "online_rollouts"
    if online_root.exists():
        for path in sorted(online_root.rglob("transitions_*.pkl")):
            yield path


def _load_config(exp_name: str):
    if exp_name not in CONFIG_MAPPING:
        raise KeyError(f"Unknown experiment: {exp_name}")
    return CONFIG_MAPPING[exp_name]()


def _backfill_file(path: Path, penalty: float, dry_run: bool) -> tuple[int, int]:
    with path.open("rb") as handle:
        data = pkl.load(handle)

    if not isinstance(data, list):
        print(f"Skipping non-list payload: {path}")
        return 0, 0

    updated = 0
    total = 0
    for transition in data:
        if not isinstance(transition, dict):
            continue
        total += 1
        had_top_level = "grasp_penalty" in transition
        had_info_level = (
            isinstance(transition.get("infos"), dict)
            and "grasp_penalty" in transition["infos"]
        )
        ensure_grasp_penalty(transition, penalty=penalty)
        if not had_top_level or not had_info_level:
            updated += 1

    if updated > 0 and not dry_run:
        tmp_path = path.with_name(path.name + ".tmp")
        with tmp_path.open("wb") as handle:
            pkl.dump(data, handle, protocol=pkl.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)

    return updated, total


def main(_):
    if not FLAGS.exp_name:
        raise ValueError("--exp_name is required")

    config = _load_config(FLAGS.exp_name)
    task_root = config.task_root()
    penalty = float(getattr(config, "grasp_penalty_value", DEFAULT_GRASP_PENALTY))

    print(f"task_root: {task_root}")
    print(f"grasp_penalty_value: {penalty:.4f}")
    print(f"dry_run: {FLAGS.dry_run}")

    total_files = 0
    touched_files = 0
    updated_transitions = 0
    seen_transitions = 0

    for path in _iter_transition_files(task_root):
        total_files += 1
        updated, total = _backfill_file(path, penalty=penalty, dry_run=FLAGS.dry_run)
        seen_transitions += total
        updated_transitions += updated
        if updated > 0:
            touched_files += 1
            print(f"updated {path}: {updated}/{total} transitions")

    print(
        "summary: "
        f"files_scanned={total_files} "
        f"files_updated={touched_files} "
        f"transitions_scanned={seen_transitions} "
        f"transitions_updated={updated_transitions}"
    )


if __name__ == "__main__":
    app.run(main)
