#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from experiments.mappings import CONFIG_MAPPING
from serl_launcher.utils.flax_checkpoints import checkpoints
from serl_launcher.utils.import_utils import suppress_stderr

with suppress_stderr():
    from serl_launcher.utils.launcher import (
        make_sac_pixel_agent,
        make_sac_pixel_agent_hybrid_dual_arm,
        make_sac_pixel_agent_hybrid_single_arm,
    )


STEP_CHECKPOINT_RE = re.compile(r"^checkpoint_(\d{7})$")
TIME_CHECKPOINT_RE = re.compile(r"^checkpoint_(\d{8})_(\d{4})$")


@dataclass(frozen=True)
class CheckpointArtifact:
    run_id: str
    kind: str
    name: str
    path: Path
    modified_at: float
    step: int | None = None
    elapsed_minutes: int | None = None


@dataclass(frozen=True)
class EvaluationResult:
    checkpoint_name: str
    num_episodes: int
    success_count: int
    success_rate: float
    average_success_time_sec: float | None
    average_episode_time_sec: float
    episode_rewards: list[float]
    episode_durations_sec: list[float]


@dataclass(frozen=True)
class EvaluationRecord:
    exp_name: str
    run_id: str
    checkpoint_name: str
    checkpoint_path: str
    checkpoint_kind: str
    step: int | None
    elapsed_minutes: int | None
    evaluated_at: str
    num_episodes: int
    success_count: int
    success_rate: float
    average_success_time_sec: float | None
    average_episode_time_sec: float
    report_path: str
    episode_rewards: list[float]
    episode_durations_sec: list[float]


@dataclass
class RunSummary:
    run_id: str
    checkpoint_run_dir: Path
    checkpoint_by_step_dir: Path
    checkpoint_by_time_dir: Path
    log_run_dir: Path
    active_run: bool
    run_meta: dict | None
    step_artifacts: list[CheckpointArtifact] = field(default_factory=list)
    time_artifacts: list[CheckpointArtifact] = field(default_factory=list)
    eval_results: dict[str, EvaluationResult] = field(default_factory=dict)
    selected_eval_targets: list[str] = field(default_factory=list)
    history_records: list[EvaluationRecord] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize hil-serl checkpoints and optionally evaluate selected "
            "step checkpoints on the robot."
        )
    )
    parser.add_argument(
        "--exp_name",
        required=True,
        help="Experiment name registered in examples/experiments/mappings.py.",
    )
    parser.add_argument(
        "--run_id",
        action="append",
        default=[],
        help="Run id to summarize. Repeat to inspect multiple runs.",
    )
    parser.add_argument(
        "--checkpoint-step",
        dest="checkpoint_steps",
        type=int,
        nargs="+",
        action="append",
        default=[],
        help=(
            "One or more by_step checkpoint steps to evaluate. "
            "Example: --checkpoint-step 1000 2000"
        ),
    )
    parser.add_argument(
        "--all-step-checkpoints",
        action="store_true",
        help="Evaluate every by_step checkpoint in each selected run.",
    )
    parser.add_argument(
        "--latest-n",
        type=int,
        default=1,
        help=(
            "When evaluating and no explicit --checkpoint-step is given, "
            "evaluate the latest N by_step checkpoints per run."
        ),
    )
    parser.add_argument(
        "--eval-n-trajs",
        type=int,
        default=0,
        help="Number of trajectories to run for each selected checkpoint.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--argmax",
        action="store_true",
        help="Use argmax=True when sampling actions during evaluation.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Pass save_video=True to the experiment environment.",
    )
    parser.add_argument(
        "--inter-episode-pause-sec",
        type=float,
        default=None,
        help=(
            "Override the pause between evaluation episodes. By default the "
            "experiment config value is used."
        ),
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Optional output markdown path. Defaults under task_root/logs/.",
    )
    return parser.parse_args()


def print_green(message: str) -> None:
    print(f"\033[92m {message}\033[00m")


def resolve_inter_episode_pause_sec(config, override: float | None) -> float:
    if override is not None:
        return float(override)
    return float(getattr(config, "inter_episode_pause_sec", 0.0))


def sleep_until_next_episode_window(
    episode_end_time: float,
    inter_episode_pause_sec: float,
    label: str,
) -> None:
    if inter_episode_pause_sec <= 0.0:
        return

    remaining = inter_episode_pause_sec - (time.time() - episode_end_time)
    if remaining <= 0.0:
        return

    print(
        f"Waiting {remaining:.2f}s before {label} "
        f"(target inter-episode gap {inter_episode_pause_sec:.2f}s)."
    )
    time.sleep(remaining)


def format_wall_time(timestamp: float) -> str:
    return dt.datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def format_metric(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def flatten_checkpoint_steps(step_groups: list[list[int]]) -> set[int]:
    return {step for group in step_groups for step in group}


def load_run_meta(log_run_dir: Path) -> dict | None:
    meta_path = log_run_dir / "run_meta.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"read_error": str(exc), "path": str(meta_path)}


def parse_step_checkpoint(path: Path) -> int | None:
    match = STEP_CHECKPOINT_RE.match(path.name)
    return int(match.group(1)) if match else None


def parse_time_checkpoint(path: Path) -> tuple[str, int] | None:
    match = TIME_CHECKPOINT_RE.match(path.name)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def discover_step_artifacts(run_id: str, directory: Path) -> list[CheckpointArtifact]:
    if not directory.exists():
        return []

    artifacts: list[CheckpointArtifact] = []
    for path in natsorted(directory.glob("checkpoint_*"), key=lambda item: item.name):
        step = parse_step_checkpoint(path)
        if step is None:
            continue
        artifacts.append(
            CheckpointArtifact(
                run_id=run_id,
                kind="by_step",
                name=path.name,
                path=path,
                modified_at=path.stat().st_mtime,
                step=step,
            )
        )
    return artifacts


def discover_time_artifacts(run_id: str, directory: Path) -> list[CheckpointArtifact]:
    if not directory.exists():
        return []

    artifacts: list[CheckpointArtifact] = []
    for path in natsorted(directory.glob("checkpoint_*"), key=lambda item: item.name):
        parsed = parse_time_checkpoint(path)
        if parsed is None:
            continue
        _, elapsed_minutes = parsed
        artifacts.append(
            CheckpointArtifact(
                run_id=run_id,
                kind="by_time",
                name=path.name,
                path=path,
                modified_at=path.stat().st_mtime,
                elapsed_minutes=elapsed_minutes,
            )
        )
    return artifacts


def read_active_run_id(task_root: Path) -> str | None:
    active_path = task_root / ".active_run_id"
    if not active_path.exists():
        return None
    content = active_path.read_text(encoding="utf-8").strip()
    return content or None


def discover_all_run_ids(checkpoints_root: Path) -> list[str]:
    if not checkpoints_root.exists():
        return []
    return [
        path.name
        for path in natsorted(checkpoints_root.iterdir(), key=lambda item: item.name)
        if path.is_dir()
    ]


def resolve_run_ids(
    args: argparse.Namespace,
    task_root: Path,
    checkpoints_root: Path,
) -> list[str]:
    available_run_ids = discover_all_run_ids(checkpoints_root)
    if args.run_id:
        return args.run_id

    active_run_id = read_active_run_id(task_root)
    if active_run_id and (checkpoints_root / active_run_id).exists():
        return [active_run_id]

    if args.eval_n_trajs > 0:
        return available_run_ids[-1:] if available_run_ids else []
    return available_run_ids


def history_json_path(log_run_dir: Path) -> Path:
    return log_run_dir / "eval_reports" / "eval_history.json"


def history_md_path(log_run_dir: Path) -> Path:
    return log_run_dir / "eval_reports" / "eval_history.md"


def load_history_records(log_run_dir: Path) -> list[EvaluationRecord]:
    path = history_json_path(log_run_dir)
    if not path.exists():
        return []

    try:
        raw_records = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [
            EvaluationRecord(
                exp_name="unknown",
                run_id=log_run_dir.name,
                checkpoint_name="history_read_error",
                checkpoint_path=str(path),
                checkpoint_kind="history",
                step=None,
                elapsed_minutes=None,
                evaluated_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                num_episodes=0,
                success_count=0,
                success_rate=0.0,
                average_success_time_sec=None,
                average_episode_time_sec=0.0,
                report_path=f"history read error: {exc}",
                episode_rewards=[],
                episode_durations_sec=[],
            )
        ]

    records: list[EvaluationRecord] = []
    for item in raw_records:
        records.append(
            EvaluationRecord(
                exp_name=str(item.get("exp_name", "")),
                run_id=str(item.get("run_id", log_run_dir.name)),
                checkpoint_name=str(item.get("checkpoint_name", "")),
                checkpoint_path=str(item.get("checkpoint_path", "")),
                checkpoint_kind=str(item.get("checkpoint_kind", "by_step")),
                step=item.get("step"),
                elapsed_minutes=item.get("elapsed_minutes"),
                evaluated_at=str(item.get("evaluated_at", "")),
                num_episodes=int(item.get("num_episodes", 0)),
                success_count=int(item.get("success_count", 0)),
                success_rate=float(item.get("success_rate", 0.0)),
                average_success_time_sec=item.get("average_success_time_sec"),
                average_episode_time_sec=float(item.get("average_episode_time_sec", 0.0)),
                report_path=str(item.get("report_path", "")),
                episode_rewards=[float(x) for x in item.get("episode_rewards", [])],
                episode_durations_sec=[
                    float(x) for x in item.get("episode_durations_sec", [])
                ],
            )
        )
    return records


def write_history_records(log_run_dir: Path, records: list[EvaluationRecord]) -> None:
    path = history_json_path(log_run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(record) for record in records]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def latest_history_by_checkpoint(
    records: list[EvaluationRecord],
) -> dict[str, EvaluationRecord]:
    latest: dict[str, EvaluationRecord] = {}
    for record in sorted(records, key=lambda item: (item.evaluated_at, item.checkpoint_name)):
        latest[record.checkpoint_name] = record
    return latest


def build_run_summary(
    run_id: str,
    checkpoints_root: Path,
    logs_root: Path,
    active_run_id: str | None,
) -> RunSummary:
    checkpoint_run_dir = checkpoints_root / run_id
    if not checkpoint_run_dir.exists():
        raise FileNotFoundError(f"Checkpoint run directory not found: {checkpoint_run_dir}")

    checkpoint_by_step_dir = checkpoint_run_dir / "by_step"
    checkpoint_by_time_dir = checkpoint_run_dir / "by_time"
    log_run_dir = logs_root / run_id

    return RunSummary(
        run_id=run_id,
        checkpoint_run_dir=checkpoint_run_dir,
        checkpoint_by_step_dir=checkpoint_by_step_dir,
        checkpoint_by_time_dir=checkpoint_by_time_dir,
        log_run_dir=log_run_dir,
        active_run=run_id == active_run_id,
        run_meta=load_run_meta(log_run_dir),
        step_artifacts=discover_step_artifacts(run_id, checkpoint_by_step_dir),
        time_artifacts=discover_time_artifacts(run_id, checkpoint_by_time_dir),
        history_records=load_history_records(log_run_dir),
    )


def build_agent(config, env, seed: int):
    devices = jax.local_devices()
    if not devices:
        raise RuntimeError("No local JAX devices available.")
    sharding = jax.sharding.PositionalSharding(devices)

    sample_obs = env.observation_space.sample()
    sample_action = env.action_space.sample()

    if (
        config.setup_mode == "single-arm-fixed-gripper"
        or config.setup_mode == "dual-arm-fixed-gripper"
    ):
        agent = make_sac_pixel_agent(
            seed=seed,
            sample_obs=sample_obs,
            sample_action=sample_action,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
    elif config.setup_mode == "single-arm-learned-gripper":
        agent = make_sac_pixel_agent_hybrid_single_arm(
            seed=seed,
            sample_obs=sample_obs,
            sample_action=sample_action,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
    elif config.setup_mode == "dual-arm-learned-gripper":
        agent = make_sac_pixel_agent_hybrid_dual_arm(
            seed=seed,
            sample_obs=sample_obs,
            sample_action=sample_action,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    return jax.device_put(jax.tree.map(jnp.array, agent), sharding.replicate())


def restore_named_checkpoint(checkpoint_path: Path, target):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        return checkpoints.restore_checkpoint(str(checkpoint_path), target)
    except Exception:
        step = checkpoint_path.name.removeprefix("checkpoint_")
        return checkpoints.restore_checkpoint(str(checkpoint_path.parent), target, step=step)


def select_eval_targets(
    summary: RunSummary,
    requested_steps: set[int],
    all_step_checkpoints: bool,
    latest_n: int,
) -> list[CheckpointArtifact]:
    if not summary.step_artifacts:
        return []

    if requested_steps:
        return [
            artifact
            for artifact in summary.step_artifacts
            if artifact.step is not None and artifact.step in requested_steps
        ]

    if all_step_checkpoints:
        return list(summary.step_artifacts)

    if latest_n <= 0:
        return []

    return summary.step_artifacts[-latest_n:]


def evaluate_checkpoint(
    *,
    agent,
    artifact: CheckpointArtifact,
    env,
    sampling_rng,
    num_episodes: int,
    argmax: bool,
    inter_episode_pause_sec: float,
) -> tuple[EvaluationResult, jax.Array]:
    ckpt = restore_named_checkpoint(artifact.path, agent.state)
    agent = agent.replace(state=ckpt)

    success_count = 0
    episode_rewards: list[float] = []
    episode_durations_sec: list[float] = []
    success_durations_sec: list[float] = []

    print_green(
        f"Evaluating run_id={artifact.run_id} checkpoint={artifact.name} "
        f"for {num_episodes} episode(s)"
    )

    for episode_idx in range(num_episodes):
        obs, _ = env.reset()
        done = False
        start_time = time.time()
        final_reward = 0.0

        while not done:
            sampling_rng, key = jax.random.split(sampling_rng)
            actions = agent.sample_actions(
                observations=jax.device_put(obs),
                argmax=argmax,
                seed=key,
            )
            actions = np.asarray(jax.device_get(actions))

            next_obs, reward, terminated, truncated, info = env.step(actions)
            obs = next_obs
            final_reward = float(reward)
            done = bool(terminated or truncated)

        episode_end_time = time.time()
        duration_sec = episode_end_time - start_time
        episode_rewards.append(final_reward)
        episode_durations_sec.append(duration_sec)

        if final_reward > 0:
            success_count += 1
            success_durations_sec.append(duration_sec)

        print(
            f"[{artifact.run_id}::{artifact.name}] "
            f"episode {episode_idx + 1}/{num_episodes} "
            f"reward={final_reward:.4f} duration={duration_sec:.2f}s"
        )

        sleep_until_next_episode_window(
            episode_end_time,
            inter_episode_pause_sec,
            label="next evaluation episode",
        )

    success_rate = success_count / num_episodes if num_episodes > 0 else 0.0
    average_success_time_sec = (
        float(np.mean(success_durations_sec)) if success_durations_sec else None
    )
    average_episode_time_sec = (
        float(np.mean(episode_durations_sec)) if episode_durations_sec else 0.0
    )

    result = EvaluationResult(
        checkpoint_name=artifact.name,
        num_episodes=num_episodes,
        success_count=success_count,
        success_rate=success_rate,
        average_success_time_sec=average_success_time_sec,
        average_episode_time_sec=average_episode_time_sec,
        episode_rewards=episode_rewards,
        episode_durations_sec=episode_durations_sec,
    )
    return result, sampling_rng


def default_report_path(
    *,
    exp_name: str,
    logs_root: Path,
    run_ids: list[str],
) -> Path:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if len(run_ids) == 1:
        return logs_root / run_ids[0] / "eval_reports" / f"{exp_name}_eval_{timestamp}.md"
    return logs_root / "checkpoint_reports" / f"{exp_name}_eval_{timestamp}.md"


def default_empty_report_path(*, exp_name: str, logs_root: Path) -> Path:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return logs_root / "checkpoint_reports" / f"{exp_name}_eval_{timestamp}.md"


def build_eval_records(
    *,
    exp_name: str,
    summary: RunSummary,
    report_path: Path,
    evaluated_at: str,
) -> list[EvaluationRecord]:
    if not summary.eval_results:
        return []

    artifact_by_name = {
        artifact.name: artifact for artifact in summary.step_artifacts + summary.time_artifacts
    }
    records: list[EvaluationRecord] = []
    for checkpoint_name in sorted(summary.eval_results):
        result = summary.eval_results[checkpoint_name]
        artifact = artifact_by_name[checkpoint_name]
        records.append(
            EvaluationRecord(
                exp_name=exp_name,
                run_id=summary.run_id,
                checkpoint_name=artifact.name,
                checkpoint_path=str(artifact.path),
                checkpoint_kind=artifact.kind,
                step=artifact.step,
                elapsed_minutes=artifact.elapsed_minutes,
                evaluated_at=evaluated_at,
                num_episodes=result.num_episodes,
                success_count=result.success_count,
                success_rate=result.success_rate,
                average_success_time_sec=result.average_success_time_sec,
                average_episode_time_sec=result.average_episode_time_sec,
                report_path=str(report_path),
                episode_rewards=list(result.episode_rewards),
                episode_durations_sec=list(result.episode_durations_sec),
            )
        )
    return records


def render_session_table(lines: list[str], records: list[EvaluationRecord], task_root: Path) -> None:
    if not records:
        lines.append("No checkpoints were evaluated in this invocation.")
        lines.append("")
        return

    lines.append(
        "| Step | Checkpoint | Episodes | Successes | Success Rate | "
        "Avg Success Time (s) | Avg Episode Time (s) | Path |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for record in records:
        lines.append(
            "| "
            f"{record.step if record.step is not None else '-'} | "
            f"`{record.checkpoint_name}` | "
            f"{record.num_episodes} | "
            f"{record.success_count} | "
            f"{format_metric(record.success_rate)} | "
            f"{format_metric(record.average_success_time_sec, digits=2)} | "
            f"{format_metric(record.average_episode_time_sec, digits=2)} | "
            f"`{relative_path(Path(record.checkpoint_path), task_root)}` |"
        )
    lines.append("")


def render_step_table(
    *,
    lines: list[str],
    summary: RunSummary,
    task_root: Path,
    latest_records: dict[str, EvaluationRecord],
) -> None:
    if not summary.step_artifacts:
        lines.append("No `by_step` checkpoints found.")
        lines.append("")
        return

    lines.append(
        "| Step | Checkpoint | Modified | Latest Success Rate | Latest Episodes | "
        "Latest Evaluated At | Latest Report | Path |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for artifact in summary.step_artifacts:
        record = latest_records.get(artifact.name)
        latest_report = (
            f"`{relative_path(Path(record.report_path), task_root)}`"
            if record and record.report_path
            else "-"
        )
        lines.append(
            "| "
            f"{artifact.step} | "
            f"`{artifact.name}` | "
            f"{format_wall_time(artifact.modified_at)} | "
            f"{format_metric(record.success_rate if record else None)} | "
            f"{record.num_episodes if record else '-'} | "
            f"{record.evaluated_at if record else '-'} | "
            f"{latest_report} | "
            f"`{relative_path(artifact.path, task_root)}` |"
        )
    lines.append("")


def render_time_table(
    *,
    lines: list[str],
    summary: RunSummary,
    task_root: Path,
) -> None:
    if not summary.time_artifacts:
        lines.append("No `by_time` checkpoints found.")
        lines.append("")
        return

    lines.append("| Elapsed Minutes | Checkpoint | Modified | Path |")
    lines.append("| --- | --- | --- | --- |")
    for artifact in summary.time_artifacts:
        lines.append(
            "| "
            f"{artifact.elapsed_minutes} | "
            f"`{artifact.name}` | "
            f"{format_wall_time(artifact.modified_at)} | "
            f"`{relative_path(artifact.path, task_root)}` |"
        )
    lines.append("")


def write_markdown_report(
    *,
    report_path: Path,
    exp_name: str,
    task_root: Path,
    checkpoints_root: Path,
    logs_root: Path,
    summaries: list[RunSummary],
    pending_records_by_run: dict[str, list[EvaluationRecord]],
    eval_n_trajs: int,
) -> None:
    lines: list[str] = []
    lines.append(f"# Checkpoint Report: `{exp_name}`")
    lines.append("")
    lines.append(f"- Generated at: `{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- Task root: `{task_root}`")
    lines.append(f"- Checkpoints root: `{checkpoints_root}`")
    lines.append(f"- Logs root: `{logs_root}`")
    lines.append(f"- Runs covered: `{', '.join(summary.run_id for summary in summaries)}`")
    if eval_n_trajs > 0:
        lines.append(f"- Evaluation episodes per selected checkpoint: `{eval_n_trajs}`")
    else:
        lines.append("- Evaluation episodes per selected checkpoint: `0` (summary only)")
    lines.append("")

    for summary in summaries:
        pending_records = pending_records_by_run.get(summary.run_id, [])
        latest_records = latest_history_by_checkpoint(summary.history_records + pending_records)

        lines.append(f"## Run `{summary.run_id}`")
        lines.append("")
        lines.append(f"- Active run id: `{'yes' if summary.active_run else 'no'}`")
        lines.append(f"- Checkpoint dir: `{relative_path(summary.checkpoint_run_dir, task_root)}`")
        lines.append(f"- Log dir: `{relative_path(summary.log_run_dir, task_root)}`")
        lines.append(f"- by_step checkpoint count: `{len(summary.step_artifacts)}`")
        lines.append(f"- by_time checkpoint count: `{len(summary.time_artifacts)}`")

        latest_step = summary.step_artifacts[-1].step if summary.step_artifacts else None
        latest_time = (
            summary.time_artifacts[-1].elapsed_minutes if summary.time_artifacts else None
        )
        lines.append(f"- Latest by_step checkpoint: `{latest_step if latest_step is not None else '-'}`")
        lines.append(
            f"- Latest by_time checkpoint (minutes): `{latest_time if latest_time is not None else '-'}`"
        )
        lines.append(f"- Recorded evaluation count: `{len(summary.history_records) + len(pending_records)}`")

        if summary.run_meta:
            lines.append(f"- run_meta.json: `{json.dumps(summary.run_meta, sort_keys=True)}`")
        else:
            lines.append("- run_meta.json: `missing`")

        if summary.selected_eval_targets:
            lines.append(
                "- Selected evaluation targets: "
                + ", ".join(f"`{name}`" for name in summary.selected_eval_targets)
            )
        else:
            lines.append("- Selected evaluation targets: `none`")
        lines.append("")

        lines.append("### This Session")
        lines.append("")
        render_session_table(lines, pending_records, task_root)

        lines.append("### by_step")
        lines.append("")
        render_step_table(
            lines=lines,
            summary=summary,
            task_root=task_root,
            latest_records=latest_records,
        )

        lines.append("### by_time")
        lines.append("")
        render_time_table(lines=lines, summary=summary, task_root=task_root)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_empty_report(
    *,
    report_path: Path,
    exp_name: str,
    task_root: Path,
    checkpoints_root: Path,
    logs_root: Path,
    eval_n_trajs: int,
) -> None:
    lines = [
        f"# Checkpoint Report: `{exp_name}`",
        "",
        f"- Generated at: `{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- Task root: `{task_root}`",
        f"- Checkpoints root: `{checkpoints_root}`",
        f"- Logs root: `{logs_root}`",
        f"- Requested evaluation episodes: `{eval_n_trajs}`",
        "",
        "No checkpoint runs were found for this task.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_history_markdown(
    *,
    history_md: Path,
    exp_name: str,
    task_root: Path,
    summary: RunSummary,
    records: list[EvaluationRecord],
) -> None:
    lines: list[str] = []
    lines.append(f"# Evaluation History: `{exp_name}` / `{summary.run_id}`")
    lines.append("")
    lines.append(f"- Generated at: `{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- Task root: `{task_root}`")
    lines.append(f"- Checkpoint dir: `{relative_path(summary.checkpoint_run_dir, task_root)}`")
    lines.append(f"- Log dir: `{relative_path(summary.log_run_dir, task_root)}`")
    lines.append(f"- Total evaluation records: `{len(records)}`")
    lines.append("")

    if not records:
        lines.append("No evaluation history recorded yet.")
        lines.append("")
        history_md.parent.mkdir(parents=True, exist_ok=True)
        history_md.write_text("\n".join(lines), encoding="utf-8")
        return

    latest_records = latest_history_by_checkpoint(records)

    lines.append("## Latest by Checkpoint")
    lines.append("")
    lines.append(
        "| Step | Checkpoint | Success Rate | Episodes | Evaluated At | "
        "Report | Checkpoint Path |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for checkpoint_name in sorted(latest_records):
        record = latest_records[checkpoint_name]
        lines.append(
            "| "
            f"{record.step if record.step is not None else '-'} | "
            f"`{record.checkpoint_name}` | "
            f"{format_metric(record.success_rate)} | "
            f"{record.num_episodes} | "
            f"{record.evaluated_at} | "
            f"`{relative_path(Path(record.report_path), task_root)}` | "
            f"`{relative_path(Path(record.checkpoint_path), task_root)}` |"
        )
    lines.append("")

    lines.append("## All Sessions")
    lines.append("")
    lines.append(
        "| Evaluated At | Step | Checkpoint | Successes | Episodes | Success Rate | "
        "Avg Success Time (s) | Report |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for record in sorted(
        records, key=lambda item: (item.evaluated_at, item.checkpoint_name), reverse=True
    ):
        lines.append(
            "| "
            f"{record.evaluated_at} | "
            f"{record.step if record.step is not None else '-'} | "
            f"`{record.checkpoint_name}` | "
            f"{record.success_count} | "
            f"{record.num_episodes} | "
            f"{format_metric(record.success_rate)} | "
            f"{format_metric(record.average_success_time_sec, digits=2)} | "
            f"`{relative_path(Path(record.report_path), task_root)}` |"
        )
    lines.append("")

    history_md.parent.mkdir(parents=True, exist_ok=True)
    history_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def persist_history(
    *,
    exp_name: str,
    task_root: Path,
    summaries: list[RunSummary],
    pending_records_by_run: dict[str, list[EvaluationRecord]],
) -> None:
    for summary in summaries:
        new_records = pending_records_by_run.get(summary.run_id, [])
        if not new_records:
            continue

        merged_records = summary.history_records + new_records
        write_history_records(summary.log_run_dir, merged_records)
        write_history_markdown(
            history_md=history_md_path(summary.log_run_dir),
            exp_name=exp_name,
            task_root=task_root,
            summary=summary,
            records=merged_records,
        )
        summary.history_records = merged_records


def main() -> None:
    args = parse_args()

    if args.exp_name not in CONFIG_MAPPING:
        raise SystemExit(f"Experiment folder not found: {args.exp_name}")
    if args.eval_n_trajs < 0:
        raise SystemExit("--eval-n-trajs must be non-negative.")
    if args.latest_n < 0:
        raise SystemExit("--latest-n must be non-negative.")

    config = CONFIG_MAPPING[args.exp_name]()
    task_root = config.task_root()
    checkpoints_root = config.checkpoints_root()
    logs_root = config.logs_root()
    active_run_id = read_active_run_id(task_root)

    run_ids = resolve_run_ids(args, task_root, checkpoints_root)
    if args.report_path is not None:
        report_path = args.report_path
    elif run_ids:
        report_path = default_report_path(
            exp_name=args.exp_name,
            logs_root=logs_root,
            run_ids=run_ids,
        )
    else:
        report_path = default_empty_report_path(
            exp_name=args.exp_name,
            logs_root=logs_root,
        )

    if not run_ids:
        write_empty_report(
            report_path=report_path,
            exp_name=args.exp_name,
            task_root=task_root,
            checkpoints_root=checkpoints_root,
            logs_root=logs_root,
            eval_n_trajs=args.eval_n_trajs,
        )
        print_green(f"wrote markdown report to {report_path}")
        print(f"No checkpoint runs found under {checkpoints_root}")
        return

    summaries = [
        build_run_summary(run_id, checkpoints_root, logs_root, active_run_id)
        for run_id in run_ids
    ]

    requested_steps = flatten_checkpoint_steps(args.checkpoint_steps)

    if args.eval_n_trajs > 0:
        inter_episode_pause_sec = resolve_inter_episode_pause_sec(
            config, args.inter_episode_pause_sec
        )
        print_green(f"resolved inter_episode_pause_sec: {inter_episode_pause_sec:.2f}")
        print_green(f"task_root: {task_root}")
        print_green(f"checkpoints_root: {checkpoints_root}")

        env = config.get_environment(
            fake_env=False,
            save_video=args.save_video,
            classifier=config.uses_classifier_reward(),
        )
        env = RecordEpisodeStatistics(env)
        agent = build_agent(config, env, args.seed)
        rng = jax.random.PRNGKey(args.seed)
        rng, sampling_rng = jax.random.split(rng)

        try:
            for summary in summaries:
                targets = select_eval_targets(
                    summary,
                    requested_steps=requested_steps,
                    all_step_checkpoints=args.all_step_checkpoints,
                    latest_n=args.latest_n,
                )
                summary.selected_eval_targets = [artifact.name for artifact in targets]

                if requested_steps and not targets:
                    print(
                        f"Warning: run_id={summary.run_id} has no requested by_step checkpoints "
                        f"matching {sorted(requested_steps)}"
                    )

                for artifact in targets:
                    result, sampling_rng = evaluate_checkpoint(
                        agent=agent,
                        artifact=artifact,
                        env=env,
                        sampling_rng=sampling_rng,
                        num_episodes=args.eval_n_trajs,
                        argmax=args.argmax,
                        inter_episode_pause_sec=inter_episode_pause_sec,
                    )
                    summary.eval_results[artifact.name] = result
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()

    evaluated_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pending_records_by_run = {
        summary.run_id: build_eval_records(
            exp_name=args.exp_name,
            summary=summary,
            report_path=report_path,
            evaluated_at=evaluated_at,
        )
        for summary in summaries
    }

    write_markdown_report(
        report_path=report_path,
        exp_name=args.exp_name,
        task_root=task_root,
        checkpoints_root=checkpoints_root,
        logs_root=logs_root,
        summaries=summaries,
        pending_records_by_run=pending_records_by_run,
        eval_n_trajs=args.eval_n_trajs,
    )
    persist_history(
        exp_name=args.exp_name,
        task_root=task_root,
        summaries=summaries,
        pending_records_by_run=pending_records_by_run,
    )

    print_green(f"wrote markdown report to {report_path}")
    for summary in summaries:
        print_green(
            f"run_id={summary.run_id} by_step={len(summary.step_artifacts)} "
            f"by_time={len(summary.time_artifacts)} evaluated={len(summary.eval_results)}"
        )
        if pending_records_by_run.get(summary.run_id):
            print_green(
                "updated evaluation history at "
                f"{history_md_path(summary.log_run_dir)}"
            )


if __name__ == "__main__":
    main()
