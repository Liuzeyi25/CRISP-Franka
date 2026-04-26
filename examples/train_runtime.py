import copy
import datetime
import json
import pickle as pkl
import queue
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
from natsort import natsorted

from serl_launcher.utils.flax_checkpoints import checkpoints

SNAPSHOT_METADATA_KEY = "transition_metadata"

STEP_TRANSITIONS_RE = re.compile(r"^transitions_step_(\d{7})\.pkl$")
TIME_TRANSITIONS_RE = re.compile(r"^transitions_time_(\d{8})_(\d{4})\.pkl$")
STEP_CHECKPOINT_RE = re.compile(r"^checkpoint_(\d{7})$")
TIME_CHECKPOINT_RE = re.compile(r"^checkpoint_(\d{8})_(\d{4})$")


@dataclass(frozen=True)
class RunPaths:
    exp_name: str
    run_id: str
    run_date: str
    task_root: Path
    offline_demo_dir: Path
    online_rollout_run_dir: Path
    buffer_by_step_dir: Path
    buffer_by_time_dir: Path
    demo_buffer_by_step_dir: Path
    demo_buffer_by_time_dir: Path
    checkpoint_run_dir: Path
    checkpoint_by_step_dir: Path
    checkpoint_by_time_dir: Path
    log_run_dir: Path
    wandb_run_dir: Path


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def resolve_run_id(explicit_run_id: str | None, checkpoint_path: str | None) -> str:
    if explicit_run_id:
        return explicit_run_id
    if checkpoint_path:
        legacy_name = Path(checkpoint_path).name
        if legacy_name:
            return legacy_name
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_inter_episode_pause_sec(flag_value: float, config) -> float:
    if flag_value >= 0.0:
        return float(flag_value)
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


def resolve_run_date_from_id(run_id: str) -> str:
    match = re.match(r"^(\d{8})", run_id)
    if match:
        return match.group(1)
    return datetime.datetime.now().strftime("%Y%m%d")


def load_or_create_run_meta(log_run_dir: Path, exp_name: str, run_id: str) -> dict:
    log_run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = log_run_dir / "run_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            run_date = str(meta.get("run_date", "")).strip()
            if re.fullmatch(r"\d{8}", run_date):
                return meta
        except Exception:
            pass

    meta = {
        "exp_name": exp_name,
        "run_id": run_id,
        "run_date": resolve_run_date_from_id(run_id),
        "created_at": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_run_paths(exp_name: str, config, run_id: str) -> RunPaths:
    task_root = config.task_root()
    offline_demo_dir = config.offline_demo_root()
    online_rollout_run_dir = config.online_rollouts_root() / run_id
    checkpoint_run_dir = config.checkpoints_root() / run_id
    log_run_dir = config.logs_root() / run_id
    wandb_run_dir = config.wandb_root() / run_id
    meta = load_or_create_run_meta(log_run_dir, exp_name, run_id)

    resolved_paths = RunPaths(
        exp_name=exp_name,
        run_id=run_id,
        run_date=meta["run_date"],
        task_root=task_root,
        offline_demo_dir=offline_demo_dir,
        online_rollout_run_dir=online_rollout_run_dir,
        buffer_by_step_dir=online_rollout_run_dir / "buffer" / "by_step",
        buffer_by_time_dir=online_rollout_run_dir / "buffer" / "by_time",
        demo_buffer_by_step_dir=online_rollout_run_dir / "demo_buffer" / "by_step",
        demo_buffer_by_time_dir=online_rollout_run_dir / "demo_buffer" / "by_time",
        checkpoint_run_dir=checkpoint_run_dir,
        checkpoint_by_step_dir=checkpoint_run_dir / "by_step",
        checkpoint_by_time_dir=checkpoint_run_dir / "by_time",
        log_run_dir=log_run_dir,
        wandb_run_dir=wandb_run_dir,
    )
    for directory in [
        resolved_paths.task_root,
        resolved_paths.offline_demo_dir,
        resolved_paths.online_rollout_run_dir,
        resolved_paths.buffer_by_step_dir,
        resolved_paths.buffer_by_time_dir,
        resolved_paths.demo_buffer_by_step_dir,
        resolved_paths.demo_buffer_by_time_dir,
        resolved_paths.checkpoint_run_dir,
        resolved_paths.checkpoint_by_step_dir,
        resolved_paths.checkpoint_by_time_dir,
        resolved_paths.log_run_dir,
        resolved_paths.wandb_run_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    return resolved_paths


def list_artifacts(directory: Path, pattern: str) -> list[Path]:
    if not directory.exists():
        return []
    return list(natsorted(list(directory.glob(pattern)), key=lambda path: path.name))


def latest_artifact(directory: Path, pattern: str) -> Path | None:
    artifacts = list_artifacts(directory, pattern)
    return artifacts[-1] if artifacts else None


def parse_step_transition(path: Path) -> int:
    match = STEP_TRANSITIONS_RE.match(path.name)
    return int(match.group(1)) if match else -1


def parse_time_transition(path: Path) -> int:
    match = TIME_TRANSITIONS_RE.match(path.name)
    return int(match.group(2)) if match else 0


def parse_step_checkpoint(path: Path) -> int:
    match = STEP_CHECKPOINT_RE.match(path.name)
    return int(match.group(1)) if match else -1


def parse_time_checkpoint(path: Path) -> int:
    match = TIME_CHECKPOINT_RE.match(path.name)
    return int(match.group(2)) if match else 0


def latest_transition_step(directory: Path) -> int:
    latest_path = latest_artifact(directory, "transitions_step_*.pkl")
    return parse_step_transition(latest_path) if latest_path is not None else -1


def latest_time_transition_minutes(directory: Path) -> int:
    latest_path = latest_artifact(directory, "transitions_time_*.pkl")
    return parse_time_transition(latest_path) if latest_path is not None else 0


def latest_checkpoint_step(directory: Path) -> int:
    latest_path = latest_artifact(directory, "checkpoint_*")
    return parse_step_checkpoint(latest_path) if latest_path is not None else -1


def latest_time_checkpoint_minutes(directory: Path) -> int:
    latest_path = latest_artifact(directory, "checkpoint_*")
    return parse_time_checkpoint(latest_path) if latest_path is not None else 0


def resolve_shared_run_time_offset_minutes(run_paths: RunPaths) -> int:
    return max(
        latest_time_transition_minutes(run_paths.buffer_by_time_dir),
        latest_time_transition_minutes(run_paths.demo_buffer_by_time_dir),
        latest_time_checkpoint_minutes(run_paths.checkpoint_by_time_dir),
    )


def format_step_label(step: int) -> str:
    return f"{step:07d}"


def format_elapsed_minutes_label(elapsed_minutes: int) -> str:
    return f"{elapsed_minutes:04d}"


def current_elapsed_bucket_minutes(run_start_time: float, interval_minutes: int) -> int:
    if interval_minutes <= 0:
        return 0
    elapsed_seconds = max(0.0, time.time() - run_start_time)
    bucket_index = int(elapsed_seconds // (interval_minutes * 60))
    return bucket_index * interval_minutes


def save_pickle(data, path: Path) -> bool:
    if not data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pkl.dump(data, f)
    return True


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def prune_named_artifacts(directory: Path, pattern: str, keep: int) -> None:
    if keep <= 0:
        return
    artifacts = [
        path
        for path in list_artifacts(directory, pattern)
        if path.name.startswith("checkpoint_")
    ]
    for stale_path in artifacts[:-keep]:
        remove_path(stale_path)


def save_named_checkpoint(
    target,
    checkpoint_dir: Path,
    checkpoint_name: str,
    keep: int = 100,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = checkpoint_dir / ".tmp_saves"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(
        checkpoints.save_checkpoint(
            str(tmp_dir),
            target,
            step=int(time.time() * 1_000_000),
            prefix="tmp_checkpoint_",
            keep=1,
            overwrite=True,
        )
    )
    final_path = checkpoint_dir / checkpoint_name
    if final_path.exists():
        remove_path(final_path)
    shutil.move(str(tmp_path), str(final_path))
    prune_named_artifacts(checkpoint_dir, "checkpoint_*", keep=keep)
    return final_path


def restore_named_checkpoint(checkpoint_path: Path, target):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        return checkpoints.restore_checkpoint(str(checkpoint_path), target)
    except Exception:
        step = checkpoint_path.name.removeprefix("checkpoint_")
        return checkpoints.restore_checkpoint(
            str(checkpoint_path.parent), target, step=step
        )


def save_rollout_snapshots(
    transitions,
    demo_transitions,
    run_paths: RunPaths,
    step_label: int | None = None,
    time_label: int | None = None,
) -> None:
    if step_label is not None:
        step_filename = f"transitions_step_{format_step_label(step_label)}.pkl"
        save_pickle(transitions, run_paths.buffer_by_step_dir / step_filename)
        save_pickle(demo_transitions, run_paths.demo_buffer_by_step_dir / step_filename)
    if time_label is not None:
        time_filename = (
            f"transitions_time_{run_paths.run_date}_{format_elapsed_minutes_label(time_label)}.pkl"
        )
        save_pickle(transitions, run_paths.buffer_by_time_dir / time_filename)
        save_pickle(
            demo_transitions, run_paths.demo_buffer_by_time_dir / time_filename
        )


class AsyncRolloutSnapshotWriter:
    def __init__(self, run_paths: RunPaths):
        self.run_paths = run_paths
        self._queue = queue.Queue()
        self._error: Exception | None = None
        self._thread = threading.Thread(
            target=self._worker,
            name="async-rollout-snapshot-writer",
            daemon=True,
        )
        self._thread.start()

    def _worker(self):
        while True:
            task = self._queue.get()
            try:
                if task is None:
                    return
                save_rollout_snapshots(
                    task["transitions"],
                    task["demo_transitions"],
                    self.run_paths,
                    step_label=task.get("step_label"),
                    time_label=task.get("time_label"),
                )
            except Exception as exc:
                if self._error is None:
                    self._error = exc
            finally:
                self._queue.task_done()

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError("Async rollout snapshot writer failed.") from self._error

    def submit(
        self,
        transitions,
        demo_transitions,
        step_label: int | None = None,
        time_label: int | None = None,
    ) -> None:
        self.raise_if_failed()
        self._queue.put(
            {
                "transitions": transitions,
                "demo_transitions": demo_transitions,
                "step_label": step_label,
                "time_label": time_label,
            }
        )

    def flush(self) -> None:
        self._queue.join()
        self.raise_if_failed()

    def close(self) -> None:
        self.flush()
        self._queue.put(None)
        self._queue.join()
        self._thread.join()
        self.raise_if_failed()


def save_checkpoint_snapshots(
    agent_state,
    run_paths: RunPaths,
    step_label: int | None = None,
    time_label: int | None = None,
) -> None:
    if step_label is not None:
        save_named_checkpoint(
            agent_state,
            run_paths.checkpoint_by_step_dir,
            checkpoint_name=f"checkpoint_{format_step_label(step_label)}",
            keep=100,
        )
    if time_label is not None:
        save_named_checkpoint(
            agent_state,
            run_paths.checkpoint_by_time_dir,
            checkpoint_name=(
                f"checkpoint_{run_paths.run_date}_{format_elapsed_minutes_label(time_label)}"
            ),
            keep=100,
        )


def snapshot_transition_global_step(snapshot_transition: dict) -> int:
    metadata = snapshot_transition.get(SNAPSHOT_METADATA_KEY)
    if not isinstance(metadata, dict):
        return -1
    return int(metadata.get("global_step", -1))


def pop_snapshot_chunk_through_step(
    snapshot_transitions: list[dict], max_step: int
) -> tuple[list[dict], list[dict]]:
    split_idx = 0
    while split_idx < len(snapshot_transitions):
        if snapshot_transition_global_step(snapshot_transitions[split_idx]) > max_step:
            break
        split_idx += 1
    return snapshot_transitions[:split_idx], snapshot_transitions[split_idx:]


def flush_ready_rollout_snapshots(
    pending_flush_events: list[dict],
    transitions: list[dict],
    demo_transitions: list[dict],
    snapshot_writer: AsyncRolloutSnapshotWriter,
    run_paths: RunPaths,
) -> tuple[list[dict], list[dict]]:
    while pending_flush_events and transitions:
        event = pending_flush_events[0]
        max_ready_step = snapshot_transition_global_step(transitions[-1])
        if max_ready_step < int(event["max_step"]):
            break

        chunk, transitions = pop_snapshot_chunk_through_step(
            transitions, int(event["max_step"])
        )
        demo_chunk, demo_transitions = pop_snapshot_chunk_through_step(
            demo_transitions, int(event["max_step"])
        )
        snapshot_writer.submit(
            chunk,
            demo_chunk,
            step_label=event.get("step_label"),
            time_label=event.get("time_label"),
        )
        pending_flush_events.pop(0)

    return transitions, demo_transitions


class RolloutSnapshotManager:
    def __init__(
        self,
        run_paths: RunPaths,
        step_interval: int,
        minute_interval: int,
        run_start_time: float | None = None,
    ):
        self.run_paths = run_paths
        self.step_interval = int(step_interval)
        self.minute_interval = int(minute_interval)
        self.start_step = max(latest_transition_step(run_paths.buffer_by_step_dir) + 1, 0)
        self.last_time_bucket = max(
            latest_time_transition_minutes(run_paths.buffer_by_time_dir),
            latest_time_transition_minutes(run_paths.demo_buffer_by_time_dir),
        )
        if run_start_time is None:
            offset_minutes = resolve_shared_run_time_offset_minutes(run_paths)
            run_start_time = time.time() - offset_minutes * 60.0
        self.run_start_time = float(run_start_time)
        self.pending_flush_events: list[dict] = []
        self.writer = AsyncRolloutSnapshotWriter(run_paths)

    def raise_if_failed(self) -> None:
        self.writer.raise_if_failed()

    def maybe_schedule(self, step: int) -> None:
        step_flush_label = None
        if (
            step > 0
            and self.step_interval > 0
            and step % self.step_interval == 0
        ):
            step_flush_label = int(step)

        time_flush_label = None
        if self.minute_interval > 0:
            current_bucket = current_elapsed_bucket_minutes(
                self.run_start_time, self.minute_interval
            )
            if current_bucket > self.last_time_bucket:
                time_flush_label = current_bucket
                self.last_time_bucket = current_bucket

        if step_flush_label is not None or time_flush_label is not None:
            self.pending_flush_events.append(
                {
                    "max_step": int(step),
                    "step_label": step_flush_label,
                    "time_label": time_flush_label,
                }
            )

    def flush_ready(
        self,
        transitions: list[dict],
        demo_transitions: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        if not self.pending_flush_events or (not transitions and not demo_transitions):
            return transitions, demo_transitions
        return flush_ready_rollout_snapshots(
            self.pending_flush_events,
            transitions,
            demo_transitions,
            self.writer,
            self.run_paths,
        )

    def finalize(
        self,
        transitions: list[dict],
        demo_transitions: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        final_time_label = None
        if self.minute_interval > 0:
            current_bucket = current_elapsed_bucket_minutes(
                self.run_start_time, self.minute_interval
            )
            if current_bucket > self.last_time_bucket:
                final_time_label = current_bucket

        final_saved_step = -1
        if transitions:
            final_saved_step = max(
                final_saved_step, snapshot_transition_global_step(transitions[-1])
            )
        if demo_transitions:
            final_saved_step = max(
                final_saved_step,
                snapshot_transition_global_step(demo_transitions[-1]),
            )

        if final_saved_step >= 0 and (transitions or demo_transitions):
            self.pending_flush_events.append(
                {
                    "max_step": int(final_saved_step),
                    "step_label": int(final_saved_step),
                    "time_label": final_time_label,
                }
            )
            transitions, demo_transitions = self.flush_ready(
                transitions, demo_transitions
            )
        return transitions, demo_transitions

    def close(self) -> None:
        self.writer.close()


class CheckpointSnapshotManager:
    def __init__(
        self,
        run_paths: RunPaths,
        step_interval: int,
        minute_interval: int,
        run_start_time: float | None = None,
    ):
        self.run_paths = run_paths
        self.step_interval = int(step_interval)
        self.minute_interval = int(minute_interval)
        self.last_saved_step = latest_checkpoint_step(run_paths.checkpoint_by_step_dir)
        self.start_step = self.last_saved_step + 1 if self.last_saved_step >= 0 else 0
        self.last_time_bucket = latest_time_checkpoint_minutes(
            run_paths.checkpoint_by_time_dir
        )
        if run_start_time is None:
            offset_minutes = resolve_shared_run_time_offset_minutes(run_paths)
            run_start_time = time.time() - offset_minutes * 60.0
        self.run_start_time = float(run_start_time)

    def maybe_save(self, agent_state, step: int) -> None:
        step_checkpoint_label = None
        if (
            step > 0
            and self.step_interval > 0
            and step % self.step_interval == 0
        ):
            step_checkpoint_label = int(step)

        time_checkpoint_label = None
        if self.minute_interval > 0:
            current_bucket = current_elapsed_bucket_minutes(
                self.run_start_time, self.minute_interval
            )
            if current_bucket > self.last_time_bucket:
                time_checkpoint_label = current_bucket
                self.last_time_bucket = current_bucket

        if step_checkpoint_label is not None or time_checkpoint_label is not None:
            save_checkpoint_snapshots(
                agent_state,
                self.run_paths,
                step_label=step_checkpoint_label,
                time_label=time_checkpoint_label,
            )
            if step_checkpoint_label is not None:
                self.last_saved_step = step_checkpoint_label

    def finalize(self, agent_state, last_completed_step: int) -> None:
        final_time_label = None
        if self.minute_interval > 0:
            current_bucket = current_elapsed_bucket_minutes(
                self.run_start_time, self.minute_interval
            )
            if current_bucket > self.last_time_bucket:
                final_time_label = current_bucket

        final_step_label = None
        if (
            last_completed_step >= self.start_step
            and last_completed_step != self.last_saved_step
        ):
            final_step_label = int(last_completed_step)

        if final_step_label is not None or final_time_label is not None:
            save_checkpoint_snapshots(
                agent_state,
                self.run_paths,
                step_label=final_step_label,
                time_label=final_time_label,
            )


class PolicyInferenceWorker:
    def __init__(self, agent, sampling_rng):
        self._agent = agent
        self._sampling_rng = sampling_rng
        self._agent_lock = threading.Lock()
        self._obs_condition = threading.Condition()
        self._pending_obs = None
        self._latest_action = None
        self._latest_action_step = (-1, -1)
        self._error: Exception | None = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._worker,
            name="policy-inference-worker",
            daemon=True,
        )
        self._thread.start()

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError("Policy inference worker failed.") from self._error

    def update_params(self, params):
        with self._agent_lock:
            self._agent = self._agent.replace(
                state=self._agent.state.replace(params=params)
            )

    def submit_observation(self, obs, episode_id: int, step: int) -> None:
        obs_copy = copy.deepcopy(obs)
        with self._obs_condition:
            self._pending_obs = {
                "obs": obs_copy,
                "episode_id": int(episode_id),
                "step": int(step),
            }
            self._obs_condition.notify_all()

    def latest_action(self, episode_id: int):
        with self._obs_condition:
            if self._latest_action is None:
                return None
            if self._latest_action_step[0] != int(episode_id):
                return None
            return np.asarray(self._latest_action, dtype=np.float32)

    def close(self) -> None:
        self._stop_event.set()
        with self._obs_condition:
            self._obs_condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.raise_if_failed()

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            with self._obs_condition:
                while self._pending_obs is None and not self._stop_event.is_set():
                    self._obs_condition.wait(timeout=0.1)
                if self._stop_event.is_set():
                    return
                item = self._pending_obs
                self._pending_obs = None

            try:
                with self._agent_lock:
                    agent = self._agent
                self._sampling_rng, key = jax.random.split(self._sampling_rng)
                action = agent.sample_actions(
                    observations=jax.device_put(item["obs"]),
                    seed=key,
                    argmax=False,
                )
                action = np.asarray(jax.device_get(action), dtype=np.float32)
                with self._obs_condition:
                    episode_step = (item["episode_id"], item["step"])
                    if episode_step >= self._latest_action_step:
                        self._latest_action = action
                        self._latest_action_step = episode_step
                    self._obs_condition.notify_all()
            except Exception as exc:
                if self._error is None:
                    self._error = exc
                return


class ActorIOWorker:
    def __init__(
        self,
        client,
        update_interval_s: float,
        poll_interval_s: float,
        env_stats_queue_size: int,
    ):
        self.client = client
        self.update_interval_s = float(update_interval_s)
        self.poll_interval_s = float(poll_interval_s)
        self._env_stats_queue = queue.Queue(maxsize=max(1, int(env_stats_queue_size)))
        self._latest_timer_stats = None
        self._stats_lock = threading.Lock()
        self._force_update = threading.Event()
        self._stop_event = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(
            target=self._worker,
            name="actor-io-worker",
            daemon=True,
        )
        self._thread.start()

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError("Actor I/O worker failed.") from self._error

    def submit_environment_stats(self, stats: dict) -> None:
        payload = copy.deepcopy(stats)
        try:
            self._env_stats_queue.put_nowait(payload)
        except queue.Full:
            try:
                self._env_stats_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._env_stats_queue.put_nowait(payload)
            except queue.Full:
                pass

    def submit_timer_stats(self, stats: dict) -> None:
        with self._stats_lock:
            self._latest_timer_stats = copy.deepcopy(stats)

    def request_update(self) -> None:
        self._force_update.set()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._flush_pending(include_update=True)
        self.client.stop()
        self.raise_if_failed()

    def _drain_env_stats(self):
        payloads = []
        while True:
            try:
                payloads.append(self._env_stats_queue.get_nowait())
            except queue.Empty:
                return payloads

    def _take_timer_stats(self):
        with self._stats_lock:
            payload = self._latest_timer_stats
            self._latest_timer_stats = None
        return payload

    def _flush_pending(self, include_update: bool) -> None:
        for payload in self._drain_env_stats():
            self.client.request("send-stats", payload)
        timer_payload = self._take_timer_stats()
        if timer_payload is not None:
            self.client.request("send-stats", timer_payload)
        if include_update:
            self._force_update.clear()
            self.client.update()

    def _worker(self) -> None:
        next_update_time = time.monotonic() + self.update_interval_s
        while not self._stop_event.is_set():
            try:
                self._flush_pending(include_update=False)
                now = time.monotonic()
                if self._force_update.is_set() or now >= next_update_time:
                    self._force_update.clear()
                    self.client.update()
                    next_update_time = time.monotonic() + self.update_interval_s
                self._stop_event.wait(self.poll_interval_s)
            except Exception as exc:
                if self._error is None:
                    self._error = exc
                return


class ActorControlBridge:
    def __init__(self, env):
        self.env = env
        self.keyboard_wrapper = None
        self.chunk_wrapper = None
        self.serl_obs_wrapper = None
        self.quat_wrapper = None
        self.relative_frame = None
        self.spacemouse_wrapper = None
        self.base_action_adapters = []
        self.base_env = None
        current = env
        seen_spacemouse = False
        while current is not None:
            wrapper_name = type(current).__name__
            if wrapper_name == "RecordEpisodeStatistics":
                raise ValueError(
                    "Actor env should not be wrapped with RecordEpisodeStatistics."
                )
            if wrapper_name == "KeyboardSuccessWrapper":
                self.keyboard_wrapper = current
            elif wrapper_name == "ChunkingWrapper":
                self.chunk_wrapper = current
            elif wrapper_name == "SERLObsWrapper":
                self.serl_obs_wrapper = current
            elif wrapper_name == "Quat2EulerWrapper":
                self.quat_wrapper = current
            elif wrapper_name == "RelativeFrame":
                self.relative_frame = current
            elif wrapper_name == "SpacemouseIntervention":
                self.spacemouse_wrapper = current
                seen_spacemouse = True
            elif seen_spacemouse:
                action_adapter = getattr(current, "action", None)
                if callable(action_adapter):
                    self.base_action_adapters.append(current)
            next_env = getattr(current, "env", None)
            if next_env is None:
                self.base_env = current
            current = next_env

        if self.base_env is None or self.spacemouse_wrapper is None:
            raise ValueError("Actor control bridge could not resolve the base env stack.")

        self.episode_return = 0.0
        self.episode_length = 0
        self.episode_start_time = time.perf_counter()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode_return = 0.0
        self.episode_length = 0
        self.episode_start_time = time.perf_counter()
        return obs, info

    def _postprocess_observation(self, raw_obs, info):
        obs = raw_obs
        if self.relative_frame is not None:
            obs, info = self.relative_frame.postprocess_step_result(obs, info)
        if self.quat_wrapper is not None:
            obs = self.quat_wrapper.observation(obs)
        if self.serl_obs_wrapper is not None:
            obs = self.serl_obs_wrapper.observation(obs)
        if self.chunk_wrapper is not None:
            from serl_launcher.wrappers.chunking import stack_obs

            self.chunk_wrapper.current_obs.append(obs)
            obs = stack_obs(self.chunk_wrapper.current_obs)
        return obs, info

    def step(self, policy_action):
        cycle_start_time = time.time()
        base_policy_action = np.asarray(policy_action, dtype=np.float32)
        if self.relative_frame is not None:
            base_policy_action = self.relative_frame.transform_action(base_policy_action)

        executed_action, manual_override_applied = self.spacemouse_wrapper.action(
            base_policy_action
        )
        executed_action = np.asarray(executed_action, dtype=np.float32)
        executed_base_action = executed_action
        for action_adapter in self.base_action_adapters:
            executed_base_action = np.asarray(
                action_adapter.action(executed_base_action),
                dtype=np.float32,
            )

        self.base_env.apply_action(executed_base_action)
        raw_obs, reward, done, truncated, info = self.base_env.finish_control_step(
            cycle_start_time
        )
        info = dict(info)
        info["executed_action"] = np.asarray(executed_action, dtype=np.float32)
        if manual_override_applied:
            info["intervene_action"] = np.asarray(executed_action, dtype=np.float32)
        info["left"] = bool(getattr(self.spacemouse_wrapper, "left", False))
        info["right"] = bool(getattr(self.spacemouse_wrapper, "right", False))

        obs, info = self._postprocess_observation(raw_obs, info)
        if self.keyboard_wrapper is not None:
            obs, reward, done, truncated, info = self.keyboard_wrapper.postprocess_step_result(
                obs,
                reward,
                done,
                truncated,
                info,
                start_time=cycle_start_time,
                apply_target_hz=False,
            )

        self.episode_return += float(reward)
        self.episode_length += 1
        if done or truncated:
            info["episode"] = {
                "r": float(self.episode_return),
                "l": int(self.episode_length),
                "t": round(time.perf_counter() - self.episode_start_time, 6),
            }
        return obs, reward, done, truncated, info
