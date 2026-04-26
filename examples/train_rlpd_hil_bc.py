#!/usr/bin/env python3
"""
train_rlpd_hil_bc.py  ——  franka 平台 HIL-SERL BC 训练脚本
================================================================
在 franka 版 train_rlpd.py 基础上，移植 A1X 平台的三个算法模块：

  Module 1 - Progress Model 次优片段识别
             (progress_model_path 为 None 时退化为向前 suboptimal_window 步的 fallback)
  Module 2 - 偏好感知 Q 值修正（alpha_weight · A_cf 下压 target Q）
  Module 3 - Pre-tanh MSE 行为克隆损失（bc_policy_loss_fn）

franka 基础设施保留项（不改动）：
  - PolicyInferenceWorker / ActorIOWorker / ActorControlBridge（多线程异步 actor）
  - CheckpointSnapshotManager / RolloutSnapshotManager（模型 ckpt 与快照管理）
  - run_paths / build_run_paths（结构化目录管理）
  - flax_checkpoints（franka 封装版 checkpoint 工具）
  - executed_action 处理（franka 底层限位修正）
  - info["intervene_action"]（franka 干预信号 key，≠ A1X 的 "intervene_action_eef"）
  - inter_episode_pause_sec / sleep_until_next_episode_window（物理复位等待）
  - pack_obs_and_next_obs=True（franka MemoryEfficientReplayBuffer 参数名）

数据保存格式（A1X 风格）：
  - 每个 episode 结束（dones=1）后保存一个 pkl：
      {ckpt_base}/buffer/transitions_{step}.pkl
      {ckpt_base}/demo_buffer/transitions_{step}.pkl
  - transition 键值对与 A1X 保持一致：
      observations, actions, next_observations, rewards, masks, dones,
      alpha_weight, segment_ids, label, [grasp_penalty]
  - label=1: 机器人自主 rollout；label=2: 人类干预步

算法适配修正说明（必读）：
  ① franka actor 使用 PolicyInferenceWorker 异步采样，policy_action_saved 取自
    last_policy_action（最近一次异步返回值），可能比当前 obs 慢约 1 step。
    这与 A1X 同步采样的语义略有不同，但对偏好机制无实质影响（仍是"干预时策略意图"）。
    ——算法逻辑未改动，仅基础设施差异，已向用户说明。
"""

import copy
import glob
import os
import pickle as pkl
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax import config as flax_config
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.utils.import_utils import suppress_stderr
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

with suppress_stderr():
    from serl_launcher.agents.continuous.sac import SACAgent
    from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
    from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
    from serl_launcher.utils.launcher import (
        make_sac_pixel_agent,
        make_sac_pixel_agent_hybrid_single_arm,
        make_sac_pixel_agent_hybrid_dual_arm,
        make_trainer_config,
        make_wandb_logger,
    )

from serl_launcher.utils.flax_checkpoints import checkpoints
from serl_launcher.data.data_store import (
    MemoryEfficientReplayBufferDataStore,
    PreferenceBufferDataStore,
)

from grasp_penalty import DEFAULT_GRASP_PENALTY, ensure_grasp_penalty

from experiments.mappings import CONFIG_MAPPING
from train_runtime import (
    SNAPSHOT_METADATA_KEY,
    ActorControlBridge,
    ActorIOWorker,
    CheckpointSnapshotManager,
    PolicyInferenceWorker,
    RolloutSnapshotManager,
    build_run_paths,
    latest_artifact,
    list_artifacts,
    parse_step_checkpoint,
    print_green,
    resolve_inter_episode_pause_sec,
    resolve_run_id,
    restore_named_checkpoint,
    sleep_until_next_episode_window,
)

flax_config.update("flax_use_orbax_checkpointing", False)

FLAGS = flags.FLAGS

# ── 基础 flags（与 train_rlpd.py 对齐）────────────────────────────────────
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string(
    "checkpoint_path", None,
    "Deprecated legacy run-id override. Prefer --run_id.",
)
flags.DEFINE_string(
    "run_id", None,
    "Shared run identifier under <repo>/<task>/online_rollouts, checkpoints, logs, and wandb.",
)
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_float("inter_episode_pause_sec", -1.0,
    "Minimum wall-clock seconds from one episode ending to the next starting. "
    "Negative values fall back to the experiment config.")
flags.DEFINE_boolean("debug", False, "Debug mode.")

# ── HIL-SERL Module 超参 ──────────────────────────────────────────────────
flags.DEFINE_float(
    "alpha_lambda", 3.0,
    "次优片段位置感知衰减系数 λ。α(t)=exp(-λ*(t_i-t))，λ=3 时干预点处≈1.0，t_a 处≈0.05。",
)
flags.DEFINE_boolean(
    "flat_alpha_correction", False,
    "True：次优片段内 α 统一置 1（等强度修正）；False（默认）：保留位置衰减。",
)
flags.DEFINE_float(
    "contrastive_coef", 0.2,
    "BC 损失系数 β。总 Actor 损失 = L_RLPD + β · L_BC。",
)
flags.DEFINE_integer(
    "preference_batch_size", 16,
    "偏好学习批大小，用于从 preference buffer 独立采样供 Module 3 使用。",
)
flags.DEFINE_integer(
    "suboptimal_window", 5,
    "detect_suboptimal_segments 的 fallback 回溯窗口（步数）。",
)
flags.DEFINE_integer(
    "bc_post_steps", 0,
    "干预结束后附加 BC loss 的步数 x。"
    "权重公式：第 t 步（t=1..x）权重 = 1 - t/x。",
)

# ── Progress Model 路径 ────────────────────────────────────────────────────
flags.DEFINE_string("progress_model_path", None,
    "训练好的 Progress Model 权重路径（progress_model_best.pt）。为 None 时使用 fallback。")
flags.DEFINE_string("state_stats_path", None,
    "Progress Model 状态归一化统计文件（state_stats.pt）。")
flags.DEFINE_string("progress_side_key", "side_policy_256", "侧面摄像头 obs key。")
flags.DEFINE_string("progress_wrist_key", "wrist_1", "腕部摄像头 obs key。")
flags.DEFINE_integer("progress_hidden_dim", 128, "Progress Model MLP 隐层维度。")
flags.DEFINE_string("progress_device", "cpu", "Progress Model 推理设备。")

# ── 异常检测超参 ───────────────────────────────────────────────────────────
flags.DEFINE_integer("anomaly_window", 4, "异常检测滑动窗口大小（步数）。")
flags.DEFINE_float("delta_reg", 0.045, "回退检测阈值：ΔP < -delta_reg 判为回退。")
flags.DEFINE_float("delta_stag", 0.001, "停滞检测阈值：|ΔP| < delta_stag 判为停滞。")
flags.DEFINE_boolean("detect_regression", True, "是否启用进度回退异常检测。")
flags.DEFINE_boolean("detect_stagnation", False, "是否启用进度停滞异常检测。")
flags.DEFINE_integer("recovery_k", 3, "恢复确认窗口（连续 K 帧 >= P_anchor 才确认恢复）。")

# ── Run tag ────────────────────────────────────────────────────────────────
flags.DEFINE_string("run_tag", "", "Optional tag for wandb run name.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)

config = None
run_paths = None


# =============================================================================
# 与 train_rlpd.py 共用的辅助函数（依赖全局 config/run_paths）
# =============================================================================

def uses_learned_gripper() -> bool:
    return config is not None and bool(config.uses_learned_gripper())


def is_fixed_gripper_episode() -> bool:
    return config is not None and bool(config.is_fixed_gripper_episode())


def grasp_penalty_value() -> float:
    return float(getattr(config, "grasp_penalty_value", DEFAULT_GRASP_PENALTY))


def infer_action_dim(actions) -> int | None:
    action_array = np.asarray(actions)
    if action_array.ndim == 0:
        return None
    return int(action_array.shape[-1])


def first_transition_action_dim(transitions) -> int | None:
    for transition in transitions:
        if not isinstance(transition, dict) or "actions" not in transition:
            continue
        action_dim = infer_action_dim(transition["actions"])
        if action_dim is not None:
            return action_dim
    return None


def validate_demo_action_dim(path: str, transitions, expected_action_dim: int) -> None:
    actual_action_dim = first_transition_action_dim(transitions)
    if actual_action_dim is None:
        raise ValueError(f"Demo file {path} does not contain any action vectors.")
    if actual_action_dim == expected_action_dim:
        return
    mode = getattr(config, "setup_mode", "unknown")
    if uses_learned_gripper() and actual_action_dim == 6 and expected_action_dim == 7:
        raise ValueError(
            f"Demo file {path} stores 6D fixed-gripper actions, but setup_mode={mode} "
            "expects 7D learned-gripper actions."
        )
    raise ValueError(
        f"Demo file {path} stores {actual_action_dim}D actions, but setup_mode={mode} "
        f"expects {expected_action_dim}D actions."
    )


def resolve_episode_outcome(info: dict, episode_terminal: bool) -> tuple[bool, bool]:
    success = bool(info.get("episode_success", info.get("succeed", False)))
    failure = bool(
        info.get("episode_failure", False)
        or info.get("time_limit_failure", False)
        or info.get("keyboard_terminated_failure", False)
        or info.get("manual_failure", False)
    )
    if episode_terminal and not success and not failure:
        failure = True
    return success, failure


def scalarize_episode_stat(value, default: int = 0) -> int:
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    return int(array.reshape(-1)[0])


def build_snapshot_transition(transition: dict, metadata: dict) -> dict:
    snapshot_transition = copy.deepcopy(transition)
    reward = float(snapshot_transition.pop("rewards"))
    done = bool(snapshot_transition.pop("dones"))
    snapshot_transition["reward"] = reward
    snapshot_transition["done"] = done
    snapshot_transition[SNAPSHOT_METADATA_KEY] = copy.deepcopy(metadata)
    return snapshot_transition


def build_transition_metadata(
    *, step, episode_start_step, step_in_episode,
    terminated, truncated, episode_terminal, is_intervention,
) -> dict:
    step_label = f"{int(step):07d}"
    episode_start_label = f"{int(episode_start_step):07d}"
    return {
        "exp_name": run_paths.exp_name,
        "run_id": run_paths.run_id,
        "run_date": run_paths.run_date,
        "transition_id": f"{run_paths.run_id}_step_{step_label}",
        "episode_id": f"{run_paths.run_id}_episode_{episode_start_label}",
        "global_step": int(step),
        "episode_start_step": int(episode_start_step),
        "step_in_episode": int(step_in_episode),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "episode_terminal": bool(episode_terminal),
        "is_intervention": bool(is_intervention),
    }


def annotate_snapshot_transition(
    snapshot_transition: dict,
    *, is_human_intervented: bool, reward: float, done: bool,
) -> None:
    snapshot_transition["is_human_intervented"] = bool(is_human_intervented)
    snapshot_transition["reward"] = float(reward)
    snapshot_transition["done"] = bool(done)


def compute_mc_returns(snapshot_transitions: list[dict], gamma: float) -> np.ndarray:
    if not snapshot_transitions:
        return np.zeros((0,), dtype=np.float32)
    mc_returns = np.zeros((len(snapshot_transitions),), dtype=np.float32)
    next_return = 0.0
    for idx in range(len(snapshot_transitions) - 1, -1, -1):
        tr = snapshot_transitions[idx]
        reward = float(tr["reward"])
        done = bool(tr["done"])
        mc_returns[idx] = reward + float(gamma) * next_return * (1.0 - float(done))
        next_return = float(mc_returns[idx])
    return mc_returns


def finalize_episode_snapshot_transitions(
    snapshot_transitions: list[dict],
    *, gamma: float, episode_success: bool, episode_failure: bool,
) -> list[dict]:
    mc_returns = compute_mc_returns(snapshot_transitions, gamma)
    for idx, snapshot_transition in enumerate(snapshot_transitions):
        snapshot_transition["mc_return"] = float(mc_returns[idx])
        snapshot_transition["success"] = bool(episode_success)
        snapshot_transition["failure"] = bool(episode_failure)
    return snapshot_transitions


def to_replay_transition(transition: dict) -> dict:
    """从磁盘 pkl（可能是 snapshot 格式或 A1X 训练格式）还原为 replay buffer 格式。"""
    actions = np.asarray(transition["actions"])
    if (
        is_fixed_gripper_episode()
        and actions.ndim > 0
        and actions.shape[-1] == 7
    ):
        actions = actions[..., :6]

    reward_source = transition["reward"] if "reward" in transition else transition["rewards"]
    done_source = transition["done"] if "done" in transition else transition["dones"]
    reward = float(reward_source)
    done = bool(done_source)
    normalized = dict(
        observations=transition["observations"],
        actions=actions,
        next_observations=transition["next_observations"],
        rewards=reward,
        dones=done,
    )
    normalized["masks"] = float(transition.get("masks", 1.0 - float(normalized["dones"])))

    metadata = transition.get(SNAPSHOT_METADATA_KEY)
    if isinstance(metadata, dict) and "episode_terminal" in metadata:
        normalized["dones"] = bool(metadata["episode_terminal"])
        normalized["masks"] = 1.0 - float(normalized["dones"])

    if uses_learned_gripper() or "grasp_penalty" in transition or (
        isinstance(transition.get("infos"), dict)
        and "grasp_penalty" in transition["infos"]
    ):
        normalized["grasp_penalty"] = ensure_grasp_penalty(
            copy.deepcopy(transition), penalty=grasp_penalty_value()
        )

    # HIL-SERL 新增字段：加载旧数据时补默认值
    normalized["alpha_weight"] = float(transition.get("alpha_weight", 0.0))
    normalized["segment_ids"] = int(transition.get("segment_ids", -1))
    normalized["label"] = int(transition.get("label", 1))

    return normalized


# =============================================================================
# Module 1: 次优轨迹片段识别（完整复用 A1X 实现，不改动算法逻辑）
# =============================================================================

def detect_suboptimal_segments(
    episode_buffer: List[Dict],
    intervention_markers: List[Dict],
    window: int = 10,
    progress_runner=None,
    anomaly_window: int = 4,
    delta_reg: float = 0.045,
    delta_stag: float = 0.001,
    detect_regression: bool = True,
    detect_stagnation: bool = False,
    recovery_k: int = 3,
) -> List[Tuple[int, int]]:
    """
    [Module 1] 识别 episode 中的次优轨迹片段，返回 [(t_a, t_i), ...] 列表。
    progress_runner=None：fallback 模式，每个干预点向前回溯 window 步。
    """
    if progress_runner is None:
        segments = []
        for marker in intervention_markers:
            t_i = marker["step_idx"]
            t_a = max(0, t_i - window)
            segments.append((t_a, t_i))
        return segments

    from progress_model_inference import detect_anomalies
    preds, labels = progress_runner.infer_episode(episode_buffer)
    if len(preds) == 0:
        return []

    anomaly_segs = detect_anomalies(
        preds, labels,
        window_size=anomaly_window,
        delta_reg=delta_reg,
        delta_stag=delta_stag,
        detect_regression=detect_regression,
        detect_stagnation=detect_stagnation,
        recovery_k=recovery_k,
    )

    segments = []
    for marker in intervention_markers:
        t_i = marker["step_idx"]
        candidates = [s for s in anomaly_segs if s["start"] <= t_i]
        if candidates:
            best = max(candidates, key=lambda s: s["start"])
            t_a = best["start"]
        else:
            t_a = max(0, t_i - window)
        segments.append((t_a, t_i))
    return segments


def compute_episode_alpha_and_segment_ids(
    episode_len: int,
    suboptimal_segments: List[Tuple[int, int]],
    segment_uids: List[int],
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    [Module 2] 为 episode 每条 transition 计算位置感知衰减权重 α(t) 与所属 segment_id。

    规则：
      - t ∈ [t_a, t_i]（次优片段内）：alpha = exp(-λ*(t_i - t))
      - 其余 transition：alpha = 0.0
      - 多段重叠时取最大值
    """
    if len(suboptimal_segments) != len(segment_uids):
        raise ValueError(
            f"suboptimal_segments({len(suboptimal_segments)}) 与 "
            f"segment_uids({len(segment_uids)}) 长度不一致"
        )
    alpha_weights = np.zeros(episode_len, dtype=np.float32)
    segment_ids = np.full(episode_len, -1, dtype=np.int32)
    best_weights = np.zeros(episode_len, dtype=np.float32)
    for seg_uid, (t_a, t_i) in zip(segment_uids, suboptimal_segments):
        for t in range(t_a, min(t_i + 1, episode_len)):
            w = float(np.exp(-lam * (t_i - t)))
            alpha_weights[t] = max(alpha_weights[t], w)
            if w >= best_weights[t]:
                best_weights[t] = w
                segment_ids[t] = int(seg_uid)
    return alpha_weights, segment_ids


# =============================================================================
# Actor 循环
# =============================================================================

def actor(agent, data_store, intvn_data_store, preference_data_store, env, sampling_rng):
    """
    franka HIL-SERL BC Actor 循环。

    franka 基础设施：PolicyInferenceWorker（异步推理）/ ActorIOWorker（异步 I/O）
                    / ActorControlBridge（环境控制）/ RolloutSnapshotManager（快照落盘）

    A1X 算法添加：
      - episode_buffer：episode 结束后批量写入 data_store（不逐步写入）
      - intervention_markers：记录每次干预起始点，供 Module 1 使用
      - bc_post_steps：干预结束后附加衰减权重 BC 引导
      - preference_data_store：干预点写入偏好数据，供 Module 2+3 使用
      - 每 episode 结束保存一个 pkl（A1X 风格）
    """
    inter_episode_pause_sec = resolve_inter_episode_pause_sec(
        FLAGS.inter_episode_pause_sec, config
    )
    print_green(f"actor inter_episode_pause_sec: {inter_episode_pause_sec:.2f}")

    rollout_manager = RolloutSnapshotManager(
        run_paths,
        step_interval=int(getattr(config, "online_rollout_save_interval_steps", 0)),
        minute_interval=int(getattr(config, "online_rollout_save_interval_minutes", 0)),
    )
    start_step = rollout_manager.start_step

    datastore_dict = {
        "actor_env":       data_store,
        "actor_env_intvn": intvn_data_store,
        "actor_env_pref":  preference_data_store,
    }
    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=int(getattr(config, "actor_client_timeout_ms", 500)),
    )

    policy_worker = PolicyInferenceWorker(agent, sampling_rng)

    def update_params(params):
        policy_worker.update_params(params)

    client.recv_network_callback(update_params)

    io_worker = ActorIOWorker(
        client,
        update_interval_s=float(getattr(config, "actor_update_interval_sec", 0.1)),
        poll_interval_s=float(getattr(config, "actor_io_poll_interval_sec", 0.05)),
        env_stats_queue_size=int(getattr(config, "actor_env_stats_queue_size", 32)),
    )
    control_bridge = ActorControlBridge(env)

    # ── [Module 1] 加载 Progress Model Runner ─────────────────────────────
    progress_runner = None
    if FLAGS.progress_model_path and FLAGS.state_stats_path:
        from progress_model_inference import ProgressModelRunner
        progress_runner = ProgressModelRunner(
            model_path=FLAGS.progress_model_path,
            stats_path=FLAGS.state_stats_path,
            side_key=FLAGS.progress_side_key,
            wrist_key=FLAGS.progress_wrist_key,
            hidden_dim=FLAGS.progress_hidden_dim,
            device=FLAGS.progress_device,
        )
        print_green(f"[Module 1] Progress Model 已加载: {FLAGS.progress_model_path}")
    else:
        print_green(
            f"[Module 1] 未提供 --progress_model_path，"
            f"使用 fallback（向前 {FLAGS.suboptimal_window} 步）"
        )

    # ── 缓冲区初始化 ──────────────────────────────────────────────────────
    # franka 快照系统（RolloutSnapshotManager 使用）
    current_episode_snapshots: list[dict] = []
    all_transitions: list[dict] = []       # 全局列表，供 rollout_manager 使用
    all_demo_transitions: list[dict] = []

    # A1X 算法用：episode 级缓存
    episode_buffer: List[Dict] = []        # 当前 episode 完整 transition（含占位 alpha）
    intervention_markers: List[Dict] = []  # 当前 episode 干预起始点元数据
    next_segment_uid = 0

    # A1X-style PKL 落盘列表（每 episode 刷新）
    episode_transitions: list[dict] = []
    episode_demo_transitions: list[dict] = []

    # [BC post-steps] 干预结束后附加 BC 引导状态
    bc_post_counter    = 0
    bc_post_last_human = None
    bc_post_segment_id = None

    # PKL 保存目录（A1X 风格，存放在 online_rollout_run_dir 下，与 franka RolloutSnapshotManager 分离）
    # online_rollout_run_dir 由 build_run_paths 自动创建，episodes/ 和 demo_episodes/ 子目录在此建立
    buffer_dir      = run_paths.online_rollout_run_dir / "episodes"
    demo_buffer_dir = run_paths.online_rollout_run_dir / "demo_episodes"
    buffer_dir.mkdir(parents=True, exist_ok=True)
    demo_buffer_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = control_bridge.reset()
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0
    last_completed_step = start_step - 1
    episode_start_step = start_step
    episode_id = 0
    zero_action = np.zeros(env.action_space.shape, dtype=np.float32)
    last_policy_action = zero_action.copy()
    if start_step >= config.random_steps:
        policy_worker.submit_observation(obs, episode_id=episode_id, step=episode_start_step)

    try:
        pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
        for step in pbar:
            last_completed_step = step
            timer.tick("total")
            rollout_manager.raise_if_failed()
            policy_worker.raise_if_failed()
            io_worker.raise_if_failed()

            with timer.context("select_action"):
                if step < config.random_steps:
                    actions = np.asarray(env.action_space.sample(), dtype=np.float32)
                else:
                    latest_policy_action = policy_worker.latest_action(episode_id)
                    if latest_policy_action is not None:
                        last_policy_action = latest_policy_action
                    actions = np.asarray(last_policy_action, dtype=np.float32)

            with timer.context("step_env"):
                # [Module 1/3] 在 env.step 之前保存策略动作 a^π(s_t)
                # 注意：franka 使用异步推理，last_policy_action 可能比当前 obs 慢约 1 step
                # 这是 franka 基础设施差异（非算法改动），详见文件头注释 ①
                policy_action_saved = actions.copy()

                next_obs, reward, done, truncated, info = control_bridge.step(actions)
                terminated = bool(done)
                truncated = bool(truncated)
                episode_terminal = bool(terminated or truncated)
                info.pop("left", None)
                info.pop("right", None)

                # franka 执行动作修正（底层限位）
                executed_action = info.pop("executed_action", None)
                if executed_action is not None:
                    actions = np.asarray(executed_action, dtype=np.float32)

                # 干预检测（franka 使用 "intervene_action"，A1X 使用 "intervene_action_eef"）
                intervene_action = info.pop("intervene_action", None)
                is_intervention = intervene_action is not None
                prev_was_intervened = already_intervened

                if is_intervention:
                    human_action = np.asarray(intervene_action, dtype=np.float32)
                    intervention_steps += 1

                    if not already_intervened:
                        # 仅记录连续干预序列的第一步 t_i
                        intervention_count += 1
                        t_i = len(episode_buffer)  # episode 内相对索引
                        intervention_markers.append({
                            "step_idx":      t_i,
                            "segment_id":    next_segment_uid,
                            "obs":           obs,
                            "human_action":  human_action,
                            "policy_action": policy_action_saved,
                        })
                        # [Module 2+3] 干预点本身写入 preference buffer（bc_weight=1.0）
                        preference_data_store.insert({
                            "observations":   obs,
                            "human_actions":  human_action,
                            "policy_actions": policy_action_saved,
                            "segment_ids":    np.int32(next_segment_uid),
                            "bc_weight":      np.float32(1.0),
                        })
                        next_segment_uid += 1

                    already_intervened = True
                    actions = human_action
                    # [BC post-steps] 记录最新人类动作
                    bc_post_last_human = human_action
                    bc_post_segment_id = next_segment_uid - 1
                else:
                    # [BC post-steps] 干预刚结束，重置计数器
                    if prev_was_intervened:
                        bc_post_counter = FLAGS.bc_post_steps

                    already_intervened = False

                    # [BC post-steps] 干预后 x 步，以逐步衰减权重写入 preference buffer
                    if bc_post_counter > 0 and bc_post_last_human is not None:
                        t_since = FLAGS.bc_post_steps - bc_post_counter + 1
                        weight = np.float32(1.0 - t_since / FLAGS.bc_post_steps)
                        if weight > 0:
                            preference_data_store.insert({
                                "observations":   obs,
                                "human_actions":  bc_post_last_human,
                                "policy_actions": policy_action_saved,
                                "segment_ids":    np.int32(bc_post_segment_id),
                                "bc_weight":      weight,
                            })
                        bc_post_counter -= 1

                running_return += reward

                # label: 1=机器人自主, 2=人类干预
                label = 2 if is_intervention else 1

                # 构造 transition（alpha_weight/segment_ids 为占位符，episode 结束后填充）
                transition = dict(
                    observations=obs,
                    actions=actions,
                    next_observations=next_obs,
                    rewards=reward,
                    masks=1.0 - float(episode_terminal),
                    dones=bool(episode_terminal),
                    alpha_weight=0.0,    # 占位符，episode 结束后由 Module 1/2 填充
                    segment_ids=-1,      # 占位符
                    label=label,         # 1=robot rollout, 2=human intervention
                )
                if uses_learned_gripper() or "grasp_penalty" in info:
                    transition["grasp_penalty"] = ensure_grasp_penalty(
                        copy.deepcopy({"actions": actions, "infos": info}),
                        penalty=grasp_penalty_value(),
                    )

                # 缓存到 episode_buffer（不立即写入 data_store，等 episode 结束后批量写入）
                # 注意：必须在 transition 中保留 _was_intervened，供 ProgressModelRunner.infer_episode() 构建标签
                transition["_was_intervened"] = is_intervention
                episode_buffer.append(transition)

                # franka 快照系统：维护 snapshot 并与 RolloutSnapshotManager 配合
                snapshot_transition = build_snapshot_transition(
                    transition,
                    build_transition_metadata(
                        step=step,
                        episode_start_step=episode_start_step,
                        step_in_episode=step - episode_start_step,
                        terminated=terminated,
                        truncated=truncated,
                        episode_terminal=episode_terminal,
                        is_intervention=is_intervention,
                    ),
                )
                annotate_snapshot_transition(
                    snapshot_transition,
                    is_human_intervented=is_intervention,
                    reward=reward,
                    done=episode_terminal,
                )
                current_episode_snapshots.append(snapshot_transition)

                # intvn_data_store：干预步立即写入（无需等待 episode 结束，alpha_weight=0 无需修正）
                if is_intervention:
                    intvn_tr = {k: v for k, v in transition.items()}
                    intvn_data_store.insert(intvn_tr)

                obs = next_obs
                if not episode_terminal and (step + 1) >= config.random_steps:
                    policy_worker.submit_observation(obs, episode_id=episode_id, step=step + 1)

                if episode_terminal:
                    episode_success, episode_failure = resolve_episode_outcome(
                        info, episode_terminal
                    )
                    episode_length = max(
                        1,
                        scalarize_episode_stat(info.get("episode", {}).get("l")),
                    )
                    episode_end_time = time.time()

                    # ── [Module 1] 识别次优片段 ─────────────────────────────
                    suboptimal_segs = detect_suboptimal_segments(
                        episode_buffer,
                        intervention_markers,
                        window=FLAGS.suboptimal_window,
                        progress_runner=progress_runner,
                        anomaly_window=FLAGS.anomaly_window,
                        delta_reg=FLAGS.delta_reg,
                        delta_stag=FLAGS.delta_stag,
                        detect_regression=FLAGS.detect_regression,
                        detect_stagnation=FLAGS.detect_stagnation,
                        recovery_k=FLAGS.recovery_k,
                    )

                    # ── [Module 2] 计算每步 alpha_weight ────────────────────
                    segment_uids = [m["segment_id"] for m in intervention_markers]
                    alpha_weights, seg_ids_arr = compute_episode_alpha_and_segment_ids(
                        len(episode_buffer), suboptimal_segs, segment_uids, FLAGS.alpha_lambda
                    )

                    # 批量写入 data_store（含真实 alpha_weight）
                    episode_transitions_this = []
                    episode_demo_transitions_this = []
                    for i, tr in enumerate(episode_buffer):
                        tr_final = dict(tr)
                        tr_final["alpha_weight"] = float(alpha_weights[i])
                        tr_final["segment_ids"]  = int(seg_ids_arr[i])
                        data_store.insert(tr_final)
                        episode_transitions_this.append(tr_final)
                        if tr_final["label"] == 2:  # 干预步同时记录到 demo 列表
                            episode_demo_transitions_this.append(tr_final)

                    # ── A1X 风格 PKL 落盘：每 episode 一个文件（始终保存，无条件）───────────────
                    # 文件名：transitions_ep_{episode_id:05d}_step_{step:07d}.pkl
                    if episode_transitions_this:
                        pkl_path = buffer_dir / f"transitions_ep_{episode_id:05d}_step_{step:07d}.pkl"
                        with open(pkl_path, "wb") as f:
                            pkl.dump(episode_transitions_this, f)
                    if episode_demo_transitions_this:
                        demo_pkl_path = demo_buffer_dir / f"transitions_ep_{episode_id:05d}_step_{step:07d}.pkl"
                        with open(demo_pkl_path, "wb") as f:
                            pkl.dump(episode_demo_transitions_this, f)

                    # franka RolloutSnapshotManager 快照落盘
                    finalized_episode = finalize_episode_snapshot_transitions(
                        current_episode_snapshots,
                        gamma=config.discount,
                        episode_success=episode_success,
                        episode_failure=episode_failure,
                    )
                    all_transitions.extend(finalized_episode)
                    all_demo_transitions.extend(
                        copy.deepcopy(sn)
                        for sn in finalized_episode
                        if bool(sn.get("is_human_intervented", False))
                    )

                    # Episode 统计上报（wandb 通过 stats_callback 接收）
                    info["episode"]["intervention_count"] = intervention_count
                    info["episode"]["intervention_rate"] = (
                        float(intervention_steps) / float(episode_length)
                    )
                    info["episode"]["intervention_steps"] = intervention_steps
                    # Module 1/2 质量指标
                    info["episode"]["n_suboptimal_segs"] = len(suboptimal_segs)
                    info["episode"]["suboptimal_ratio"] = float(
                        np.sum(alpha_weights > 0) / max(len(episode_buffer), 1)
                    )
                    info["episode"]["mean_alpha"] = float(
                        alpha_weights[alpha_weights > 0].mean()
                        if np.any(alpha_weights > 0) else 0.0
                    )
                    io_worker.submit_environment_stats({"environment": info})
                    pbar.set_description(f"last return: {running_return}")

                    # 重置 episode 状态
                    current_episode_snapshots = []
                    episode_buffer = []
                    intervention_markers = []
                    bc_post_counter    = 0
                    bc_post_last_human = None
                    bc_post_segment_id = None
                    running_return = 0.0
                    intervention_count = 0
                    intervention_steps = 0
                    already_intervened = False
                    io_worker.request_update()

                    obs, _ = control_bridge.reset()
                    episode_id += 1
                    episode_start_step = step + 1
                    last_policy_action = zero_action.copy()
                    if episode_start_step >= config.random_steps:
                        policy_worker.submit_observation(
                            obs, episode_id=episode_id, step=episode_start_step
                        )
                    sleep_until_next_episode_window(
                        episode_end_time, inter_episode_pause_sec, label="next actor episode"
                    )

            rollout_manager.maybe_schedule(step)
            all_transitions, all_demo_transitions = rollout_manager.flush_ready(
                all_transitions, all_demo_transitions
            )
            timer.tock("total")

            if step % config.log_period == 0:
                io_worker.submit_timer_stats({"timer": timer.get_average_times()})
    finally:
        all_transitions, all_demo_transitions = rollout_manager.finalize(
            all_transitions, all_demo_transitions
        )
        rollout_manager.close()
        io_worker.close()
        policy_worker.close()


# =============================================================================
# Learner 循环
# =============================================================================

def learner(rng, agent, replay_buffer, demo_buffer, preference_buffer, wandb_logger=None):
    """
    franka HIL-SERL BC Learner 循环。

    franka 基础设施：CheckpointSnapshotManager（模型 ckpt 管理）/ TrainerServer
    A1X 算法添加：
      - preference_buffer 注册到 TrainerServer
      - use_correction 条件激活时调用 update_with_correction_bc（Module 2+3）
      - 分组 wandb 指标（critic/module2/actor/train 前缀）
    """
    checkpoint_manager = CheckpointSnapshotManager(
        run_paths,
        step_interval=int(getattr(config, "checkpoint_save_interval_steps", 0)),
        minute_interval=int(getattr(config, "checkpoint_save_interval_minutes", 0)),
    )
    start_step = checkpoint_manager.start_step
    step = start_step
    last_completed_step = start_step - 1

    def stats_callback(type: str, payload: dict) -> dict:
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env",       replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.register_data_store("actor_env_pref",  preference_buffer)  # [Module 3]
    server.start(threaded=True)

    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)
    pbar.close()

    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    timer = Timer()

    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset(
            {"critic", "grasp_critic", "actor", "temperature"}
        )

    try:
        for step in tqdm.tqdm(
            range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
        ):
            last_completed_step = step

            # use_correction: preference buffer 有任意一条数据即可激活 Module 2+3
            use_correction = len(preference_buffer) >= 1

            # ── 高 UTD：n-1 次 Critic-only 更新 ──────────────────────────
            for _ in range(config.cta_ratio - 1):
                with timer.context("sample_replay_buffer"):
                    batch = next(replay_iterator)
                    demo_batch = next(demo_iterator)
                    batch = concat_batches(batch, demo_batch, axis=0)

                with timer.context("train_critics"):
                    if use_correction:
                        seg_ids_np = np.asarray(batch["segment_ids"])
                        matched_pref = preference_buffer.get_by_segment_ids(seg_ids_np)
                        if "observations" in matched_pref:
                            agent, _ = agent.update_with_correction_bc(
                                batch, matched_pref,
                                preference_batch_direct=None,  # Critic-only 不需要 BC 项
                                networks_to_update=train_critic_networks_to_update,
                            )
                        else:
                            agent, _ = agent.update(
                                batch,
                                networks_to_update=train_critic_networks_to_update,
                            )
                    else:
                        agent, _ = agent.update(
                            batch,
                            networks_to_update=train_critic_networks_to_update,
                        )

            # ── 1 次 Critic + Actor + Temperature 联合更新 ────────────────
            with timer.context("train"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

                if use_correction:
                    seg_ids_np = np.asarray(batch["segment_ids"])
                    matched_pref = preference_buffer.get_by_segment_ids(seg_ids_np)
                    pref_batch_direct = preference_buffer.sample(
                        min(FLAGS.preference_batch_size, len(preference_buffer))
                    )
                    if "observations" in matched_pref and pref_batch_direct is not None:
                        agent, update_info = agent.update_with_correction_bc(
                            batch, matched_pref,
                            preference_batch_direct=pref_batch_direct,
                            networks_to_update=train_networks_to_update,
                        )
                    else:
                        use_correction = False
                        agent, update_info = agent.update(
                            batch,
                            networks_to_update=train_networks_to_update,
                        )
                else:
                    agent, update_info = agent.update(
                        batch,
                        networks_to_update=train_networks_to_update,
                    )

            update_info["use_correction"] = float(use_correction)

            if step > 0 and step % config.steps_per_update == 0:
                agent = jax.block_until_ready(agent)
                server.publish_network(agent.state.params)

            # ── wandb 日志（分组汇报）────────────────────────────────────
            if step % config.log_period == 0 and wandb_logger:
                critic_info = {f"critic/{k}": v for k, v in update_info.items()
                               if k.startswith(("corrected_critic", "critic_loss",
                                                "predicted_qs", "target_qs", "uncorrected",
                                                "correction_", "A_cf", "mean_alpha",
                                                "alpha_nonzero", "rewards"))}
                module2_info = {f"module2/{k}": v for k, v in update_info.items()
                                if k.startswith(("q_human", "q_policy", "q_gap",
                                                 "pref_match"))}
                actor_info = {f"actor/{k}": v for k, v in update_info.items()
                              if k.startswith(("actor_loss", "rlpd_actor",
                                               "bc_loss", "action_distance",
                                               "entropy", "temperature"))}
                train_info = {
                    "train/use_correction": float(use_correction),
                    "train/preference_buffer_size": len(preference_buffer),
                    "train/replay_buffer_size": len(replay_buffer),
                }
                known_prefixes = (
                    "corrected_critic", "critic_loss", "predicted_qs", "target_qs",
                    "uncorrected", "correction_", "A_cf", "mean_alpha", "alpha_nonzero",
                    "rewards", "q_human", "q_policy", "q_gap", "pref_match",
                    "actor_loss", "rlpd_actor", "bc_loss", "action_distance",
                    "entropy", "temperature", "use_correction",
                )
                misc_info = {k: v for k, v in update_info.items()
                             if not any(k.startswith(p) for p in known_prefixes)}
                wandb_logger.log(
                    {**critic_info, **module2_info, **actor_info, **train_info, **misc_info},
                    step=step,
                )
                wandb_logger.log({"timer": timer.get_average_times()}, step=step)

            checkpoint_manager.maybe_save(agent.state, step)
    finally:
        checkpoint_manager.finalize(agent.state, last_completed_step)


# =============================================================================
# Main
# =============================================================================

def main(_):
    global config, run_paths
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    run_paths = build_run_paths(
        FLAGS.exp_name,
        config,
        resolve_run_id(FLAGS.run_id, FLAGS.checkpoint_path),
    )

    resolved_pause = resolve_inter_episode_pause_sec(FLAGS.inter_episode_pause_sec, config)
    print_green(f"resolved inter_episode_pause_sec: {resolved_pause:.2f}")
    print_green(f"run_id: {run_paths.run_id}")
    print_green(f"checkpoint_dir: {run_paths.checkpoint_run_dir}")
    print_green(f"buffer_dir: {run_paths.checkpoint_run_dir}/buffer")
    print_green(f"demo_buffer_dir: {run_paths.checkpoint_run_dir}/demo_buffer")

    assert config.batch_size % num_devices == 0
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=config.uses_classifier_reward(),
    )
    if not FLAGS.actor:
        env = RecordEpisodeStatistics(env)

    rng, sampling_rng = jax.random.split(rng)

    if config.setup_mode in ("single-arm-fixed-gripper", "dual-arm-fixed-gripper"):
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == "single-arm-learned-gripper":
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    elif config.setup_mode == "dual-arm-learned-gripper":
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # 注入 HIL 超参到 agent.config（与 A1X 一致）
    hil_config = dict(agent.config)
    hil_config["contrastive_coef"]     = FLAGS.contrastive_coef
    hil_config["flat_alpha_correction"] = FLAGS.flat_alpha_correction
    agent = agent.replace(config=hil_config)

    agent = jax.device_put(jax.tree.map(jnp.array, agent), sharding.replicate())

    # 加载已有模型 checkpoint（franka 风格）
    latest_step_checkpoint = latest_artifact(run_paths.checkpoint_by_step_dir, "checkpoint_*")
    if latest_step_checkpoint is not None:
        ckpt = restore_named_checkpoint(latest_step_checkpoint, agent.state)
        agent = agent.replace(state=ckpt)
        resumed_step = parse_step_checkpoint(latest_step_checkpoint)
        if resumed_step >= 0:
            print_green(f"Loaded previous checkpoint at step {resumed_step}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_label=True,
            include_alpha_correction=True,   # [Module 2]
            include_segment_ids=True,        # [Module 2]
        )
        _desc = (
            f"{FLAGS.exp_name}_bc_{FLAGS.run_tag}" if FLAGS.run_tag
            else f"{FLAGS.exp_name}_bc_{run_paths.run_id}"
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=_desc,
            debug=FLAGS.debug,
            wandb_output_dir=str(run_paths.wandb_run_dir),
        )
        return replay_buffer, wandb_logger

    try:
        if FLAGS.learner:
            sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
            replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
            demo_buffer = MemoryEfficientReplayBufferDataStore(
                env.observation_space,
                env.action_space,
                capacity=config.replay_buffer_capacity,
                image_keys=config.image_keys,
                include_grasp_penalty=include_grasp_penalty,
                include_label=True,
                include_alpha_correction=True,
                include_segment_ids=True,
            )
            preference_buffer = PreferenceBufferDataStore(capacity=10000)

            # 加载离线 demo 数据
            assert FLAGS.demo_path is not None
            print_green(f"loading offline demos from {len(FLAGS.demo_path)} file(s)")
            expected_demo_action_dim = int(env.action_space.shape[-1])
            for path in FLAGS.demo_path:
                print_green(f"demo_path: {path}")
                with open(path, "rb") as f:
                    transitions = pkl.load(f)
                    validate_demo_action_dim(path, transitions, expected_demo_action_dim)
                    for transition in transitions:
                        demo_buffer.insert(to_replay_transition(transition))
            print_green(f"demo buffer size: {len(demo_buffer)}")
            print_green(f"online buffer size: {len(replay_buffer)}")

            # 恢复 A1X 风格落盘的 buffer 数据（路径与 actor 保存路径一致）
            episodes_dir      = run_paths.online_rollout_run_dir / "episodes"
            demo_episodes_dir = run_paths.online_rollout_run_dir / "demo_episodes"
            for file in sorted(glob.glob(str(episodes_dir / "transitions_*.pkl"))):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(to_replay_transition(transition))
            if len(replay_buffer) > 0:
                print_green(f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}")

            for file in sorted(glob.glob(str(demo_episodes_dir / "transitions_*.pkl"))):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(to_replay_transition(transition))
            if len(demo_buffer) > 0:
                print_green(f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}")

            print_green("starting learner loop (HIL-SERL BC)")
            print_green(f"  alpha_lambda         = {FLAGS.alpha_lambda}")
            print_green(f"  bc_coef (β)          = {FLAGS.contrastive_coef}")
            print_green(f"  bc_post_steps        = {FLAGS.bc_post_steps}")
            print_green(f"  suboptimal_window    = {FLAGS.suboptimal_window}")
            print_green(f"  progress_model       = {FLAGS.progress_model_path or 'fallback'}")
            learner(
                sampling_rng,
                agent,
                replay_buffer,
                demo_buffer,
                preference_buffer=preference_buffer,
                wandb_logger=wandb_logger,
            )

        elif FLAGS.actor:
            sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
            data_store            = QueuedDataStore(50000)
            intvn_data_store      = QueuedDataStore(50000)
            preference_data_store = QueuedDataStore(10000)

            print_green("starting actor loop (HIL-SERL BC)")
            actor(
                agent,
                data_store,
                intvn_data_store,
                preference_data_store,
                env,
                sampling_rng,
            )

        else:
            raise NotImplementedError("Must be either a learner or an actor")
    finally:
        try:
            env.close()
        except Exception as exc:
            print(f"Warning: failed to close environment cleanly ({exc}).")


if __name__ == "__main__":
    app.run(main)
