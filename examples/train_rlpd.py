#!/usr/bin/env python3

import copy
import os
import pickle as pkl
import time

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
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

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

FLAGS = flags.FLAGS

flax_config.update("flax_use_orbax_checkpointing", False)

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string(
    "checkpoint_path",
    None,
    "Deprecated legacy run-id override. Prefer --run_id.",
)
flags.DEFINE_string(
    "run_id",
    None,
    "Shared run identifier under <repo>/<task>/online_rollouts, checkpoints, logs, and wandb.",
)
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_float(
    "inter_episode_pause_sec",
    -1.0,
    "Minimum wall-clock seconds from one episode ending to the next episode starting. "
    "Negative values fall back to the experiment config.",
)
flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)

config = None
run_paths = None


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
            "expects 7D learned-gripper actions. Re-record insert_the_stick demos after "
            "switching to learned-gripper mode, or point --demo_path/DEMO_PATH to fresh "
            "7D demos."
        )

    raise ValueError(
        f"Demo file {path} stores {actual_action_dim}D actions, but setup_mode={mode} "
        f"expects {expected_action_dim}D actions. Use demo data recorded with the same "
        "setup_mode as the current run."
    )


def build_replay_transition(
    obs,
    actions,
    next_obs,
    reward: float,
    episode_terminal: bool,
    info: dict,
):
    transition = dict(
        observations=obs,
        actions=actions,
        next_observations=next_obs,
        rewards=reward,
        masks=1.0 - float(episode_terminal),
        dones=bool(episode_terminal),
    )
    if uses_learned_gripper() or "grasp_penalty" in info:
        transition["infos"] = info
        ensure_grasp_penalty(transition, penalty=grasp_penalty_value())
        transition.pop("infos", None)
    return transition


def build_transition_metadata(
    *,
    step: int,
    episode_start_step: int,
    step_in_episode: int,
    terminated: bool,
    truncated: bool,
    episode_terminal: bool,
    is_intervention: bool,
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


def build_snapshot_transition(transition: dict, metadata: dict) -> dict:
    snapshot_transition = copy.deepcopy(transition)
    reward = float(snapshot_transition.pop("rewards"))
    done = bool(snapshot_transition.pop("dones"))
    snapshot_transition["reward"] = reward
    snapshot_transition["done"] = done
    snapshot_transition[SNAPSHOT_METADATA_KEY] = copy.deepcopy(metadata)
    return snapshot_transition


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


def annotate_snapshot_transition(
    snapshot_transition: dict,
    *,
    is_human_intervented: bool,
    reward: float,
    done: bool,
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
        transition = snapshot_transitions[idx]
        reward = float(transition["reward"])
        done = bool(transition["done"])
        mc_returns[idx] = reward + float(gamma) * next_return * (1.0 - float(done))
        next_return = float(mc_returns[idx])
    return mc_returns


def finalize_episode_snapshot_transitions(
    snapshot_transitions: list[dict],
    *,
    gamma: float,
    episode_success: bool,
    episode_failure: bool,
) -> list[dict]:
    mc_returns = compute_mc_returns(snapshot_transitions, gamma)
    for idx, snapshot_transition in enumerate(snapshot_transitions):
        snapshot_transition["mc_return"] = float(mc_returns[idx])
        snapshot_transition["success"] = bool(episode_success)
        snapshot_transition["failure"] = bool(episode_failure)
    return snapshot_transitions


def to_replay_transition(transition: dict) -> dict:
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

    return normalized

def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    """
    This is the actor loop, which runs when "--actor" is set to True.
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
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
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

    transitions = []
    demo_transitions = []
    current_episode_snapshots = []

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
                next_obs, reward, done, truncated, info = control_bridge.step(actions)
                terminated = bool(done)
                truncated = bool(truncated)
                episode_terminal = bool(terminated or truncated)
                info.pop("left", None)
                info.pop("right", None)

                executed_action = info.pop("executed_action", None)
                if executed_action is not None:
                    actions = np.asarray(executed_action, dtype=np.float32)

                intervene_action = info.pop("intervene_action", None)
                is_intervention = intervene_action is not None
                if intervene_action is not None:
                    actions = np.asarray(intervene_action, dtype=np.float32)
                    intervention_steps += 1
                    if not already_intervened:
                        intervention_count += 1
                    already_intervened = True
                else:
                    already_intervened = False

                running_return += reward
                transition = build_replay_transition(
                    obs=obs,
                    actions=actions,
                    next_obs=next_obs,
                    reward=reward,
                    episode_terminal=episode_terminal,
                    info=info,
                )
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
                data_store.insert(transition)
                current_episode_snapshots.append(snapshot_transition)
                if is_intervention:
                    intvn_data_store.insert(transition)

                obs = next_obs
                if not episode_terminal and (step + 1) >= config.random_steps:
                    policy_worker.submit_observation(
                        obs,
                        episode_id=episode_id,
                        step=step + 1,
                    )

                if episode_terminal:
                    episode_success, episode_failure = resolve_episode_outcome(
                        info, episode_terminal
                    )
                    episode_length = max(
                        1,
                        scalarize_episode_stat(info.get("episode", {}).get("l")),
                    )
                    episode_end_time = time.time()
                    info["episode"]["intervention_count"] = intervention_count
                    info["episode"]["intervention_rate"] = (
                        float(intervention_steps) / float(episode_length)
                    )
                    info["episode"]["intervention_steps"] = intervention_steps
                    io_worker.submit_environment_stats({"environment": info})
                    pbar.set_description(f"last return: {running_return}")
                    finalized_episode = finalize_episode_snapshot_transitions(
                        current_episode_snapshots,
                        gamma=config.discount,
                        episode_success=episode_success,
                        episode_failure=episode_failure,
                    )
                    transitions.extend(finalized_episode)
                    demo_transitions.extend(
                        copy.deepcopy(transition_snapshot)
                        for transition_snapshot in finalized_episode
                        if bool(transition_snapshot.get("is_human_intervented", False))
                    )
                    current_episode_snapshots = []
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
                            obs,
                            episode_id=episode_id,
                            step=episode_start_step,
                        )
                    sleep_until_next_episode_window(
                        episode_end_time,
                        inter_episode_pause_sec,
                        label="next actor episode",
                    )

            rollout_manager.maybe_schedule(step)
            transitions, demo_transitions = rollout_manager.flush_ready(
                transitions, demo_transitions
            )

            timer.tock("total")

            if step % config.log_period == 0:
                io_worker.submit_timer_stats({"timer": timer.get_average_times()})
    finally:
        transitions, demo_transitions = rollout_manager.finalize(
            transitions, demo_transitions
        )
        rollout_manager.close()
        io_worker.close()
        policy_worker.close()


def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    The learner loop, which runs when "--learner" is set to True.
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
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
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
            for critic_step in range(config.cta_ratio - 1):
                with timer.context("sample_replay_buffer"):
                    batch = next(replay_iterator)
                    demo_batch = next(demo_iterator)
                    batch = concat_batches(batch, demo_batch, axis=0)

                with timer.context("train_critics"):
                    agent, critics_info = agent.update(
                        batch,
                        networks_to_update=train_critic_networks_to_update,
                    )

            with timer.context("train"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)
                agent, update_info = agent.update(
                    batch,
                    networks_to_update=train_networks_to_update,
                )

            if step > 0 and step % config.steps_per_update == 0:
                agent = jax.block_until_ready(agent)
                server.publish_network(agent.state.params)

            if step % config.log_period == 0 and wandb_logger:
                wandb_logger.log(update_info, step=step)
                wandb_logger.log({"timer": timer.get_average_times()}, step=step)

            checkpoint_manager.maybe_save(agent.state, step)
    finally:
        checkpoint_manager.finalize(agent.state, last_completed_step)


##############################################################################


def main(_):
    global config, run_paths
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    run_paths = build_run_paths(
        FLAGS.exp_name,
        config,
        resolve_run_id(FLAGS.run_id, FLAGS.checkpoint_path),
    )
    resolved_pause = resolve_inter_episode_pause_sec(
        FLAGS.inter_episode_pause_sec, config
    )
    print_green(f"resolved inter_episode_pause_sec: {resolved_pause:.2f}")
    print_green(f"run_id: {run_paths.run_id}")
    print_green(f"task_root: {run_paths.task_root}")
    print_green(f"offline_demo_dir: {run_paths.offline_demo_dir}")
    print_green(f"online_rollout_dir: {run_paths.online_rollout_run_dir}")
    print_green(f"checkpoint_dir: {run_paths.checkpoint_run_dir}")
    print_green(f"log_dir: {run_paths.log_run_dir}")
    print_green(f"wandb_dir: {run_paths.wandb_run_dir}")
    print_green(f"episode_gripper_mode: {config.gripper_episode_mode()}")
    print_green(
        "spacemouse_gripper_enabled: "
        f"{config.spacemouse_gripper_enabled()}"
    )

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

    if (
        config.setup_mode == "single-arm-fixed-gripper"
        or config.setup_mode == "dual-arm-fixed-gripper"
    ):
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

    agent = jax.device_put(jax.tree.map(jnp.array, agent), sharding.replicate())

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
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=f"{FLAGS.exp_name}_{run_paths.run_id}",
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
            )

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

            for file in list_artifacts(run_paths.buffer_by_step_dir, "transitions_step_*.pkl"):
                with file.open("rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(to_replay_transition(transition))
            if len(replay_buffer) > 0:
                print_green(
                    f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
                )

            for file in list_artifacts(
                run_paths.demo_buffer_by_step_dir, "transitions_step_*.pkl"
            ):
                with file.open("rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(to_replay_transition(transition))
            if len(demo_buffer) > 0:
                print_green(
                    f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
                )

            print_green("starting learner loop")
            learner(
                sampling_rng,
                agent,
                replay_buffer,
                demo_buffer=demo_buffer,
                wandb_logger=wandb_logger,
            )

        elif FLAGS.actor:
            sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
            data_store = QueuedDataStore(50000)
            intvn_data_store = QueuedDataStore(50000)

            print_green("starting actor loop")
            actor(
                agent,
                data_store,
                intvn_data_store,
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
