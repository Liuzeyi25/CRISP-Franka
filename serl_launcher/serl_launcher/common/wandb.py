import datetime
import os
import tempfile
from copy import copy
from socket import gethostname

import absl.flags as flags
import ml_collections
import wandb

# Normalize legacy metric names into a single W&B naming scheme.
_EXPLICIT_LOG_KEY_RENAMES = {
    "environment/episode/r": "episode/return",
    "environment/episode/l": "episode/episode_length",
    "environment/episode/t": "episode/duration_sec",
    "environment/episode/intervention_count": "episode/intervention_segments",
    "environment/episode/intervention_rate": "episode/intervention_rate",
    "environment/episode/intervention_steps": "episode/intervention_steps",
    "environment/episode_success": "episode/is_success",
    "environment/episode_failure": "episode/is_failure",
    "environment/time_limit_reached": "termination/is_time_limit",
    "environment/time_limit_failure": "termination/is_time_limit_failure",
    "environment/keyboard_terminated": "termination/is_keyboard_stop",
    "environment/keyboard_terminated_failure": "termination/is_keyboard_stop_failure",
    "environment/manual_success": "label/manual_success",
    "environment/manual_failure": "label/manual_failure",
    "critic/critic_loss": "train/critic/loss",
    "critic/predicted_qs": "train/critic/predicted_q_mean",
    "critic/target_qs": "train/critic/target_q_mean",
    "critic/rewards": "train/critic/batch_reward_mean",
    "grasp_critic/grasp_critic_loss": "train/gripper_critic/loss",
    "grasp_critic/predicted_grasp_qs": "train/gripper_critic/predicted_q_mean",
    "grasp_critic/target_grasp_qs": "train/gripper_critic/target_q_mean",
    "grasp_critic/grasp_rewards": "train/gripper_critic/batch_reward_mean",
    "actor/actor_loss": "train/actor/loss",
    "actor/temperature": "train/entropy_temperature/value",
    "actor/entropy": "train/actor/entropy_estimate",
    "temperature/temperature_loss": "train/entropy_temperature/loss",
}

_TIMER_KEY_RENAMES = {
    "sample_actions": "perf/actor/action_sampling_sec",
    "step_env": "perf/actor/env_step_sec",
    "total": "perf/actor/loop_sec",
    "sample_replay_buffer": "perf/learner/replay_sample_sec",
    "train_critics": "perf/learner/critic_update_sec",
    "train": "perf/learner/update_sec",
}

_LEARNING_RATE_KEY_RENAMES = {
    "actor_lr": "train/lr/actor",
    "critic_lr": "train/lr/critic",
    "grasp_critic_lr": "train/lr/gripper_critic",
    "temperature_lr": "train/lr/entropy_temperature",
}

_DROPPED_LOG_KEYS = {
    "environment/succeed",
}


def _recursive_flatten_dict(d: dict):
    keys, values = [], []
    for key, value in d.items():
        if isinstance(value, dict):
            sub_keys, sub_values = _recursive_flatten_dict(value)
            keys += [f"{key}/{k}" for k in sub_keys]
            values += sub_values
        else:
            keys.append(key)
            values.append(value)
    return keys, values


def _normalize_flattened_log_key(key: str):
    if key in _DROPPED_LOG_KEYS:
        return None

    if key.startswith("environment/original_state_obs/"):
        return None

    if key.startswith("timer/"):
        timer_key = key[len("timer/") :]
        return _TIMER_KEY_RENAMES.get(timer_key, f"perf/{timer_key}_sec")

    if key.startswith("bc/"):
        bc_key = key[len("bc/") :]
        if bc_key == "actor_loss":
            bc_key = "loss"
        return f"train/bc/{bc_key}"

    if key in _LEARNING_RATE_KEY_RENAMES:
        return _LEARNING_RATE_KEY_RENAMES[key]

    return _EXPLICIT_LOG_KEY_RENAMES.get(key, key)


class WandBLogger(object):
    @staticmethod
    def get_default_config():
        config = ml_collections.ConfigDict()
        config.project = "serl_launcher"  # WandB Project Name
        config.entity = ml_collections.config_dict.FieldReference(None, field_type=str)
        # Which entity to log as (default: your own user)
        config.exp_descriptor = ""  # Run name (doesn't have to be unique)
        # Unique identifier for run (will be automatically generated unless
        # provided)
        config.unique_identifier = ""
        config.group = None
        return config

    def __init__(
        self,
        wandb_config,
        variant,
        wandb_output_dir=None,
        debug=False,
    ):
        self.config = wandb_config
        if self.config.unique_identifier == "":
            self.config.unique_identifier = datetime.datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

        self.config.experiment_id = (
            self.experiment_id
        ) = f"{self.config.exp_descriptor}_{self.config.unique_identifier}"  # NOQA
        if wandb_output_dir is None:
            wandb_output_dir = os.environ.get("HIL_SERL_WANDB_DIR") or os.environ.get(
                "WANDB_DIR"
            )
        if wandb_output_dir is None:
            wandb_output_dir = tempfile.mkdtemp()
        else:
            wandb_output_dir = os.path.expanduser(wandb_output_dir)
            os.makedirs(wandb_output_dir, exist_ok=True)

        self._variant = copy(variant)

        if "hostname" not in self._variant:
            self._variant["hostname"] = gethostname()

        if debug:
            mode = "disabled"
        else:
            mode = "online"

        # Allow per-shell overrides on shared hosts without relying on the
        # shared account's global W&B login state.
        entity = self.config.entity or os.environ.get("WANDB_ENTITY")
        if entity is not None:
            self.config.entity = entity

        api_key = os.environ.get("WANDB_API_KEY")
        print(self.config)
        if api_key and mode == "online":
            wandb.login(key=api_key, relogin=True)
            print("wandb: Explicit relogin requested from WANDB_API_KEY.")

        self.run = wandb.init(
            config=self._variant,
            project=self.config.project,
            entity=entity,
            group=self.config.group,
            tags=self.config.tag,
            dir=wandb_output_dir,
            id=self.config.experiment_id,
            save_code=True,
            mode=mode,
        )

        if flags.FLAGS.is_parsed():
            flag_dict = {k: getattr(flags.FLAGS, k) for k in flags.FLAGS}
        else:
            flag_dict = {}
        for k in flag_dict:
            if isinstance(flag_dict[k], ml_collections.ConfigDict):
                flag_dict[k] = flag_dict[k].to_dict()
        wandb.config.update(flag_dict)

    def log(self, data: dict, step: int = None):
        flat_keys, flat_values = _recursive_flatten_dict(data)
        normalized_data = {}
        for key, value in zip(flat_keys, flat_values):
            normalized_key = _normalize_flattened_log_key(key)
            if normalized_key is None:
                continue
            normalized_data[normalized_key] = value
        data = normalized_data
        wandb.log(data, step=step)
