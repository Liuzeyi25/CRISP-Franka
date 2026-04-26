import warnings
from abc import abstractmethod
from pathlib import Path
from typing import List

class DefaultTrainingConfig:
    """Default training configuration. """

    agent: str = "drq"
    max_traj_length: int = 100
    batch_size: int = 256
    cta_ratio: int = 2
    discount: float = 0.97

    max_steps: int = 1000000
    replay_buffer_capacity: int = 200000

    random_steps: int = 0
    training_starts: int = 100
    steps_per_update: int = 50

    actor_client_timeout_ms: int = 500
    actor_update_interval_sec: float = 0.1
    actor_io_poll_interval_sec: float = 0.05
    actor_env_stats_queue_size: int = 32

    log_period: int = 10
    eval_period: int = 2000

    # "resnet" for ResNet10 from scratch and "resnet-pretrained" for frozen ResNet10 with pretrained weights
    encoder_type: str = "resnet-pretrained"
    demo_path: str = None
    checkpoint_period: int = 0
    buffer_period: int = 0
    online_rollout_save_interval_steps: int = 1000
    online_rollout_save_interval_minutes: int = 10
    checkpoint_save_interval_steps: int = 1000
    checkpoint_save_interval_minutes: int = 10

    eval_checkpoint_step: int = 0
    eval_n_trajs: int = 5

    image_keys: List[str] = None
    classifier_keys: List[str] = None
    proprio_keys: List[str] = None
    reward_mode: str = "manual_keyboard"
    success_key: str = "space"
    failure_key: str = "f"
    inter_episode_pause_sec: float = 0.0
    
    # "single-arm-learned-gripper", "dual-arm-learned-gripper" for with learned gripper, 
    # "single-arm-fixed-gripper", "dual-arm-fixed-gripper" for without learned gripper (i.e. pregrasped)
    setup_mode: str = "single-arm-fixed-gripper"

    @abstractmethod
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        raise NotImplementedError

    def uses_classifier_reward(self) -> bool:
        return self.reward_mode == "classifier" and self.classifier_keys is not None

    def gripper_episode_mode(self) -> str:
        if self.setup_mode in (
            "single-arm-fixed-gripper",
            "dual-arm-fixed-gripper",
        ):
            return "fixed"
        if self.setup_mode in (
            "single-arm-learned-gripper",
            "dual-arm-learned-gripper",
        ):
            return "learned"
        raise NotImplementedError(f"Unknown setup mode: {self.setup_mode}")

    def is_fixed_gripper_episode(self) -> bool:
        return self.gripper_episode_mode() == "fixed"

    def uses_learned_gripper(self) -> bool:
        return self.gripper_episode_mode() == "learned"

    def spacemouse_gripper_enabled(self) -> bool:
        return not self.is_fixed_gripper_episode()

    def wrap_reward_env(self, env, fake_env=False, classifier=False):
        if fake_env or self.uses_classifier_reward():
            return env

        if classifier:
            module_parts = self.__class__.__module__.split(".")
            exp_name = module_parts[-2] if len(module_parts) >= 2 else self.__class__.__name__
            warnings.warn(
                f"`{exp_name}` ignores `classifier=True` and uses manual success/failure "
                f"labeling instead. Use {self.success_key.upper()} to mark success and "
                f"{self.failure_key.upper()} to mark failure/reset.",
                stacklevel=2,
            )

        from franka_env.envs.wrappers import KeyboardSuccessWrapper

        return KeyboardSuccessWrapper(
            env,
            success_key=self.success_key,
            failure_key=self.failure_key,
        )

    def task_name(self) -> str:
        module_parts = self.__class__.__module__.split(".")
        return module_parts[-2] if len(module_parts) >= 2 else self.__class__.__name__

    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def task_root(self) -> Path:
        return self.repo_root() / self.task_name()

    def datasets_root(self) -> Path:
        return self.task_root() / "datasets"

    def offline_demo_root(self) -> Path:
        return self.datasets_root() / "offline_demos"

    def online_rollouts_root(self) -> Path:
        return self.task_root() / "online_rollouts"

    def checkpoints_root(self) -> Path:
        return self.task_root() / "checkpoints"

    def logs_root(self) -> Path:
        return self.task_root() / "logs"

    def wandb_root(self) -> Path:
        return self.task_root() / "wandb"
    
    @abstractmethod
    def process_demos(self, demo):
        raise NotImplementedError
    
