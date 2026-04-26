#!/usr/bin/env python3

import argparse
from collections import OrderedDict
from pathlib import Path
import sys
import time

import numpy as np


def _add_repo_package_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    for package_root in ("serl_robot_infra", "serl_launcher"):
        path = repo_root / package_root
        path_str = str(path)
        if path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


REPO_ROOT = _add_repo_package_paths()

from experiments.insert_the_stick.config import EnvConfig as InsertTheStickEnvConfig
from experiments.insert_the_stick.config import TrainConfig as InsertTheStickTrainConfig
from experiments.insert_the_stick.wrapper import InsertTheStickEnv
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import FixedGripperEnv, Quat2EulerWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper


class NoCameraInsertTheStickEnvConfig(InsertTheStickEnvConfig):
    DISPLAY_IMAGE = False


class ZeroImageInsertTheStickEnv(InsertTheStickEnv):
    def init_cameras(self, name_serial_dict=None):
        self.cap = OrderedDict()

    def get_im(self):
        return {
            key: np.zeros(space.shape, dtype=space.dtype)
            for key, space in self.observation_space["images"].spaces.items()
        }

    def close_cameras(self):
        return


class HoldOnlyZeroImageInsertTheStickEnv(ZeroImageInsertTheStickEnv):
    def reset(self, **kwargs):
        self._recover()
        self._update_currpos()
        self.curr_path_length = 0
        self.terminate = False
        obs = self._get_obs()
        return obs, {"succeed": False, "mode": "hold_only"}


def build_env(server_url: str | None, task_reset: bool):
    config = NoCameraInsertTheStickEnvConfig()
    if server_url is not None:
        config.SERVER_URL = server_url

    train_config = InsertTheStickTrainConfig()
    env_cls = (
        ZeroImageInsertTheStickEnv
        if task_reset
        else HoldOnlyZeroImageInsertTheStickEnv
    )
    robot_env = env_cls(fake_env=False, save_video=False, config=config)
    env = robot_env
    if train_config.is_fixed_gripper_episode():
        env = FixedGripperEnv(env)
    env = RelativeFrame(env)
    env = Quat2EulerWrapper(env)
    env = SERLObsWrapper(env, proprio_keys=train_config.proprio_keys)
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
    return robot_env, env, train_config


def build_action(
    step_idx: int,
    motion_scale: float,
    gripper_test: bool,
    action_dim: int,
) -> np.ndarray:
    action = np.zeros(action_dim, dtype=np.float32)
    motion_pattern = (
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32),
    )
    if motion_scale > 0.0:
        action[:6] = motion_pattern[step_idx % len(motion_pattern)] * motion_scale

    if gripper_test and action_dim >= 7:
        if step_idx % 6 == 2:
            action[6] = -1.0
        elif step_idx % 6 == 5:
            action[6] = 1.0

    return action


def summarize_obs(obs):
    print("观测检查:")
    print(f"  state shape: {obs['state'].shape}, dtype={obs['state'].dtype}")
    image_keys = [key for key in obs.keys() if key != "state"]
    print(f"  image keys: {image_keys}")
    for key in image_keys:
        print(
            f"  {key}: shape={obs[key].shape}, dtype={obs[key].dtype}, sum={int(obs[key].sum())}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="无相机的 Franka/HIL-SERL 自检脚本。保留真实机器人与 server 通路，图像改为全零。"
    )
    parser.add_argument("--server_url", default=None, help="覆盖默认 Flask server 地址。")
    parser.add_argument("--steps", type=int, default=10, help="reset 后执行多少步。")
    parser.add_argument(
        "--task_reset",
        action="store_true",
        help="显式执行 insert_the_stick 任务的原始 reset。注意：这会移动机械臂并操作夹爪。",
    )
    parser.add_argument(
        "--motion_scale",
        type=float,
        default=0.0,
        help="动作幅度，范围建议 0.0 到 0.05。默认 0，只验证 reset 和通信。",
    )
    parser.add_argument(
        "--gripper_test",
        action="store_true",
        help="是否周期性测试开合夹爪。",
    )
    parser.add_argument(
        "--sleep_after_reset",
        type=float,
        default=0.0,
        help="reset 完成后额外等待秒数。",
    )
    args = parser.parse_args()

    print("启动无相机机器人自检脚本")
    print(f"repo_root: {REPO_ROOT}")
    print("任务: insert_the_stick")
    print(f"steps: {args.steps}")
    print(f"task_reset: {args.task_reset}")
    print(f"motion_scale: {args.motion_scale}")
    print(f"gripper_test: {args.gripper_test}")

    robot_env, env, train_config = build_env(args.server_url, args.task_reset)
    print(f"episode_gripper_mode: {train_config.gripper_episode_mode()}")
    print(f"reset_gripper_state: {getattr(robot_env.config, 'RESET_GRIPPER_STATE', None)}")
    if args.gripper_test and train_config.is_fixed_gripper_episode():
        print("当前任务的夹爪在每个 episode 内固定，忽略 --gripper_test。")

    try:
        if args.task_reset:
            print("\n[1/3] 执行任务 reset，验证 insert_the_stick 全流程通路...")
        else:
            print("\n[1/3] 执行 hold-only reset，只验证 server / 状态 / 零图观测，不做任务动作...")
        obs, info = env.reset()
        print(f"reset info: {info}")
        summarize_obs(obs)
        print(f"当前 tcp pose: {np.array2string(robot_env.currpos, precision=4)}")
        print(f"当前 gripper pose: {np.array2string(robot_env.curr_gripper_pos, precision=4)}")

        if args.sleep_after_reset > 0:
            print(f"额外等待 {args.sleep_after_reset:.2f}s")
            time.sleep(args.sleep_after_reset)

        print("\n[2/3] 开始 step 测试...")
        for step_idx in range(args.steps):
            action = build_action(
                step_idx,
                args.motion_scale,
                args.gripper_test,
                env.action_space.shape[0],
            )
            obs, reward, done, truncated, info = env.step(action)
            print(
                f"step={step_idx:03d} action={np.array2string(action, precision=3)} "
                f"reward={reward} done={done} truncated={truncated} "
                f"tcp_xyz={np.array2string(robot_env.currpos[:3], precision=4)} "
                f"gripper={np.array2string(robot_env.curr_gripper_pos, precision=4)}"
            )
            if step_idx == 0:
                summarize_obs(obs)
            if done or truncated:
                print("环境提前结束，停止 step 测试。")
                break

        print("\n[3/3] 自检完成。")
        print("如果 reset 和 step 都能正常跑通，说明相机之外的机器人主链路基本是通的。")
    finally:
        env.close()


if __name__ == "__main__":
    main()
