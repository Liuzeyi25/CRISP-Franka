#!/usr/bin/env python3

import argparse
from collections import OrderedDict
from importlib import import_module
from pathlib import Path
import sys
import time

import numpy as np


TASK_SPECS = {
    "insert_the_stick": (
        "experiments.insert_the_stick.config",
        "EnvConfig",
        "experiments.insert_the_stick.wrapper",
        "InsertTheStickEnv",
    ),
}


def _add_repo_package_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    for package_root in ("examples", "serl_robot_infra", "serl_launcher"):
        path = repo_root / package_root
        path_str = str(path)
        if path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


REPO_ROOT = _add_repo_package_paths()

from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import (
    FixedGripperEnv,
    Quat2EulerWrapper,
    SpacemouseIntervention,
)


def _load_task_classes(exp_name: str):
    if exp_name not in TASK_SPECS:
        raise ValueError(
            f"Unsupported exp_name `{exp_name}`. Choose from {sorted(TASK_SPECS)}."
        )

    config_module_path, config_name, wrapper_module_path, env_name = TASK_SPECS[exp_name]
    config_module = import_module(config_module_path)
    wrapper_module = import_module(wrapper_module_path)
    return (
        getattr(config_module, config_name),
        getattr(config_module, "TrainConfig"),
        getattr(wrapper_module, env_name),
    )


def _make_zero_image_env(base_env_cls):
    class ZeroImageEnv(base_env_cls):
        def init_cameras(self, name_serial_dict=None):
            self.cap = OrderedDict()

        def get_im(self):
            return {
                key: np.zeros(space.shape, dtype=space.dtype)
                for key, space in self.observation_space["images"].spaces.items()
            }

        def close_cameras(self):
            return

    return ZeroImageEnv


def _make_hold_only_env(zero_image_env_cls):
    class HoldOnlyZeroImageEnv(zero_image_env_cls):
        def reset(self, **kwargs):
            self._recover()
            self._update_currpos()
            self.curr_path_length = 0
            self.terminate = False
            obs = self._get_obs()
            return obs, {"succeed": False, "mode": "hold_only"}

    return HoldOnlyZeroImageEnv


def build_env(exp_name: str, server_url: str | None, task_reset: bool):
    base_config_cls, train_config_cls, base_env_cls = _load_task_classes(exp_name)
    config = base_config_cls()
    train_config = train_config_cls()
    config.DISPLAY_IMAGE = False
    if server_url is not None:
        config.SERVER_URL = server_url

    zero_image_env_cls = _make_zero_image_env(base_env_cls)
    env_cls = zero_image_env_cls if task_reset else _make_hold_only_env(zero_image_env_cls)
    robot_env = env_cls(fake_env=False, save_video=False, config=config)
    env = robot_env
    if train_config.is_fixed_gripper_episode():
        env = FixedGripperEnv(env)
    env = SpacemouseIntervention(
        env,
        gripper_enabled=train_config.spacemouse_gripper_enabled(),
    )
    env = RelativeFrame(env)
    env = Quat2EulerWrapper(env)
    return robot_env, env, train_config


def format_pose(pose: np.ndarray) -> str:
    return np.array2string(np.asarray(pose), precision=4, suppress_small=True)


def main():
    parser = argparse.ArgumentParser(
        description="无相机 SpaceMouse 人控脚本。直接用 SpaceMouse 控制当前 HIL-SERL 机器人环境。"
    )
    parser.add_argument(
        "--exp_name",
        default="insert_the_stick",
        choices=sorted(TASK_SPECS),
        help="选择要测试的任务环境。",
    )
    parser.add_argument("--server_url", default=None, help="覆盖默认 Flask server 地址。")
    parser.add_argument(
        "--task_reset",
        action="store_true",
        help="启动时执行任务原始 reset。注意：这会移动机械臂并操作夹爪。",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="最多执行多少个 step。0 表示一直运行到 Ctrl-C。",
    )
    parser.add_argument(
        "--print_every",
        type=int,
        default=10,
        help="每多少步打印一次状态。",
    )
    parser.add_argument(
        "--sleep_after_reset",
        type=float,
        default=0.0,
        help="reset 完成后额外等待秒数。",
    )
    args = parser.parse_args()

    print("启动无相机 SpaceMouse 人控脚本")
    print(f"repo_root: {REPO_ROOT}")
    print(f"任务: {args.exp_name}")
    print(f"task_reset: {args.task_reset}")
    print(f"max_steps: {args.max_steps}")
    print(f"print_every: {args.print_every}")
    print("")
    robot_env, env, train_config = build_env(args.exp_name, args.server_url, args.task_reset)
    print(f"episode_gripper_mode: {train_config.gripper_episode_mode()}")
    print(f"reset_gripper_state: {getattr(robot_env.config, 'RESET_GRIPPER_STATE', None)}")
    print("控制说明:")
    print("  SpaceMouse 平移/旋转控制末端位姿")
    if train_config.spacemouse_gripper_enabled():
        print("  左键: 关夹爪")
        print("  右键: 开夹爪")
    else:
        print("  左/右键: 当前任务每个 episode 的夹爪固定，已禁用夹爪控制")
    print("  Ctrl-C: 退出脚本")

    try:
        if args.task_reset:
            print("\n[1/2] 执行任务 reset...")
        else:
            print("\n[1/2] 执行 hold-only reset，不做任务动作...")
        obs, info = env.reset()
        print(f"reset info: {info}")
        print(f"当前 tcp_pose(相对框架, xyz+rpy): {format_pose(obs['state']['tcp_pose'])}")
        print(f"当前 tcp_vel: {format_pose(obs['state']['tcp_vel'])}")
        print(f"当前 gripper pose: {format_pose(robot_env.curr_gripper_pos)}")

        if args.sleep_after_reset > 0:
            print(f"额外等待 {args.sleep_after_reset:.2f}s")
            time.sleep(args.sleep_after_reset)

        print("\n[2/2] 开始 SpaceMouse 控制...")
        print("如果你不动 SpaceMouse，机器人会保持当前状态。")

        step_idx = 0
        last_action = np.zeros(env.action_space.shape, dtype=np.float32)

        while True:
            zero_action = np.zeros(env.action_space.shape, dtype=np.float32)
            obs, reward, done, truncated, info = env.step(zero_action)

            action = info.get("intervene_action", zero_action)
            left = info.get("left", False)
            right = info.get("right", False)

            should_print = (
                step_idx == 0
                or np.linalg.norm(action - last_action) > 1e-4
                or left
                or right
                or step_idx % max(1, args.print_every) == 0
            )
            if should_print:
                print(
                    f"step={step_idx:05d} "
                    f"action={format_pose(action)} "
                    f"tcp_pose={format_pose(obs['state']['tcp_pose'])} "
                    f"gripper={format_pose(robot_env.curr_gripper_pos)} "
                    f"reward={reward} done={done} left={left} right={right}"
                )

            last_action = action.copy()
            step_idx += 1

            if done or truncated:
                print("环境结束，停止控制。")
                break
            if args.max_steps > 0 and step_idx >= args.max_steps:
                print("达到 max_steps，停止控制。")
                break

    except KeyboardInterrupt:
        print("\n收到 Ctrl-C，结束 SpaceMouse 控制。")
    finally:
        env.close()


if __name__ == "__main__":
    main()
