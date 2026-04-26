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


def _load_task_classes(exp_name: str):
    if exp_name not in TASK_SPECS:
        raise ValueError(
            f"Unsupported exp_name `{exp_name}`. Choose from {sorted(TASK_SPECS)}."
        )

    config_module_path, config_name, wrapper_module_path, env_name = TASK_SPECS[exp_name]
    config_module = import_module(config_module_path)
    wrapper_module = import_module(wrapper_module_path)
    return getattr(config_module, config_name), getattr(wrapper_module, env_name)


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


def _resolve_reset_gripper_state(config, override: str):
    configured = getattr(config, "RESET_GRIPPER_STATE", None)
    if override == "config":
        return configured
    if override == "keep":
        return None
    return override


def _classify_gripper_state(robot_env) -> tuple[float, str]:
    scalar = float(np.asarray(robot_env.curr_gripper_pos).reshape(-1)[0])
    if hasattr(robot_env, "gripper_is_open") and robot_env.gripper_is_open():
        return scalar, "open"
    if hasattr(robot_env, "gripper_is_closed") and robot_env.gripper_is_closed():
        return scalar, "closed"
    return scalar, "intermediate"


def _print_gripper_state(robot_env, prefix: str) -> None:
    robot_env._update_currpos()
    scalar, label = _classify_gripper_state(robot_env)
    print(
        f"{prefix} gripper_pose="
        f"{np.array2string(robot_env.curr_gripper_pos, precision=4, suppress_small=True)} "
        f"scalar={scalar:.4f} state={label}"
    )


def build_env(exp_name: str, server_url: str | None, reset_gripper_state_override: str):
    base_config_cls, base_env_cls = _load_task_classes(exp_name)
    config = base_config_cls()
    config.DISPLAY_IMAGE = False
    if server_url is not None:
        config.SERVER_URL = server_url

    configured_state = getattr(config, "RESET_GRIPPER_STATE", None)
    effective_state = _resolve_reset_gripper_state(config, reset_gripper_state_override)
    config.RESET_GRIPPER_STATE = effective_state

    zero_image_env_cls = _make_zero_image_env(base_env_cls)
    robot_env = zero_image_env_cls(fake_env=False, save_video=False, config=config)
    return robot_env, configured_state, effective_state


def main():
    parser = argparse.ArgumentParser(
        description="单独验证任务 reset 后夹爪默认开/合状态的脚本。"
    )
    parser.add_argument(
        "--exp_name",
        default="insert_the_stick",
        choices=sorted(TASK_SPECS),
        help="要测试的任务名。",
    )
    parser.add_argument("--server_url", default=None, help="覆盖默认 Flask server 地址。")
    parser.add_argument(
        "--reset_gripper_state",
        default="config",
        choices=("config", "open", "closed", "keep"),
        help="本次测试使用的 reset 后夹爪目标状态。config=沿用任务配置，keep=不改夹爪。",
    )
    parser.add_argument(
        "--gripper_only",
        action="store_true",
        help="不做任务 reset，只在当前位置测试一次夹爪开/合。",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="重复测试多少轮。",
    )
    parser.add_argument(
        "--sleep_after_action",
        type=float,
        default=0.5,
        help="每轮测试后额外等待多少秒，方便观察物理动作。",
    )
    args = parser.parse_args()

    robot_env, configured_state, effective_state = build_env(
        args.exp_name,
        args.server_url,
        args.reset_gripper_state,
    )

    print("启动 reset gripper state 测试脚本")
    print(f"repo_root: {REPO_ROOT}")
    print(f"任务: {args.exp_name}")
    print(f"任务配置里的 RESET_GRIPPER_STATE: {configured_state}")
    print(f"本次测试生效的 RESET_GRIPPER_STATE: {effective_state}")
    print(f"模式: {'gripper_only' if args.gripper_only else 'task_reset'}")
    print(f"repeat: {args.repeat}")

    try:
        for run_idx in range(args.repeat):
            print(f"\n[run {run_idx + 1}/{args.repeat}]")
            _print_gripper_state(robot_env, prefix="before")

            if args.gripper_only:
                reached = robot_env.apply_reset_gripper_state(
                    state=effective_state,
                    verbose=True,
                )
                print(f"gripper_only reached={reached}")
            else:
                _, info = robot_env.reset()
                print(f"reset info: {info}")

            _print_gripper_state(robot_env, prefix="after ")

            if args.sleep_after_action > 0:
                print(f"等待 {args.sleep_after_action:.2f}s 观察夹爪状态...")
                time.sleep(args.sleep_after_action)
    finally:
        robot_env.close()


if __name__ == "__main__":
    main()
