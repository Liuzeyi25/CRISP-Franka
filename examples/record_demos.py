import os
from pathlib import Path
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time
import requests

from grasp_penalty import DEFAULT_GRASP_PENALTY, ensure_grasp_penalty

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_boolean(
    "debug_spacemouse",
    False,
    "Print SpaceMouse/gripper debug info during demo collection.",
)
flags.DEFINE_integer(
    "debug_every",
    100,
    "Print debug info every N steps when --debug_spacemouse is enabled.",
)
flags.DEFINE_boolean(
    "open_gripper_on_reset",
    True,
    "Legacy fallback: for learned-gripper tasks that do not define RESET_GRIPPER_STATE, "
    "send an open-gripper command after each reset.",
)
flags.DEFINE_boolean(
    "manual_success",
    False,
    "Legacy fallback for tasks that do not expose success via the environment.",
)
flags.DEFINE_float(
    "inter_episode_pause_sec",
    -1.0,
    "Minimum wall-clock seconds from one demo ending to the next demo starting. "
    "Negative values fall back to the experiment config.",
)

success_key = False
success_key_name = "space"


def _format_array(value):
    return np.array2string(np.asarray(value), precision=4, suppress_small=True)


def _extract_gripper_pose(info, obs):
    original_state = info.get("original_state_obs", {})
    if isinstance(original_state, dict) and "gripper_pose" in original_state:
        return np.asarray(original_state["gripper_pose"])
    if isinstance(obs, dict) and "state" in obs:
        state = np.asarray(obs["state"])
        if state.size > 0:
            return np.asarray([state.reshape(-1)[-1]])
    return None


def _unwrap_env(env):
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        current = current.env
    return current


def _make_trajectory_pbar(trajectory_index: int, max_steps: int | None):
    total = max_steps if isinstance(max_steps, int) and max_steps > 0 else None
    return tqdm(
        total=total,
        desc=f"Demo {trajectory_index}",
        leave=True,
        position=1,
    )


def _configured_reset_gripper_state(robot_env):
    raw_state = getattr(getattr(robot_env, "config", None), "RESET_GRIPPER_STATE", None)
    normalizer = getattr(robot_env, "normalize_gripper_state", None)
    if callable(normalizer):
        try:
            return normalizer(raw_state)
        except ValueError as exc:
            print(f"Warning: invalid RESET_GRIPPER_STATE={raw_state!r} ({exc}).")
            return None

    if raw_state is None:
        return None
    normalized = str(raw_state).strip().lower()
    if normalized in ("", "keep", "none", "null"):
        return None
    if normalized in ("open", "opened"):
        return "open"
    if normalized in ("close", "closed"):
        return "closed"
    print(f"Warning: unsupported RESET_GRIPPER_STATE={raw_state!r}; ignoring.")
    return None


def _handle_post_reset_gripper_state(env, config):
    robot_env = _unwrap_env(env)
    configured_state = _configured_reset_gripper_state(robot_env)
    if configured_state is not None:
        gripper_pos = getattr(robot_env, "curr_gripper_pos", None)
        reached = None
        if configured_state == "open" and hasattr(robot_env, "gripper_is_open"):
            reached = bool(robot_env.gripper_is_open())
        elif configured_state == "closed" and hasattr(robot_env, "gripper_is_closed"):
            reached = bool(robot_env.gripper_is_closed())
        print(
            "Task reset gripper state: "
            f"{configured_state}, reached={reached}, "
            f"current gripper_pos={_format_array(gripper_pos) if gripper_pos is not None else 'unknown'}"
        )
        return

    if not FLAGS.open_gripper_on_reset:
        return
    if not config.uses_learned_gripper():
        return

    robot_env = _unwrap_env(env)
    server_url = getattr(robot_env, "url", None)
    if server_url is None:
        print("Warning: could not find robot server URL to open gripper after reset.")
        return

    try:
        requests.post(server_url + "open_gripper", timeout=2.0)
        deadline = time.time() + 4.0
        gripper_pos = None
        while time.time() < deadline:
            if hasattr(robot_env, "_update_currpos"):
                robot_env._update_currpos()
            gripper_pos = getattr(robot_env, "curr_gripper_pos", None)
            if gripper_pos is not None and float(np.asarray(gripper_pos).reshape(-1)[0]) >= 0.95:
                break
            time.sleep(0.05)
        print(
            "Opened gripper after reset. "
            f"current gripper_pos={_format_array(gripper_pos) if gripper_pos is not None else 'unknown'}"
        )
    except Exception as exc:
        print(f"Warning: failed to open gripper after reset ({exc}).")


def _enter_experiment_dir(exp_name: str) -> Path:
    exp_dir = Path(__file__).resolve().parent / "experiments" / exp_name
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
    os.chdir(exp_dir)
    return exp_dir


def _ensure_classifier_ckpt_exists(exp_dir: Path) -> None:
    ckpt_dir = exp_dir / "classifier_ckpt"
    has_checkpoint = ckpt_dir.is_dir() and any(ckpt_dir.iterdir())
    if has_checkpoint:
        return

    raise FileNotFoundError(
        "Reward classifier checkpoint not found. "
        f"Expected files under {ckpt_dir}. "
        "In the current checkout, the maintained workflow is manual keyboard reward. "
        "For `insert_the_stick`, record demos directly and mark success with SPACE / failure with f. "
        "Only use classifier reward here if you intentionally provide a compatible task-specific "
        "`classifier_ckpt` directory."
    )


def _offline_demo_dir(config) -> Path:
    demo_dir = config.offline_demo_root()
    demo_dir.mkdir(parents=True, exist_ok=True)
    return demo_dir


def _on_press(key):
    global success_key
    try:
        key_str = str(key)
        if success_key_name == "space" and key_str == "Key.space":
            success_key = True
        elif success_key_name != "space" and (
            getattr(key, "char", None) or ""
        ).lower() == success_key_name:
            success_key = True
    except AttributeError:
        pass


def _start_manual_success_listener(success_key_label: str):
    global success_key_name
    success_key_name = success_key_label.lower()
    try:
        from pynput import keyboard
    except Exception as exc:
        print(
            "Warning: manual_success keyboard listener unavailable "
            f"({exc}). Falling back to any environment-provided `info[\"succeed\"]` signal."
        )
        return None

    listener = keyboard.Listener(on_press=_on_press)
    listener.start()
    return listener


def _resolve_inter_episode_pause_sec(config) -> float:
    if FLAGS.inter_episode_pause_sec >= 0.0:
        return float(FLAGS.inter_episode_pause_sec)
    return float(getattr(config, "inter_episode_pause_sec", 0.0))


def _sleep_until_next_episode_window(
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


def _uses_learned_gripper(config) -> bool:
    return bool(config.uses_learned_gripper())


def _grasp_penalty_value(config) -> float:
    return float(getattr(config, "grasp_penalty_value", DEFAULT_GRASP_PENALTY))


def _annotate_saved_demo_trajectory(
    trajectory: list[dict],
    *,
    gamma: float,
    episode_success: bool,
) -> None:
    for transition in trajectory:
        reward = float(transition.get("rewards", 0.0))
        done = bool(transition.get("dones", False))
        transition["reward"] = reward
        transition["done"] = done
        transition["is_human_intervented"] = bool(
            transition.get("is_human_intervented", True)
        )
        transition["success"] = bool(episode_success)
        transition["failure"] = bool(not episode_success)

    running_return = 0.0
    for transition in reversed(trajectory):
        running_return = float(transition["reward"]) + float(gamma) * running_return * (
            1.0 - float(transition["done"])
        )
        transition["mc_return"] = float(running_return)


def main(_):
    global success_key
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    exp_dir = _enter_experiment_dir(FLAGS.exp_name)
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    offline_demo_dir = _offline_demo_dir(config)
    inter_episode_pause_sec = _resolve_inter_episode_pause_sec(config)
    uses_classifier_reward = config.uses_classifier_reward()
    manual_reward_mode = not uses_classifier_reward
    use_local_manual_success = FLAGS.manual_success and not manual_reward_mode
    discount = float(getattr(config, "discount", 1.0))

    print(f"Experiment: {FLAGS.exp_name}")
    print(f"working_dir: {exp_dir}")
    print(f"offline_demo_dir: {offline_demo_dir}")
    print(f"setup_mode: {config.setup_mode}")
    print(f"inter_episode_pause_sec: {inter_episode_pause_sec:.2f}")
    if manual_reward_mode:
        print(
            "reward_mode: manual keyboard labeling "
            f"({config.success_key.upper()}=success, {config.failure_key.upper()}=failure/reset)"
        )
    elif use_local_manual_success:
        print(
            "manual_success: enabled "
            f"(press {config.success_key.upper()} during a successful trajectory)"
        )
    if config.is_fixed_gripper_episode():
        print(
            "Warning: this experiment uses a fixed-gripper setup. "
            "SpaceMouse translation/rotation will work, but open/close gripper "
            "commands are intentionally disabled by the environment wrappers."
        )
    print(
        "episode_gripper_mode: "
        f"{config.gripper_episode_mode()} "
        f"(spacemouse_gripper_enabled={config.spacemouse_gripper_enabled()})"
    )

    if uses_classifier_reward:
        _ensure_classifier_ckpt_exists(exp_dir)

    listener = (
        _start_manual_success_listener(config.success_key)
        if use_local_manual_success
        else None
    )

    env = None
    try:
        env = config.get_environment(
            fake_env=False,
            save_video=False,
            classifier=uses_classifier_reward,
        )
        print(f"action_space.shape: {env.action_space.shape}")

        obs, info = env.reset()
        _handle_post_reset_gripper_state(env, config)
        print("Reset done")
        transitions = []
        success_count = 0
        success_needed = FLAGS.successes_needed
        success_pbar = tqdm(
            total=success_needed,
            desc="Successful trajectories",
            position=0,
        )
        trajectory = []
        returns = 0
        trajectory_marked_success = False
        robot_env = _unwrap_env(env)
        max_steps = getattr(robot_env, "max_episode_length", None)
        current_demo_index = success_count + 1
        trajectory_pbar = _make_trajectory_pbar(current_demo_index, max_steps)

        while success_count < success_needed:
            actions = np.zeros(env.action_space.sample().shape)
            next_obs, rew, done, truncated, info = env.step(actions)
            episode_terminal = bool(done or truncated)
            returns += rew
            trajectory_pbar.update(1)
            if "intervene_action" in info:
                actions = info["intervene_action"]

            if use_local_manual_success and success_key:
                trajectory_marked_success = True
                success_key = False

            if FLAGS.debug_spacemouse:
                step_idx = len(trajectory)
                left = info.get("left", False)
                right = info.get("right", False)
                intervene_action = info.get("intervene_action")
                gripper_pose = _extract_gripper_pose(info, next_obs)
                should_print = (
                    step_idx == 0
                    or left
                    or right
                    or intervene_action is not None
                    or step_idx % max(1, FLAGS.debug_every) == 0
                )
                if should_print:
                    gripper_action = None
                    if intervene_action is not None:
                        intervene_action = np.asarray(intervene_action)
                        if intervene_action.size > 0:
                            gripper_action = intervene_action.reshape(-1)[-1]
                    print(
                        "[debug] "
                        f"step={step_idx:04d} "
                        f"left={left} right={right} "
                        f"action_shape={np.shape(actions)} "
                        f"gripper_action={gripper_action} "
                        f"gripper_pose={_format_array(gripper_pose) if gripper_pose is not None else 'None'} "
                        f"intervene_action={_format_array(intervene_action) if intervene_action is not None else 'None'}"
                    )

            transition_info = copy.deepcopy(info)
            transition = copy.deepcopy(
                dict(
                    observations=obs,
                    actions=actions,
                    next_observations=next_obs,
                    rewards=rew,
                    masks=1.0 - float(episode_terminal),
                    dones=episode_terminal,
                    infos=transition_info,
                )
            )
            if _uses_learned_gripper(config):
                ensure_grasp_penalty(
                    transition, penalty=_grasp_penalty_value(config)
                )
            trajectory.append(transition)

            success_pbar.set_postfix_str(f"return={returns:.2f}")
            trajectory_pbar.set_postfix_str(f"return={returns:.2f}")

            obs = next_obs
            if episode_terminal:
                episode_end_time = time.time()
                episode_success = bool(info.get("succeed", False))
                if use_local_manual_success:
                    episode_success = trajectory_marked_success or episode_success
                outcome = "success" if episode_success else "failure"
                trajectory_pbar.set_postfix_str(
                    f"return={returns:.2f} outcome={outcome}"
                )
                trajectory_pbar.close()
                if episode_success:
                    saved_trajectory = copy.deepcopy(trajectory)
                    _annotate_saved_demo_trajectory(
                        saved_trajectory,
                        gamma=discount,
                        episode_success=episode_success,
                    )
                    for saved_transition in saved_trajectory:
                        transitions.append(saved_transition)
                    success_count += 1
                    success_pbar.update(1)
                trajectory = []
                returns = 0
                trajectory_marked_success = False
                if success_count < success_needed:
                    obs, info = env.reset()
                    _handle_post_reset_gripper_state(env, config)
                    current_demo_index = success_count + 1
                    if not episode_success:
                        print(
                            f"Demo {current_demo_index} marked as failure; "
                            "retrying the same demo index."
                        )
                    _sleep_until_next_episode_window(
                        episode_end_time,
                        inter_episode_pause_sec,
                        label=f"demo {current_demo_index}",
                    )
                    trajectory_pbar = _make_trajectory_pbar(current_demo_index, max_steps)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_name = offline_demo_dir / f"{timestamp}.pkl"
        file_name.parent.mkdir(parents=True, exist_ok=True)
        with open(file_name, "wb") as f:
            pkl.dump(transitions, f)
            print(f"saved {success_needed} demos to {file_name}")
    finally:
        if "trajectory_pbar" in locals():
            trajectory_pbar.close()
        if "success_pbar" in locals():
            success_pbar.close()
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                print(f"Warning: failed to close environment cleanly ({exc}).")
        if listener is not None:
            listener.stop()


if __name__ == "__main__":
    app.run(main)
