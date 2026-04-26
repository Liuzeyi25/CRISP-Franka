import atexit
import os
import select
import sys
import termios
import threading
import time
import tty
from scipy.spatial.transform import Rotation as R
from typing import List
import gymnasium as gym
import numpy as np
from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
from gymnasium import Env, spaces
from gymnasium.spaces import Box

sigmoid = lambda x: 1 / (1 + np.exp(-x))


def _button_value(buttons, idx):
    if len(buttons) == 0:
        return False
    return bool(buttons[idx])


def _any_button(buttons, indices):
    for idx in indices:
        if -len(buttons) <= idx < len(buttons) and bool(buttons[idx]):
            return True
    return False


def _normalize_single_spacemouse_buttons(buttons):
    if buttons is None:
        return False, False
    buttons = list(buttons)
    if len(buttons) == 0:
        return False, False
    if len(buttons) == 1:
        return _button_value(buttons, 0), False
    if len(buttons) == 2:
        return _button_value(buttons, 0), _button_value(buttons, 1)
    return _any_button(buttons, (0,)), _any_button(buttons, (1, -1))


def _spacemouse_button_events_to_edge_state(button_events):
    left = False
    right = False
    for idx in button_events or []:
        if idx == 0:
            left = True
        elif idx in (1, -1):
            right = True
    return left, right


def _spacemouse_gripper_target_from_events(button_events):
    target = None
    for idx in button_events or []:
        if idx == 0:
            target = -1.0
        elif idx in (1, -1):
            target = 1.0
    return target


def _annotate_episode_outcome(info, reward, done):
    success = bool(reward)
    failure = bool(done and not success)
    time_limit_reached = bool(info.get("time_limit_reached", False))
    keyboard_terminated = bool(info.get("keyboard_terminated", False))
    info["succeed"] = success
    info["episode_success"] = success
    info["episode_failure"] = failure
    info["time_limit_reached"] = time_limit_reached
    info["time_limit_failure"] = bool(time_limit_reached and failure)
    info["keyboard_terminated"] = keyboard_terminated
    info["keyboard_terminated_failure"] = bool(keyboard_terminated and failure)
    return info


class HumanClassifierWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    
    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if done:
            while True:
                try:
                    rew = int(input("Success? (1/0)"))
                    assert rew == 0 or rew == 1
                    break
                except:
                    continue
        info = _annotate_episode_outcome(info, rew, done)
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info = _annotate_episode_outcome(info, False, False)
        return obs, info


class _ManualKeyMonitor:
    def __init__(self, keys):
        self.keys = {key.lower() for key in keys if key}
        self._pressed = {key: False for key in self.keys}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._listener = None
        self._thread = None
        self.backend = None

        # In SSH / terminal workflows we want deterministic stdin hotkeys.
        # Fall back to pynput only when a local GUI listener is more appropriate.
        self._start_tty_listener()
        if self.backend is None:
            self._start_pynput_listener()

        if self.backend is None and self.keys:
            print(
                "Warning: manual key listener unavailable. "
                "Keyboard success/failure hotkeys are disabled."
            )

    def _mark_pressed(self, key_name):
        if key_name not in self._pressed:
            return
        with self._lock:
            self._pressed[key_name] = True

    def _normalize_key(self, key):
        char = getattr(key, "char", None)
        if char:
            return char.lower()

        key_str = str(key)
        if key_str.endswith(".space"):
            return "space"
        if key_str.endswith(".esc"):
            return "esc"
        return None

    def _start_pynput_listener(self):
        if not self.keys:
            return
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return

        try:
            from pynput import keyboard
        except Exception:
            return

        def on_press(key):
            normalized = self._normalize_key(key)
            if normalized is not None:
                self._mark_pressed(normalized)

        try:
            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.start()
        except Exception:
            self._listener = None
            return
        self.backend = "pynput"

    def _start_tty_listener(self):
        if not self.keys:
            return
        if not sys.stdin.isatty():
            return

        try:
            fd = sys.stdin.fileno()
            original_attrs = termios.tcgetattr(fd)
        except Exception:
            return

        def loop():
            try:
                tty.setcbreak(fd)
                while not self._stop_event.is_set():
                    ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if not ready:
                        continue

                    char = os.read(fd, 1)
                    if not char:
                        continue

                    key_name = None
                    if char == b" ":
                        key_name = "space"
                    elif char == b"\x1b":
                        key_name = "esc"
                    else:
                        decoded = char.decode("utf-8", errors="ignore")
                        if decoded:
                            key_name = decoded.lower()

                    if key_name is not None:
                        self._mark_pressed(key_name)
            finally:
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, original_attrs)
                except Exception:
                    pass

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        self.backend = "tty"
        atexit.register(self.stop)

    def consume(self, key_name):
        if not key_name:
            return False
        key_name = key_name.lower()
        with self._lock:
            pressed = self._pressed.get(key_name, False)
            self._pressed[key_name] = False
        return pressed

    def clear(self):
        with self._lock:
            for key_name in self._pressed:
                self._pressed[key_name] = False

    def stop(self):
        self._stop_event.set()
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass


class KeyboardSuccessWrapper(gym.Wrapper):
    """
    Mark an episode successful when the user presses the space bar.

    This is useful for tasks that should keep the standard HIL-SERL
    training/evaluation workflow but do not use a learned reward classifier.
    """

    def __init__(
        self,
        env,
        success_key="space",
        failure_key=None,
        success_info_keys=None,
        failure_info_keys=None,
        manual_only=True,
        target_hz=None,
    ):
        super().__init__(env)
        self.success_key = success_key.lower() if success_key else None
        self.failure_key = failure_key.lower() if failure_key else None
        self.success_info_keys = tuple(success_info_keys or ())
        self.failure_info_keys = tuple(failure_info_keys or ())
        self.manual_only = manual_only
        self.target_hz = target_hz
        self.key_monitor = _ManualKeyMonitor([self.success_key, self.failure_key])

        instructions = []
        if self.success_key is not None:
            instructions.append(f"keyboard {self.success_key.upper()} = success")
        if self.failure_key is not None:
            instructions.append(f"keyboard {self.failure_key.upper()} = failure/reset")
        if self.success_info_keys:
            instructions.append(
                "SpaceMouse "
                + "/".join(key.upper() for key in self.success_info_keys)
                + " = success"
            )
        if self.failure_info_keys:
            instructions.append(
                "SpaceMouse "
                + "/".join(key.upper() for key in self.failure_info_keys)
                + " = failure/reset"
            )

        joined = "; ".join(instructions) if instructions else "no manual hotkeys configured"
        backend = self.key_monitor.backend or "disabled"
        print(f"Manual success labeling enabled via {backend}: {joined}.")

    def postprocess_step_result(
        self,
        obs,
        rew,
        done,
        truncated,
        info,
        start_time=None,
        apply_target_hz=True,
    ):
        if self.manual_only and rew:
            rew = 0
            done = False

        success_pressed = self.key_monitor.consume(self.success_key)
        failure_pressed = self.key_monitor.consume(self.failure_key)
        success_from_info = any(bool(info.get(key, False)) for key in self.success_info_keys)
        failure_from_info = any(bool(info.get(key, False)) for key in self.failure_info_keys)

        if failure_pressed or failure_from_info:
            rew = 0
            done = True
            info["manual_failure"] = True
        elif success_pressed or success_from_info:
            rew = 1
            done = True
            info["manual_success"] = True

        info = _annotate_episode_outcome(info, rew, done)
        if (
            apply_target_hz
            and self.target_hz is not None
            and start_time is not None
        ):
            time.sleep(max(0, 1 / self.target_hz - (time.time() - start_time)))
        return obs, rew, done, truncated, info

    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        return self.postprocess_step_result(
            obs,
            rew,
            done,
            truncated,
            info,
            start_time=start_time,
            apply_target_hz=True,
        )

    def reset(self, **kwargs):
        self.key_monitor.clear()
        obs, info = self.env.reset(**kwargs)
        info = _annotate_episode_outcome(info, False, False)
        return obs, info

    def close(self):
        self.key_monitor.stop()
        return super().close()
    
class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    """
    This wrapper uses the camera images to compute the reward,
    which is not part of the observation space
    """

    def __init__(self, env: Env, reward_classifier_func, target_hz = None):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.target_hz = target_hz

    def compute_reward(self, obs):
        if self.reward_classifier_func is not None:
            return self.reward_classifier_func(obs)
        return 0

    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = done or rew
        info = _annotate_episode_outcome(info, rew, done)
        if self.target_hz is not None:
            time.sleep(max(0, 1/self.target_hz - (time.time() - start_time)))
            
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info = _annotate_episode_outcome(info, False, False)
        return obs, info
    
    
class MultiStageBinaryRewardClassifierWrapper(gym.Wrapper):
    def __init__(self, env: Env, reward_classifier_func: List[callable]):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.received = [False] * len(reward_classifier_func)
    
    def compute_reward(self, obs):
        rewards = [0] * len(self.reward_classifier_func)
        for i, classifier_func in enumerate(self.reward_classifier_func):
            if self.received[i]:
                continue

            logit = classifier_func(obs).item()
            if sigmoid(logit) >= 0.75:
                self.received[i] = True
                rewards[i] = 1

        reward = sum(rewards)
        return reward

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = done or all(self.received)
        info = _annotate_episode_outcome(info, all(self.received), done)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.received = [False] * len(self.reward_classifier_func)
        info = _annotate_episode_outcome(info, False, False)
        return obs, info


class Quat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["tcp_pose"]
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation


class Quat2R2Wrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to rotation matrix
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(9,)
        )

    def observation(self, observation):
        tcp_pose = observation["state"]["tcp_pose"]
        r = R.from_quat(tcp_pose[3:]).as_matrix()
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], r[..., :2].flatten())
        )
        return observation

class FixedGripperEnv(gym.ActionWrapper):
    """
    Remove the gripper command dimension for tasks whose gripper state stays
    fixed during an episode.

    The physical default open/closed state is controlled by the task env config
    (for example `EnvConfig.RESET_GRIPPER_STATE`).
    """

    def __init__(self, env):
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (6,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((6,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action):
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if "intervene_action" in info:
            info["intervene_action"] = info["intervene_action"][:6]
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class GripperCloseEnv(FixedGripperEnv):
    """
    Backward-compatible alias for older task configs.
    """


class SpacemouseIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None, gripper_enabled=None):
        super().__init__(env)

        if gripper_enabled is None:
            gripper_enabled = self.action_space.shape != (6,)
        self.gripper_enabled = bool(gripper_enabled)

        env_config = getattr(env, "config", None)
        translation_deadzone = float(
            getattr(env_config, "SPACEMOUSE_TRANSLATION_DEADZONE", 0.002)
        )
        rotation_deadzone = float(
            getattr(env_config, "SPACEMOUSE_ROTATION_DEADZONE", 0.002)
        )
        stale_timeout_s = float(
            getattr(env_config, "SPACEMOUSE_STALE_TIMEOUT_SEC", 0.2)
        )
        self.motion_deadzone = float(
            getattr(env_config, "SPACEMOUSE_MOTION_DEADZONE", 0.0)
        )
        self.gripper_open_threshold = float(
            getattr(env_config, "GRIPPER_OPEN_THRESHOLD", 0.95)
        )
        self.gripper_closed_threshold = float(
            getattr(env_config, "GRIPPER_CLOSED_THRESHOLD", 0.05)
        )
        self.manual_gripper_target_action = 0.0
        self.expert = SpaceMouseExpert(
            translation_deadzone=translation_deadzone,
            rotation_deadzone=rotation_deadzone,
            stale_timeout_s=stale_timeout_s,
        )
        self.left, self.right = False, False
        self.action_indices = action_indices

    def _gripper_pos_scalar(self):
        gripper_pos = getattr(self.unwrapped, "curr_gripper_pos", None)
        if gripper_pos is None:
            return None
        return float(np.asarray(gripper_pos).reshape(-1)[0])

    def _gripper_target_reached(self, target: float) -> bool:
        if abs(float(target)) < 0.5:
            return True

        reached_fn = getattr(self.unwrapped, "gripper_target_reached", None)
        if callable(reached_fn):
            return bool(reached_fn(float(target)))

        gripper_pos = self._gripper_pos_scalar()
        if gripper_pos is None:
            return False
        if target <= -0.5:
            return gripper_pos <= self.gripper_closed_threshold
        return gripper_pos >= self.gripper_open_threshold

    def _resolve_gripper_action(self, button_events) -> tuple[float, bool]:
        if not self.gripper_enabled:
            return 0.0, False

        desired_target = _spacemouse_gripper_target_from_events(button_events)
        if desired_target is not None:
            self.manual_gripper_target_action = float(desired_target)

        if self._gripper_target_reached(self.manual_gripper_target_action):
            self.manual_gripper_target_action = 0.0

        return (
            float(self.manual_gripper_target_action),
            abs(float(self.manual_gripper_target_action)) >= 0.5,
        )

    def action(self, action: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Input:
        - action: policy action
        Output:
        - action: policy action with manual overrides applied to the relevant
          subspace. Motion uses latest-wins semantics and manual gripper
          targets persist until the hardware state reaches the requested target.
        """
        policy_action = np.asarray(action, dtype=np.float32)
        executed_action = np.asarray(policy_action, dtype=np.float32).copy()
        manual_override_mask = np.zeros_like(executed_action, dtype=bool)

        expert_a, button_events = self.expert.get_action()
        expert_a = np.asarray(expert_a, dtype=np.float32)
        self.left, self.right = _spacemouse_button_events_to_edge_state(button_events)

        motion_dims = min(6, expert_a.shape[0], executed_action.shape[0])
        motion_active = (
            motion_dims > 0
            and np.linalg.norm(expert_a[:motion_dims]) > self.motion_deadzone
        )
        if motion_active:
            executed_action[:motion_dims] = expert_a[:motion_dims]
            manual_override_mask[:motion_dims] = True

        gripper_action, manual_gripper_active = self._resolve_gripper_action(
            button_events
        )
        if self.gripper_enabled and executed_action.shape[0] > 6 and manual_gripper_active:
            executed_action[6] = float(gripper_action)
            manual_override_mask[6] = True

        if self.action_indices is not None:
            allowed_mask = np.zeros_like(executed_action, dtype=bool)
            allowed_mask[self.action_indices] = True
            executed_action = np.where(allowed_mask, executed_action, policy_action)
            manual_override_mask &= allowed_mask

        manual_override_applied = bool(np.any(manual_override_mask))
        return np.asarray(executed_action, dtype=np.float32), manual_override_applied

    def step(self, action):
        new_action, manual_override_applied = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if manual_override_applied:
            info["executed_action"] = np.asarray(new_action, dtype=np.float32)
            info["intervene_action"] = np.asarray(new_action, dtype=np.float32)
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info

    def close(self):
        self.expert.close()
        return super().close()


class GripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos > 0.95) or (
            action[6] > 0.5 and self.last_gripper_pos < 0.95
        ):
            return reward - self.penalty
        else:
            return reward

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info

class DualGripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (14,)
        self.penalty = penalty
        self.last_gripper_pos_left = 0 #TODO: this assume gripper starts opened
        self.last_gripper_pos_right = 0 #TODO: this assume gripper starts opened
    
    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos_left==0):
            reward -= self.penalty
            self.last_gripper_pos_left = 1
        elif (action[6] > 0.5 and self.last_gripper_pos_left==1):
            reward -= self.penalty
            self.last_gripper_pos_left = 0
        if (action[13] < -0.5 and self.last_gripper_pos_right==0):
            reward -= self.penalty
            self.last_gripper_pos_right = 1
        elif (action[13] > 0.5 and self.last_gripper_pos_right==1):
            reward -= self.penalty
            self.last_gripper_pos_right = 0
        return reward
    
    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        return observation, reward, terminated, truncated, info
