import threading
import time
from collections import deque
from typing import Tuple

import numpy as np

from franka_env.spacemouse import pyspacemouse


class SpaceMouseExpert:
    """
    Read SpaceMouse input on an independent thread.

    Motion uses latest-wins semantics, while button presses are emitted as
    one-shot rising-edge events so gripper toggles do not depend on a specific
    actor step landing on the exact press frame.
    """

    def __init__(
        self,
        read_period_s: float = 0.005,
        translation_deadzone: float = 0.01,
        rotation_deadzone: float = 0.01,
        stale_timeout_s: float = 0.1,
    ):
        pyspacemouse.open()

        self.read_period_s = read_period_s
        self.translation_deadzone = translation_deadzone
        self.rotation_deadzone = rotation_deadzone
        self.stale_timeout_s = stale_timeout_s
        self.latest_action = [0.0] * 6
        self.raw_button_levels = [0, 0, 0, 0]
        self.pending_button_events = deque(maxlen=64)
        self.last_read_time = 0.0
        self.last_state_timestamp = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._read_spacemouse, daemon=True)
        self._thread.start()

    def _apply_deadzone(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.size >= 3:
            action[:3] = np.where(
                np.abs(action[:3]) >= self.translation_deadzone, action[:3], 0.0
            )
        if action.size >= 6:
            action[3:6] = np.where(
                np.abs(action[3:6]) >= self.rotation_deadzone, action[3:6], 0.0
            )
        if action.size >= 9:
            action[6:9] = np.where(
                np.abs(action[6:9]) >= self.translation_deadzone, action[6:9], 0.0
            )
        if action.size >= 12:
            action[9:12] = np.where(
                np.abs(action[9:12]) >= self.rotation_deadzone, action[9:12], 0.0
            )
        return action.tolist()

    def _compress_buttons(self, buttons):
        buttons = list(buttons)
        if len(buttons) <= 4:
            return buttons

        left = bool(buttons[0])
        right = bool(buttons[1]) or bool(buttons[-1])
        return [int(left), int(right)]

    def _state_to_action_buttons(self, state):
        action = [0.0] * 6
        buttons = [0, 0, 0, 0]
        timestamps = []

        if not state:
            return action, buttons, 0.0

        if len(state) >= 2:
            timestamps = [
                getattr(device_state, "t", 0.0)
                for device_state in state
                if device_state is not None
            ]
            action = [
                -state[0].y,
                state[0].x,
                state[0].z,
                -state[0].roll,
                -state[0].pitch,
                -state[0].yaw,
                -state[1].y,
                state[1].x,
                state[1].z,
                -state[1].roll,
                -state[1].pitch,
                -state[1].yaw,
            ]
            buttons = self._compress_buttons(state[0].buttons) + self._compress_buttons(
                state[1].buttons
            )
            return action, buttons, (max(timestamps) if timestamps else 0.0)

        timestamps = [getattr(state[0], "t", 0.0)]
        action = [
            -state[0].y,
            state[0].x,
            state[0].z,
            -state[0].roll,
            -state[0].pitch,
            -state[0].yaw,
        ]
        buttons = self._compress_buttons(state[0].buttons)
        return action, buttons, (max(timestamps) if timestamps else 0.0)

    def _record_button_edges(self, buttons):
        if len(self.raw_button_levels) < len(buttons):
            self.raw_button_levels.extend([0] * (len(buttons) - len(self.raw_button_levels)))

        for idx, pressed in enumerate(buttons):
            pressed = int(bool(pressed))
            if pressed and not self.raw_button_levels[idx]:
                self.pending_button_events.append(idx)
            self.raw_button_levels[idx] = pressed

    def _read_spacemouse(self):
        while not self._stop_event.is_set():
            try:
                state = pyspacemouse.read_all()
                action, buttons, state_timestamp = self._state_to_action_buttons(state)
                has_fresh_state = (
                    state_timestamp is not None
                    and state_timestamp != 0.0
                    and state_timestamp != self.last_state_timestamp
                )
                if has_fresh_state:
                    action = self._apply_deadzone(action)
                    now = time.time()
                    with self._lock:
                        self.latest_action = action
                        self.last_read_time = now
                        self._record_button_edges(buttons)
                    self.last_state_timestamp = state_timestamp
            except Exception:
                with self._lock:
                    self.latest_action = [0.0] * len(self.latest_action)
                    self.last_read_time = 0.0
            time.sleep(self.read_period_s)

    def get_action(self) -> Tuple[np.ndarray, list[int]]:
        with self._lock:
            action = np.asarray(self.latest_action, dtype=np.float32)
            button_events = list(self.pending_button_events)
            self.pending_button_events.clear()
            last_read_time = self.last_read_time

        if last_read_time == 0.0 or (time.time() - last_read_time) > self.stale_timeout_s:
            action = np.zeros_like(action, dtype=np.float32)

        return np.asarray(action, dtype=np.float32), button_events

    def close(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.1)
        try:
            pyspacemouse.close()
        except Exception:
            pass
