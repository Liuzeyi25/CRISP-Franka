"""Gym Interface for Franka"""
import os


def _configure_qt_font_dir() -> None:
    current = os.environ.get("QT_QPA_FONTDIR")
    if current and os.path.isdir(current):
        return

    for candidate in (
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/liberation2",
    ):
        if os.path.isdir(candidate):
            os.environ["QT_QPA_FONTDIR"] = candidate
            return


_configure_qt_font_dir()

import numpy as np
import gymnasium as gym
import cv2
_configure_qt_font_dir()
import copy
from scipy.spatial.transform import Rotation
import time
import requests
import queue
import threading
from datetime import datetime
from collections import OrderedDict
from typing import Dict

from franka_env.camera.video_capture import VideoCapture
from franka_env.camera.rs_capture import RSCapture
from franka_env.utils.rotations import euler_2_quat, quat_2_euler


class ImageDisplayer(threading.Thread):
    def __init__(self, queue, name):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True  # make this a daemon thread
        self.name = name

    def run(self):
        while True:
            img_array = self.queue.get()  # retrieve an image from the queue
            if img_array is None:  # None is our signal to exit
                break

            frame = np.concatenate(
                [cv2.resize(v, (320, 256)) for k, v in img_array.items() if "full" not in k], axis=1
            )

            cv2.imshow(self.name, frame)
            cv2.waitKey(1)


##############################################################################


class DefaultEnvConfig:
    """Default configuration for FrankaEnv. Fill in the values below."""

    SERVER_URL: str = "http://127.0.0.1:5000/"
    REALSENSE_CAMERAS: Dict = {
        "wrist_1": "130322274175",
        "wrist_2": "127122270572",
    }
    IMAGE_CROP: dict[str, callable] = {}
    TARGET_POSE: np.ndarray = np.zeros((6,))
    GRASP_POSE: np.ndarray = np.zeros((6,))
    REWARD_THRESHOLD: np.ndarray = np.zeros((6,))
    ACTION_SCALE = np.zeros((3,))
    RESET_POSE = np.zeros((6,))
    RANDOM_RESET = False
    RANDOM_XY_RANGE = (0.0,)
    RANDOM_RZ_RANGE = (0.0,)
    ABS_POSE_LIMIT_HIGH = np.zeros((6,))
    ABS_POSE_LIMIT_LOW = np.zeros((6,))
    COMPLIANCE_PARAM: Dict[str, float] = {}
    RESET_PARAM: Dict[str, float] = {}
    PRECISION_PARAM: Dict[str, float] = {}
    LOAD_PARAM: Dict[str, float] = {
        "mass": 0.0,
        "F_x_center_load": [0.0, 0.0, 0.0],
        "load_inertia": [0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    DISPLAY_IMAGE: bool = True
    DISPLAY_IMAGE_QUEUE_SIZE: int = 1
    GRIPPER_SLEEP: float = 0.1
    GRIPPER_OPEN_THRESHOLD: float = 0.95
    GRIPPER_CLOSED_THRESHOLD: float = 0.05
    RESET_GRIPPER_STATE: str | None = None
    RESET_GRIPPER_TIMEOUT_SEC: float = 4.0
    RESET_GRIPPER_POLL_SEC: float = 0.05
    MAX_EPISODE_LENGTH: int = 100
    JOINT_RESET_PERIOD: int = 0


##############################################################################


class FrankaEnv(gym.Env):
    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config: DefaultEnvConfig = None,
        set_load=False,
    ):
        self.action_scale = config.ACTION_SCALE
        self._TARGET_POSE = config.TARGET_POSE
        self._RESET_POSE = config.RESET_POSE
        self._REWARD_THRESHOLD = config.REWARD_THRESHOLD
        self.url = config.SERVER_URL
        self.config = config
        self.max_episode_length = config.MAX_EPISODE_LENGTH
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        self.display_image = bool(config.DISPLAY_IMAGE and has_display)
        if config.DISPLAY_IMAGE and self.display_image:
            print("DISPLAY_IMAGE status: enabled; image windows will be shown.")
        elif config.DISPLAY_IMAGE and not self.display_image:
            print(
                "DISPLAY_IMAGE status: requested, but no DISPLAY/WAYLAND_DISPLAY is available; running headless without image windows."
            )
        else:
            print("DISPLAY_IMAGE status: disabled by config; image windows will not be shown.")
        self.gripper_sleep = config.GRIPPER_SLEEP
        self.pending_binary_gripper_action = 0.0

        # convert last 3 elements from euler to quat, from size (6,) to (7,)
        self.resetpos = np.concatenate(
            [config.RESET_POSE[:3], euler_2_quat(config.RESET_POSE[3:])]
        )
        if not fake_env:
            self._update_currpos()
        self.last_gripper_act = time.time() - self.gripper_sleep
        self.lastsent = time.time()
        self.randomreset = config.RANDOM_RESET
        self.random_xy_range = config.RANDOM_XY_RANGE
        self.random_rz_range = config.RANDOM_RZ_RANGE
        self.hz = hz
        self.joint_reset_cycle = config.JOINT_RESET_PERIOD  # reset the robot joint every 200 cycles

        self.save_video = save_video
        if self.save_video:
            print("Saving videos!")
            self.recording_frames = []

        # boundary box
        self.xyz_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[:3],
            config.ABS_POSE_LIMIT_HIGH[:3],
            dtype=np.float64,
        )
        self.rpy_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[3:],
            config.ABS_POSE_LIMIT_HIGH[3:],
            dtype=np.float64,
        )
        # Action/Observation Space
        self.action_space = gym.spaces.Box(
            np.ones((6,), dtype=np.float32) * -1,
            np.ones((6,), dtype=np.float32),
        )

        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(
                            -np.inf, np.inf, shape=(7,)
                        ),  # xyz + quat
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "gripper_pose": gym.spaces.Box(-1, 1, shape=(1,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8) 
                                for key in config.REALSENSE_CAMERAS}
                ),
            }
        )
        self.cycle_count = 0

        if fake_env:
            return

        self.cap = None
        self.init_cameras(config.REALSENSE_CAMERAS)
        if self.display_image:
            queue_size = max(1, int(getattr(config, "DISPLAY_IMAGE_QUEUE_SIZE", 1)))
            self.img_queue = queue.Queue(maxsize=queue_size)
            self.displayer = ImageDisplayer(self.img_queue, self.url)
            self.displayer.start()

        if set_load:
            input("Put arm into programing mode and press enter.")
            requests.post(self.url + "set_load", json=self.config.LOAD_PARAM)
            input("Put arm into execution mode and press enter.")
            for _ in range(2):
                self._recover()
                time.sleep(1)

        if not fake_env:
            self.terminate = False
            try:
                from pynput import keyboard
            except ImportError as exc:
                print(f"Warning: ESC keyboard listener unavailable ({exc}).")
            else:
                def on_press(key):
                    if key == keyboard.Key.esc:
                        self.terminate = True
                self.listener = keyboard.Listener(on_press=on_press)
                self.listener.start()

        print("Initialized Franka")

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        euler = Rotation.from_quat(pose[3:]).as_euler("xyz")

        # Clip first euler angle separately due to discontinuity from pi to -pi
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )

        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()

        return pose

    def gripper_pos_scalar(self) -> float:
        return float(np.asarray(self.curr_gripper_pos).reshape(-1)[0])

    def gripper_is_open(self) -> bool:
        return self.gripper_pos_scalar() >= float(self.config.GRIPPER_OPEN_THRESHOLD)

    def gripper_is_closed(self) -> bool:
        return self.gripper_pos_scalar() <= float(self.config.GRIPPER_CLOSED_THRESHOLD)

    def gripper_target_reached(self, target: float) -> bool:
        if target <= -0.5:
            return self.gripper_is_closed()
        if target >= 0.5:
            return self.gripper_is_open()
        return True

    @staticmethod
    def normalize_gripper_state(state: str | None) -> str | None:
        if state is None:
            return None

        normalized = str(state).strip().lower()
        if normalized in ("", "keep", "none", "null"):
            return None
        if normalized in ("open", "opened"):
            return "open"
        if normalized in ("close", "closed"):
            return "closed"
        raise ValueError(
            "Unsupported gripper state "
            f"{state!r}. Use 'open', 'closed', or None."
        )

    def configured_reset_gripper_state(self) -> str | None:
        return self.normalize_gripper_state(
            getattr(self.config, "RESET_GRIPPER_STATE", None)
        )

    def wait_for_gripper_state(
        self,
        target_state: str,
        *,
        timeout_sec: float | None = None,
    ) -> bool:
        normalized_state = self.normalize_gripper_state(target_state)
        if normalized_state is None:
            return True

        desired_action = 1.0 if normalized_state == "open" else -1.0
        deadline = time.time() + float(
            timeout_sec
            if timeout_sec is not None
            else getattr(self.config, "RESET_GRIPPER_TIMEOUT_SEC", 4.0)
        )
        poll_sec = max(
            0.01, float(getattr(self.config, "RESET_GRIPPER_POLL_SEC", 0.05))
        )
        self.pending_binary_gripper_action = desired_action

        while True:
            self._update_currpos()
            if self.gripper_target_reached(desired_action):
                self.pending_binary_gripper_action = 0.0
                return True

            now = time.time()
            if now >= deadline:
                self.pending_binary_gripper_action = 0.0
                return False

            self._send_gripper_command(desired_action)
            time.sleep(min(poll_sec, max(0.0, deadline - now)))

    def apply_reset_gripper_state(
        self,
        state: str | None = None,
        *,
        verbose: bool = True,
    ) -> bool:
        normalized_state = self.configured_reset_gripper_state()
        if state is not None:
            normalized_state = self.normalize_gripper_state(state)

        if normalized_state is None:
            return True

        reached = self.wait_for_gripper_state(normalized_state)
        self._update_currpos()
        if verbose:
            print(
                "Reset gripper target: "
                f"{normalized_state}, reached={reached}, "
                "current gripper_pos="
                f"{np.array2string(self.curr_gripper_pos, precision=4, suppress_small=True)}"
            )
        return reached

    def apply_action(self, action: np.ndarray) -> np.ndarray:
        # Apply one control action without waiting for the next observation tick.
        action = np.clip(action, self.action_space.low, self.action_space.high)
        xyz_delta = action[:3]

        self.nextpos = self.currpos.copy()
        self.nextpos[:3] = self.nextpos[:3] + xyz_delta * self.action_scale[0]

        # GET ORIENTATION FROM ACTION
        self.nextpos[3:] = (
            Rotation.from_rotvec(action[3:6] * self.action_scale[1])
            * Rotation.from_quat(self.currpos[3:])
        ).as_quat()

        # comment this if use fixed gripper
        # gripper_action = action[6] * self.action_scale[2]
        gripper_action = 0.0
        self._send_gripper_command(gripper_action)
        self._send_pos_command(self.clip_safety_box(self.nextpos))
        return np.asarray(action, dtype=np.float32)

    def sleep_to_control_hz(self, start_time: float) -> None:
        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / self.hz) - dt))

    def observe(self) -> dict:
        self._update_currpos()
        return self._get_obs()

    def evaluate_transition(self, ob) -> tuple[int, bool, bool, dict]:
        reward = bool(self.compute_reward(ob))
        time_limit_reached = self.curr_path_length >= self.max_episode_length
        keyboard_terminated = bool(self.terminate)
        done = time_limit_reached or reward or keyboard_terminated
        info = {
            "succeed": reward,
            "episode_success": reward,
            "episode_failure": bool(done and not reward),
            "time_limit_reached": time_limit_reached,
            "time_limit_failure": bool(time_limit_reached and not reward),
            "keyboard_terminated": keyboard_terminated,
            "keyboard_terminated_failure": bool(
                keyboard_terminated and not reward
            ),
        }
        return int(reward), done, False, info

    def finish_control_step(self, start_time: float) -> tuple:
        self.curr_path_length += 1
        self.sleep_to_control_hz(start_time)
        ob = self.observe()
        reward, done, truncated, info = self.evaluate_transition(ob)
        return ob, reward, done, truncated, info

    def step(self, action: np.ndarray) -> tuple:
        start_time = time.time()
        self.apply_action(action)
        return self.finish_control_step(start_time)

    def compute_reward(self, obs) -> bool:
        current_pose = obs["state"]["tcp_pose"]
        # convert from quat to euler first
        current_rot = Rotation.from_quat(current_pose[3:]).as_matrix()
        target_rot = Rotation.from_euler("xyz", self._TARGET_POSE[3:]).as_matrix()
        diff_rot = current_rot.T  @ target_rot
        diff_euler = Rotation.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(np.hstack([current_pose[:3] - self._TARGET_POSE[:3], diff_euler]))
        # print(f"Delta: {delta}")
        if np.all(delta < self._REWARD_THRESHOLD):
            return True
        else:
            # print(f'Goal not reached, the difference is {delta}, the desired threshold is {self._REWARD_THRESHOLD}')
            return False

    def get_im(self) -> Dict[str, np.ndarray]:
        """Get images from the realsense cameras."""
        images = {}
        display_images = {}
        full_res_images = {}  # New dictionary to store full resolution cropped images
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                cropped_rgb = self.config.IMAGE_CROP[key](rgb) if key in self.config.IMAGE_CROP else rgb
                resized = cv2.resize(
                    cropped_rgb, self.observation_space["images"][key].shape[:2][::-1]
                )
                images[key] = resized[..., ::-1]
                display_images[key] = resized
                full_res_images[key] = copy.deepcopy(cropped_rgb)  # Store the full resolution cropped image
            except queue.Empty:
                input(
                    f"{key} camera frozen. Check connect, then press enter to relaunch..."
                )
                cap.close()
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        # Store full resolution cropped images separately
        if self.save_video:
            self.recording_frames.append(full_res_images)

        if self.display_image:
            try:
                self.img_queue.put_nowait(display_images)
            except queue.Full:
                try:
                    self.img_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.img_queue.put_nowait(display_images)
                except queue.Full:
                    pass
        return images

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move the robot to the goal position with linear interpolation."""
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        steps = int(timeout * self.hz)
        self._update_currpos()
        path = np.linspace(self.currpos, goal, steps)
        for p in path:
            self._send_pos_command(p)
            time.sleep(1 / self.hz)
        self.nextpos = p
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """
        The concrete steps to perform reset should be
        implemented each subclass for the specific task.
        Should override this method if custom reset procedure is needed.
        """
        # Change to precision mode for reset        # Use compliance mode for coupled reset
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)
        time.sleep(0.5)

        # Perform joint reset if needed
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        # Perform Carteasian reset
        if self.randomreset:  # randomize reset position in xy plane
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self.interpolate_move(reset_pose, timeout=1)
        else:
            reset_pose = self.resetpos.copy()
            self.interpolate_move(reset_pose, timeout=1)

        # Change to compliance mode
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def reset(self, joint_reset=False, **kwargs):
        self.last_gripper_act = time.time() - self.gripper_sleep
        self.pending_binary_gripper_action = 0.0
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        if self.save_video:
            self.save_video_recording()

        self.cycle_count += 1
        if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
            self.cycle_count = 0
            joint_reset = True

        self._recover()
        self.go_to_reset(joint_reset=joint_reset)
        self._recover()
        self.curr_path_length = 0

        self._update_currpos()
        reset_gripper_state = self.configured_reset_gripper_state()
        reset_gripper_reached = self.apply_reset_gripper_state(
            state=reset_gripper_state,
            verbose=reset_gripper_state is not None,
        )
        obs = self._get_obs()
        self.terminate = False
        return obs, {
            "succeed": False,
            "episode_success": False,
            "episode_failure": False,
            "time_limit_reached": False,
            "time_limit_failure": False,
            "keyboard_terminated": False,
            "keyboard_terminated_failure": False,
            "reset_gripper_state": reset_gripper_state,
            "reset_gripper_reached": bool(reset_gripper_reached),
        }

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists('./videos'):
                    os.makedirs('./videos')
                
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                
                for camera_key in self.recording_frames[0].keys():
                    if self.url == "http://127.0.0.1:5000/":
                        video_path = f'./videos/left_{camera_key}_{timestamp}.mp4'
                    else:
                        video_path = f'./videos/right_{camera_key}_{timestamp}.mp4'
                    
                    # Get the shape of the first frame for this camera
                    first_frame = self.recording_frames[0][camera_key]
                    height, width = first_frame.shape[:2]
                    
                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10,
                        (width, height),
                    )
                    
                    for frame_dict in self.recording_frames:
                        video_writer.write(frame_dict[camera_key])
                    
                    video_writer.release()
                    print(f"Saved video for camera {camera_key} at {video_path}")
                
            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    def init_cameras(self, name_serial_dict=None):
        """Init both wrist cameras."""
        if self.cap is not None:  # close cameras if they are already open
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            cap = VideoCapture(
                RSCapture(name=cam_name, **kwargs)
            )
            self.cap[cam_name] = cap

    def close_cameras(self):
        """Close both wrist cameras."""
        try:
            for cap in self.cap.values():
                cap.close()
        except Exception as e:
            print(f"Failed to close cameras: {e}")

    def _recover(self):
        """Internal function to recover the robot from error state."""
        requests.post(self.url + "clearerr")

    def _send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        self._recover()
        arr = np.array(pos).astype(np.float32)
        data = {"arr": arr.tolist()}
        requests.post(self.url + "pose", json=data)

    def _send_gripper_command(self, pos: float, mode="binary"):
        """Internal function to send gripper command to the robot."""
        if mode == "binary":
            if pos <= -0.5:
                self.pending_binary_gripper_action = -1.0
            elif pos >= 0.5:
                self.pending_binary_gripper_action = 1.0

            desired_action = self.pending_binary_gripper_action
            if desired_action == 0.0:
                return

            if self.gripper_target_reached(desired_action):
                self.pending_binary_gripper_action = 0.0
                return

            if time.time() - self.last_gripper_act <= self.gripper_sleep:
                return

            if desired_action <= -0.5:  # close gripper
                requests.post(self.url + "close_gripper")
                self.last_gripper_act = time.time()
            elif desired_action >= 0.5:  # open gripper
                requests.post(self.url + "open_gripper")
                self.last_gripper_act = time.time()
        elif mode == "continuous":
            raise NotImplementedError("Continuous gripper control is optional")

    def _update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def _get_obs(self) -> dict:
        images = self.get_im()
        state_observation = {
            "tcp_pose": self.currpos,
            "tcp_vel": self.currvel,
            "gripper_pose": self.curr_gripper_pos,
            "tcp_force": self.currforce,
            "tcp_torque": self.currtorque,
        }
        return copy.deepcopy(dict(images=images, state=state_observation))

    def close(self):
        if hasattr(self, 'listener'):
            self.listener.stop()
        if getattr(self, "cap", None) is not None:
            self.close_cameras()
        if self.display_image and hasattr(self, "img_queue"):
            try:
                self.img_queue.put_nowait(None)
            except queue.Full:
                try:
                    self.img_queue.get_nowait()
                except queue.Empty:
                    pass
                self.img_queue.put_nowait(None)
            cv2.destroyAllWindows()
            if hasattr(self, "displayer"):
                self.displayer.join()
