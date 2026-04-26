import warnings
import numpy as np

from franka_env.envs.franka_env import DefaultEnvConfig
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import (
    FixedGripperEnv,
    Quat2EulerWrapper,
    SpacemouseIntervention,
)
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper

from experiments.config import DefaultTrainingConfig
from experiments.insert_the_stick.wrapper import InsertTheStickEnv


def _warn_if_placeholder_calibration() -> None:
    if EnvConfig.REQUIRES_MANUAL_CALIBRATION:
        warnings.warn(
            "`insert_the_stick` is still using placeholder calibration values. "
            "Replace `REALSENSE_CAMERAS`, `IMAGE_CROP`, `TARGET_POSE`, "
            "`RESET_POSE`, and `WORKSPACE_*` in "
            "`examples/experiments/insert_the_stick/config.py` before real data collection.",
            stacklevel=2,
        )


class EnvConfig(DefaultEnvConfig):
    SERVER_URL = "http://127.0.0.1:5000/"
    # 临时降到 10Hz 做 A/B，对比 20Hz 时的在线干预丝滑度。
    CONTROL_HZ = 10
    # 这里的相机序列号必须和 franka 这台机器当前真实连接的 RealSense 完全一致。
    # 如果 serial 写错，环境会在初始化相机时直接报错。
    REALSENSE_CAMERAS = {
        "wrist_1": {
            "serial_number": "352122271464",
            "dim": (1280, 720),
            "exposure": 40000,
        },
        "wrist_2": {
            "serial_number": "254622074802",
            "dim": (1280, 720),
            "exposure": 40000,
        },
    }
    # 图像裁剪格式是 img[y1:y2, x1:x2]。
    # 裁剪区域要保证：在随机 reset 后，stick、本体插孔、接触区域始终都在画面里。
    IMAGE_CROP = {
        "wrist_1": lambda img: img[250:650, 350:1100],
        "wrist_2": lambda img: img[100:500, 400:900],
    }

    # 当前这些几何参数仍是旧单臂插入任务迁移过来的初始值。
    # 这个任务更推荐的标定顺序是：
    # 1. 先定 RESET_POSE，确保每轮开始前的安全初始位不碰撞。
    # 2. 再用相对 RESET_POSE 的偏移来描述 TARGET_POSE。
    # 3. 最后用“前后左右上下 / 姿态偏移”的方式描述 workspace。
    REQUIRES_MANUAL_CALIBRATION = False
    # 每轮开始前 reset 到的安全位姿。后面的目标位和 workspace 都以它为参考原点。
    RESET_POSE = np.array(
        [0.5881241235410154, -0.03578590131997776, 0.32843494179085325, np.pi, 0.05, 0.0]
    )
    # 插入成功时的末端位姿，改成了相对 RESET_POSE 的偏移写法。
    # [前后x, 左右y, 上下z, roll, pitch, yaw]
    TARGET_POSE_DELTA = np.array([0.0, 0.0, -0.05, 0.0, -0.05, 0.0])
    TARGET_POSE = RESET_POSE + TARGET_POSE_DELTA

    # 下面这些值都以 RESET_POSE 为原点，描述“最多允许往哪个方向走多远”。
    # 机器人基座坐标系下：+x=前，-x=后，+y=左，-y=右，+z=上，-z=下。
    WORKSPACE_FRONT = 0.23
    WORKSPACE_BACK = 0.23
    WORKSPACE_LEFT = 0.40157180263995553
    WORKSPACE_RIGHT = 0.15
    WORKSPACE_UP = 0.10
    WORKSPACE_DOWN = 0.16

    # 姿态也改成相对 RESET_POSE 的允许偏移，单位是弧度。
    WORKSPACE_ROLL_POS = 0.01
    WORKSPACE_ROLL_NEG = 0.01
    WORKSPACE_PITCH_POS = 0.05
    WORKSPACE_PITCH_NEG = 0.15
    WORKSPACE_YAW_POS = 0.4
    WORKSPACE_YAW_NEG = 0.4

    WORKSPACE_RELATIVE_XYZ_MIN = np.array(
        [-WORKSPACE_BACK, -WORKSPACE_RIGHT, -WORKSPACE_DOWN]
    )
    WORKSPACE_RELATIVE_XYZ_MAX = np.array(
        [WORKSPACE_FRONT, WORKSPACE_LEFT, WORKSPACE_UP]
    )
    WORKSPACE_RELATIVE_RPY_MIN = np.array(
        [-WORKSPACE_ROLL_NEG, -WORKSPACE_PITCH_NEG, -WORKSPACE_YAW_NEG]
    )
    WORKSPACE_RELATIVE_RPY_MAX = np.array(
        [WORKSPACE_ROLL_POS, WORKSPACE_PITCH_POS, WORKSPACE_YAW_POS]
    )

    # FrankaEnv 仍然读取绝对的 6D low/high，这里自动从 RESET_POSE + 相对偏移换算。
    WORKSPACE_XYZ_MIN = RESET_POSE[:3] + WORKSPACE_RELATIVE_XYZ_MIN
    WORKSPACE_XYZ_MAX = RESET_POSE[:3] + WORKSPACE_RELATIVE_XYZ_MAX
    WORKSPACE_RPY_MIN = RESET_POSE[3:] + WORKSPACE_RELATIVE_RPY_MIN
    WORKSPACE_RPY_MAX = RESET_POSE[3:] + WORKSPACE_RELATIVE_RPY_MAX
    WORKSPACE_LIMIT_LOW = np.concatenate([WORKSPACE_XYZ_MIN, WORKSPACE_RPY_MIN])
    WORKSPACE_LIMIT_HIGH = np.concatenate([WORKSPACE_XYZ_MAX, WORKSPACE_RPY_MAX])
    ABS_POSE_LIMIT_LOW = WORKSPACE_LIMIT_LOW
    ABS_POSE_LIMIT_HIGH = WORKSPACE_LIMIT_HIGH

    RANDOM_RESET = True
    RANDOM_XY_RANGE = 0.02
    RANDOM_RZ_RANGE = 0.05
    ACTION_SCALE = (0.01, 0.06, 1)
    # Keep a short retry interval so one button press can be retried until the
    # physical gripper state catches up, without flooding the ROS2 action server.
    GRIPPER_SLEEP = 0.15
    # 每个任务都应显式声明 reset 后的夹爪初始状态。
    # "open" 适合 learned-gripper / 需要重新抓取的任务；
    # "closed" 适合 fixed-gripper / pregrasped 任务；
    # None 表示保持当前夹爪状态不变。
    RESET_GRIPPER_STATE = "closed"  # open
    RESET_GRIPPER_TIMEOUT_SEC = 4.0
    # Keep manual SpaceMouse takeover latched briefly so the policy cannot
    # immediately reassert control between sparse human input samples.
    SPACEMOUSE_TRANSLATION_DEADZONE = 0.002
    SPACEMOUSE_ROTATION_DEADZONE = 0.002
    SPACEMOUSE_STALE_TIMEOUT_SEC = 0.2
    SPACEMOUSE_MOTION_DEADZONE = 0.0
    SPACEMOUSE_POLICY_BLOCK_SEC = 0.25
    SPACEMOUSE_GRIPPER_LATCH_SEC = 0.2
    DISPLAY_IMAGE = False
    DISPLAY_IMAGE_QUEUE_SIZE = 1
    # 单条轨迹最多允许 200 个 teleop step。
    MAX_EPISODE_LENGTH = 1000
    COMPLIANCE_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.0075,
        "translational_clip_y": 0.0016,
        "translational_clip_z": 0.0055,
        "translational_clip_neg_x": 0.002,
        "translational_clip_neg_y": 0.0016,
        "translational_clip_neg_z": 0.005,
        "rotational_clip_x": 0.01,
        "rotational_clip_y": 0.025,
        "rotational_clip_z": 0.005,
        "rotational_clip_neg_x": 0.01,
        "rotational_clip_neg_y": 0.025,
        "rotational_clip_neg_z": 0.005,
        "rotational_Ki": 0,
    }
    PRECISION_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 250,
        "rotational_damping": 9,
        "translational_Ki": 0.0,
        "translational_clip_x": 0.1,
        "translational_clip_y": 0.1,
        "translational_clip_z": 0.1,
        "translational_clip_neg_x": 0.1,
        "translational_clip_neg_y": 0.1,
        "translational_clip_neg_z": 0.1,
        "rotational_clip_x": 0.5,
        "rotational_clip_y": 0.5,
        "rotational_clip_z": 0.5,
        "rotational_clip_neg_x": 0.5,
        "rotational_clip_neg_y": 0.5,
        "rotational_clip_neg_z": 0.5,
        "rotational_Ki": 0.0,
    }


class TrainConfig(DefaultTrainingConfig):
    # Hybrid learned-gripper runs are heavier on the single Franka GPU, so keep
    # the learner batch smaller to avoid starving the actor or tripping OOM.
    batch_size = 128
    image_keys = ["wrist_1", "wrist_2"]
    classifier_keys = None
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    # 默认给人工复位 / 整理 stick 和工装预留 5 秒，仍可被
    # `record_demos.py` / `train_rlpd.py --inter_episode_pause_sec=...` 覆盖。
    inter_episode_pause_sec = 5.0
    online_rollout_save_interval_steps = 1000
    online_rollout_save_interval_minutes = 10
    checkpoint_save_interval_steps = 1000
    checkpoint_save_interval_minutes = 10
    # 兼容 repo 里仍引用旧字段名的脚本。
    buffer_period = online_rollout_save_interval_steps
    checkpoint_period = checkpoint_save_interval_steps
    steps_per_update = 50
    # Keep actor RPCs short because learner / logging I/O now retries in the
    # background instead of blocking the control loop.
    actor_client_timeout_ms = 500
    actor_update_interval_sec = 0.1
    encoder_type = "resnet-pretrained"
    # Let SpaceMouse and the learned policy control gripper open/close as part
    # of the task, instead of treating the stick as permanently pregrasped.
    # If you switch this task to fixed-gripper mode, also set
    # `EnvConfig.RESET_GRIPPER_STATE = "closed"` so reset and episode logic stay in sync.
    setup_mode = "single-arm-fixed-gripper"  # single-arm-learned-gripper

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        _warn_if_placeholder_calibration()

        env = InsertTheStickEnv(
            hz=EnvConfig.CONTROL_HZ,
            fake_env=fake_env,
            save_video=save_video,
            config=EnvConfig(),
        )
        if self.is_fixed_gripper_episode():
            # Remove the gripper command dimension so actor / demos only use
            # 6-DoF arm motion while the physical gripper state stays fixed.
            env = FixedGripperEnv(env)
        if not fake_env:
            env = SpacemouseIntervention(
                env,
                gripper_enabled=self.spacemouse_gripper_enabled(),
            )
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
        return self.wrap_reward_env(env, fake_env=fake_env, classifier=classifier)
