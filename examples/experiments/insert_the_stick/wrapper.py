import copy
import time

import numpy as np
import requests

from franka_env.envs.franka_env import FrankaEnv
from franka_env.utils.rotations import euler_2_quat


class InsertTheStickEnv(FrankaEnv):
    """Single-arm reset flow with task-specific collision-safe lifting."""

    def go_to_reset(self, joint_reset=False):
        """
        Move to the task reset pose while first lifting the tool to avoid collision
        with the stick or fixture.
        """
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)

        lift_pose = copy.deepcopy(self.currpos)
        lift_pose[2] = self.resetpos[2] + 0.04
        self.interpolate_move(lift_pose, timeout=1)

        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        if self.randomreset:
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self._send_pos_command(reset_pose)
        else:
            self._send_pos_command(self.resetpos.copy())
        time.sleep(0.5)

        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def reset(self, joint_reset=False, **kwargs):
        obs, info = super().reset(joint_reset=joint_reset, **kwargs)
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        return obs, info
