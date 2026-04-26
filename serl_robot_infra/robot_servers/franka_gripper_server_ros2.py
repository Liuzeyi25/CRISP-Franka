"""
ROS2 version of franka_gripper_server.py
Uses rclpy action clients to control the Franka gripper via franka_gripper actions.
"""
import threading
import time

import numpy as np
import rclpy
from rclpy.action import ActionClient
from franka_msgs.action import Grasp, Move
from sensor_msgs.msg import JointState

from robot_servers.gripper_server import GripperServer


class FrankaGripperServerROS2(GripperServer):
    def __init__(self, node, namespace=""):
        super().__init__()
        self.node = node
        ns = f"/{namespace}" if namespace else ""
        self.has_gripper_state = False

        # Action clients for gripper control
        self.move_client = ActionClient(node, Move, f"{ns}/franka_gripper/move")
        self.grasp_client = ActionClient(node, Grasp, f"{ns}/franka_gripper/grasp")

        # Subscriber for gripper joint state
        self.gripper_sub = node.create_subscription(
            JointState,
            f"{ns}/franka_gripper/joint_states",
            self._update_gripper,
            10,
        )
        self.binary_gripper_pose = 0
        self._goal_lock = threading.Lock()
        self._goal_in_flight = False
        self._goal_kind = None
        self._goal_handle = None
        self._goal_sent_at = 0.0
        self._goal_timeout_sec = 1.0
        self._goal_token = 0
        self._active_goal_token = None
        self._pending_goal_request = None

        # Wait for action servers
        self.node.get_logger().info("Waiting for franka_gripper action servers...")
        self.move_client.wait_for_server(timeout_sec=10.0)
        self.grasp_client.wait_for_server(timeout_sec=10.0)
        self.node.get_logger().info("Franka gripper action servers connected")

    def _gripper_pos_scalar(self):
        return float(np.asarray(self.gripper_pos).reshape(-1)[0])

    def _is_open(self):
        return self.has_gripper_state and self._gripper_pos_scalar() >= 0.95

    def _is_closed(self):
        return self.has_gripper_state and self._gripper_pos_scalar() <= 0.05

    def _clear_goal_state(self, goal_kind=None, goal_token=None):
        with self._goal_lock:
            if goal_kind is not None and self._goal_kind != goal_kind:
                return
            if goal_token is not None and self._active_goal_token != goal_token:
                return
            self._goal_in_flight = False
            self._goal_kind = None
            self._goal_handle = None
            self._goal_sent_at = 0.0
            self._active_goal_token = None

    def _start_goal_request(self, request):
        with self._goal_lock:
            if self._goal_in_flight:
                return
            self._goal_token += 1
            goal_token = self._goal_token
            self._goal_in_flight = True
            self._goal_kind = request["goal_kind"]
            self._goal_handle = None
            self._goal_sent_at = time.time()
            self._active_goal_token = goal_token

        future = request["client"].send_goal_async(request["goal"])
        future.add_done_callback(
            lambda fut, command=request["goal_kind"], token=goal_token: self._handle_goal_response(
                fut, command, token
            )
        )
        self.binary_gripper_pose = request["binary_pose"]

    def _dispatch_pending_goal(self):
        with self._goal_lock:
            if self._goal_in_flight or self._pending_goal_request is None:
                return
            request = self._pending_goal_request
            self._pending_goal_request = None
        self._start_goal_request(request)

    def _send_goal(self, client, goal, goal_kind: str, binary_pose: int):
        now = time.time()
        goal_handle = None
        goal_token = None
        current_goal_kind = None
        with self._goal_lock:
            if (
                self._goal_in_flight
                and self._goal_kind == goal_kind
                and (now - self._goal_sent_at) < self._goal_timeout_sec
            ):
                return
            if self._goal_in_flight:
                self._pending_goal_request = {
                    "client": client,
                    "goal": goal,
                    "goal_kind": goal_kind,
                    "binary_pose": binary_pose,
                }
                goal_handle = self._goal_handle
                goal_token = self._active_goal_token
                current_goal_kind = self._goal_kind
            else:
                self._pending_goal_request = None

        if goal_handle is not None:
            cancel_future = goal_handle.cancel_goal_async()
            cancel_future.add_done_callback(
                lambda fut, command=current_goal_kind, token=goal_token: self._handle_cancel_result(
                    fut, command, token
                )
            )
            return

        if current_goal_kind is None:
            self._start_goal_request(
                {
                    "client": client,
                    "goal": goal,
                    "goal_kind": goal_kind,
                    "binary_pose": binary_pose,
                }
            )

    def _handle_goal_response(self, future, goal_kind: str, goal_token: int):
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.node.get_logger().error(
                f"Failed to send {goal_kind} gripper goal: {exc}"
            )
            self._clear_goal_state(goal_kind, goal_token)
            self._dispatch_pending_goal()
            return

        if goal_handle is None or not goal_handle.accepted:
            self.node.get_logger().warn(f"{goal_kind} gripper goal was rejected")
            self._clear_goal_state(goal_kind, goal_token)
            self._dispatch_pending_goal()
            return

        with self._goal_lock:
            if self._active_goal_token != goal_token:
                return
            self._goal_handle = goal_handle
            pending_goal_exists = self._pending_goal_request is not None

        if pending_goal_exists:
            cancel_future = goal_handle.cancel_goal_async()
            cancel_future.add_done_callback(
                lambda fut, command=goal_kind, token=goal_token: self._handle_cancel_result(
                    fut, command, token
                )
            )
            return

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda fut, command=goal_kind, token=goal_token: self._handle_goal_result(
                fut, command, token
            )
        )

    def _handle_cancel_result(self, future, goal_kind: str, goal_token: int):
        try:
            future.result()
        except Exception as exc:
            self.node.get_logger().warn(
                f"Failed to cancel {goal_kind} gripper goal cleanly: {exc}"
            )
        finally:
            self._clear_goal_state(goal_kind, goal_token)
            self._dispatch_pending_goal()

    def _handle_goal_result(self, future, goal_kind: str, goal_token: int):
        try:
            future.result()
        except Exception as exc:
            self.node.get_logger().error(
                f"{goal_kind} gripper goal failed while executing: {exc}"
            )
        finally:
            self._clear_goal_state(goal_kind, goal_token)
            self._dispatch_pending_goal()

    def open(self):
        if self._is_open():
            return
        goal = Move.Goal()
        goal.width = 0.09
        goal.speed = 0.3
        self._send_goal(self.move_client, goal, "open", 0)

    def close(self):
        if self._is_closed():
            return
        goal = Grasp.Goal()
        goal.width = 0.01
        goal.speed = 0.3
        goal.epsilon.inner = 1.0
        goal.epsilon.outer = 1.0
        goal.force = 130.0
        self._send_goal(self.grasp_client, goal, "close", 1)

    def close_slow(self):
        if self._is_closed():
            return
        goal = Grasp.Goal()
        goal.width = 0.01
        goal.speed = 0.1
        goal.epsilon.inner = 1.0
        goal.epsilon.outer = 1.0
        goal.force = 130.0
        self._send_goal(self.grasp_client, goal, "close", 1)

    def move(self, position: int):
        """Move the gripper to a specific position in range [0, 255]"""
        goal = Move.Goal()
        goal.width = float(position / (255 * 10))  # width in [0, 0.1]m
        goal.speed = 0.3
        self.move_client.send_goal_async(goal)

    def _update_gripper(self, msg):
        """Internal callback to get the latest gripper position."""
        if len(msg.position) > 0:
            self.gripper_pos = np.sum(msg.position) / 0.08
            self.has_gripper_state = True
            self.binary_gripper_pose = int(self.gripper_pos <= 0.05)
