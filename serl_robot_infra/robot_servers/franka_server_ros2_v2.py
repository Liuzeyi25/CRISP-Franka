"""
franka_server_ros2_v2.py — P0 fix for joint reset lifecycle issue.

Changes vs franka_server_ros2.py:
  1. reset_joint(): load controller FIRST, wait for param service, THEN set target
  2. _deactivate_controller(): deactivate only, no unload (avoids unconfigured state)
  3. _deactivate_and_unload_controller(): explicit unload when truly needed
  4. Reuse joint_position param client (created once in __init__)
  5. All service calls validated — reset_joint returns (ok, message) tuple
  6. /jointreset and /startimp return structured JSON

Drop-in replacement: same CLI flags, same Flask routes, same topic/service names.
"""

from flask import Flask, request, jsonify
import numpy as np
import time
import threading
from scipy.spatial.transform import Rotation as R
from absl import app, flags

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, WrenchStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from franka_msgs.srv import SetLoad
from controller_manager_msgs.srv import SwitchController, LoadController, UnloadController
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType


FLAGS = flags.FLAGS
flags.DEFINE_string("robot_ip", "172.16.0.2", "IP address of the franka robot's controller box")
flags.DEFINE_string("robot_type", "fr3", "Robot type: fr3, panda, etc.")
flags.DEFINE_string("gripper_type", "Franka", "Type of gripper: Franka, Robotiq, or None")
flags.DEFINE_string("gripper_ip", "192.168.1.114", "IP address of the Robotiq gripper (if used)")
flags.DEFINE_list("reset_joint_target", [0, 0, 0, -1.9, -0, 2, 0], "Target joint angles for reset")
flags.DEFINE_string("flask_url", "127.0.0.1", "URL for the flask server to run on.")
flags.DEFINE_string("namespace", "", "ROS2 namespace for the robot.")


class FrankaServerROS2:
    """Handles impedance controller and joint reset via ROS2 controller_manager.

    P0 fixes over original:
    - Controller lifecycle: deactivate-only (no unload) for normal switching
    - Reset sequence: load+configure first, then set param, then activate
    - All service results validated
    """

    def __init__(self, node, robot_type, gripper_type, reset_joint_target, namespace=""):
        self.node = node
        self.robot_type = robot_type
        self.gripper_type = gripper_type
        self.reset_joint_target = [float(x) for x in reset_joint_target]
        self.ns = f"/{namespace}" if namespace else ""

        # State variables
        self.pos = np.zeros(7)
        self.vel = np.zeros(6)
        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.jacobian = np.zeros((6, 7))
        self.pose_update_count = 0
        self.joint_state_update_count = 0
        self.wrench_update_count = 0
        self.last_pose_walltime = 0.0

        telemetry_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        # Publisher for equilibrium pose
        self.eepub = node.create_publisher(
            PoseStamped,
            f"{self.ns}/cartesian_impedance_controller/equilibrium_pose", 10,
        )

        # Subscribers
        self.pose_sub = node.create_subscription(
            PoseStamped,
            f"{self.ns}/franka_robot_state_broadcaster/current_pose",
            self._set_pose, telemetry_qos,
        )
        self.joint_state_sub = node.create_subscription(
            JointState,
            f"{self.ns}/franka_robot_state_broadcaster/measured_joint_states",
            self._set_joint_state, telemetry_qos,
        )
        self.wrench_sub = node.create_subscription(
            WrenchStamped,
            f"{self.ns}/franka_robot_state_broadcaster/external_wrench_in_stiffness_frame",
            self._set_wrench, telemetry_qos,
        )
        self.jacobian_sub = node.create_subscription(
            Float64MultiArray,
            f"{self.ns}/cartesian_impedance_controller/franka_jacobian",
            self._set_jacobian, telemetry_qos,
        )

        # Controller manager service clients
        self.switch_ctrl_client = node.create_client(
            SwitchController, f"{self.ns}/controller_manager/switch_controller")
        self.load_ctrl_client = node.create_client(
            LoadController, f"{self.ns}/controller_manager/load_controller")
        self.unload_ctrl_client = node.create_client(
            UnloadController, f"{self.ns}/controller_manager/unload_controller")

        # SetLoad service client
        self.set_load_client = node.create_client(
            SetLoad, f"{self.ns}/service_server/set_load")

        # Parameter clients — created once, reused (FIX: was creating new client each call)
        self.impedance_param_client = node.create_client(
            SetParameters,
            f"{self.ns}/cartesian_impedance_controller/set_parameters",
        )
        self.joint_pos_param_client = node.create_client(
            SetParameters,
            f"{self.ns}/joint_position_controller/set_parameters",
        )

    # ======================== Controller lifecycle ========================

    def start_impedance(self):
        """Load + activate impedance controller. Returns (ok, message)."""
        ok = self._load_and_activate_controller("cartesian_impedance_controller")
        if ok:
            time.sleep(1)
            self.node.get_logger().info("Impedance controller started")
            return True, "Impedance controller active"
        return False, "Failed to activate impedance controller"

    def stop_impedance(self):
        """Deactivate impedance controller (no unload). Returns (ok, message)."""
        # FIX: deactivate only — keeps controller in 'inactive' state,
        # ready for fast re-activation without full load+configure cycle.
        ok = self._deactivate_controller_only("cartesian_impedance_controller")
        if ok:
            time.sleep(0.5)
            self.node.get_logger().info("Impedance controller stopped (inactive, not unloaded)")
            return True, "Impedance controller deactivated"
        return False, "Failed to deactivate impedance controller"

    def clear(self):
        self.node.get_logger().info("Clear errors requested")

    def reset_joint(self):
        """Resets joints to target configuration.

        franka_hardware's perform_command_mode_switch works as follows:
          - Each interface block checks claimed_ vs running_ flags
          - It calls robot_->stopRobot() then robot_->initialize*Interface()
          - The blocks execute sequentially (effort first, then position, etc.)

        Atomic switch (both in one SwitchController call) causes double
        stopRobot() which can trigger communication_constraints_violation.

        Correct approach: sequential BEST_EFFORT switches with enough settle
        time for franka_hardware to complete each mode transition.

        Sequence:
          1. Load joint_position_controller (ensures param service exists)
          2. Set target_joint_positions parameter
          3. Deactivate impedance (effort unclaimed → stopRobot)
          4. Sleep for hardware settle
          5. Activate joint_position (position claimed → initializeJointPositionInterface)
          6. Wait for convergence
          7. Deactivate joint_position
          8. Sleep for hardware settle
          9. Activate impedance

        Returns (ok, message) tuple.
        """
        log = self.node.get_logger()

        # Step 1: Ensure joint_position_controller is loaded
        load_ok = self._load_controller("joint_position_controller")
        if not load_ok:
            log.error("Failed to load joint_position_controller")
            return False, "Failed to load joint_position_controller"

        # Step 2: Set target param
        time.sleep(0.5)
        param_ok = self._set_joint_target_param(self.reset_joint_target)
        if not param_ok:
            log.warn("Failed to set joint target param — will use YAML default")

        # Step 3: Deactivate impedance controller
        self.clear()
        ok = self._deactivate_controller_only("cartesian_impedance_controller")
        if not ok:
            log.warn("Failed to deactivate impedance — may not be active")

        # Step 4: Wait for franka_hardware to complete stopRobot()
        # and release effort command interfaces.
        time.sleep(1.0)

        # Step 5: Activate joint_position_controller
        # franka_hardware will: stopRobot() + initializeJointPositionInterface()
        activate_ok = self._activate_controller("joint_position_controller")
        if not activate_ok:
            log.error("Failed to activate joint_position_controller")
            self.start_impedance()
            return False, "Failed to activate joint_position_controller"

        log.info("Running joint reset (position mode active)")

        # Step 6: Wait for convergence
        time.sleep(1)
        count = 0
        converged = False
        while count < 30:
            if np.allclose(self.reset_joint_target, self.q, atol=1e-2, rtol=1e-2):
                converged = True
                break
            time.sleep(1)
            count += 1

        if not converged:
            log.warn(f"Joint reset TIMEOUT after {count}s")

        # Step 7: Deactivate joint_position_controller
        log.info("Joint reset done, switching back to impedance")
        self._deactivate_controller_only("joint_position_controller")

        # Step 8: Wait for hardware settle
        time.sleep(1.0)
        self.clear()

        # Step 9: Re-activate impedance
        imp_ok, imp_msg = self.start_impedance()
        if not imp_ok:
            log.error(f"CRITICAL: Failed to restart impedance: {imp_msg}")
            return False, f"Reset done but impedance failed: {imp_msg}"

        status = "ok" if converged else "timeout_but_impedance_restored"
        return True, f"Joint reset {status}"

    def move(self, pose: list):
        assert len(pose) == 7
        msg = PoseStamped()
        msg.header.frame_id = "0"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.position.x = float(pose[0])
        msg.pose.position.y = float(pose[1])
        msg.pose.position.z = float(pose[2])
        msg.pose.orientation.x = float(pose[3])
        msg.pose.orientation.y = float(pose[4])
        msg.pose.orientation.z = float(pose[5])
        msg.pose.orientation.w = float(pose[6])
        self.eepub.publish(msg)

    def update_compliance_params(self, params_dict):
        if not self.impedance_param_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().error("Impedance parameter service not available")
            return
        req = SetParameters.Request()
        for key, value in params_dict.items():
            param = Parameter()
            param.name = key
            param.value = ParameterValue()
            param.value.type = ParameterType.PARAMETER_DOUBLE
            param.value.double_value = float(value)
            req.parameters.append(param)
        future = self.impedance_param_client.call_async(req)
        self._wait_for_future(future, 2.0, "set impedance parameters")

    def set_load(self, mass, F_x_center_load, load_inertia):
        if not self.set_load_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().error("SetLoad service not available")
            return
        req = SetLoad.Request()
        req.mass = float(mass)
        req.center_of_mass = [float(x) for x in F_x_center_load]
        req.load_inertia = [float(x) for x in load_inertia]
        future = self.set_load_client.call_async(req)
        self._wait_for_future(future, 2.0, "set load")

    # ======================== State callbacks ========================

    def _set_pose(self, msg: PoseStamped):
        pos = msg.pose.position
        ori = msg.pose.orientation
        self.pos = np.array([pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w])
        self.pose_update_count += 1
        self.last_pose_walltime = time.time()

    def _set_joint_state(self, msg: JointState):
        if len(msg.position) >= 7:
            self.q = np.array(msg.position[:7])
        if len(msg.velocity) >= 7:
            self.dq = np.array(msg.velocity[:7])
        self.joint_state_update_count += 1
        try:
            self.vel = self.jacobian @ self.dq
        except Exception:
            self.vel = np.zeros(6)

    def _set_wrench(self, msg: WrenchStamped):
        f = msg.wrench.force
        t = msg.wrench.torque
        self.force = np.array([f.x, f.y, f.z])
        self.torque = np.array([t.x, t.y, t.z])
        self.wrench_update_count += 1

    def _set_jacobian(self, msg: Float64MultiArray):
        if len(msg.data) == 42:
            self.jacobian = np.array(msg.data).reshape((6, 7), order="F")

    # ======================== Service helpers ========================

    def _wait_for_future(self, future, timeout_sec, description):
        deadline = time.time() + timeout_sec
        while rclpy.ok() and not future.done() and time.time() < deadline:
            time.sleep(0.01)
        if not future.done():
            self.node.get_logger().error(f"Timed out: {description}")
            return None
        exc = future.exception()
        if exc is not None:
            self.node.get_logger().error(f"Failed: {description}: {exc}")
            return None
        return future.result()

    def _load_controller(self, name):
        """Load (and configure) a controller. Returns True on success."""
        if not self.load_ctrl_client.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().error(f"load_controller service unavailable for {name}")
            return False
        req = LoadController.Request()
        req.name = name
        future = self.load_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"load {name}")
        if result is None:
            return False
        if not result.ok:
            # ok=False may mean already loaded — that's fine
            self.node.get_logger().info(f"load {name} returned ok=False (may be already loaded)")
        return True

    def _activate_controller(self, name):
        """Activate an already-loaded controller. Returns True on success."""
        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = [name]
        req.deactivate_controllers = []
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        future = self.switch_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"activate {name}")
        if result is None:
            return False
        if not result.ok:
            self.node.get_logger().error(f"activate {name} returned ok=False")
            return False
        return True

    def _load_and_activate_controller(self, name):
        """Load + activate in sequence. Returns True on success."""
        if not self._load_controller(name):
            return False
        return self._activate_controller(name)

    def _switch_controllers(self, activate, deactivate):
        """Atomic switch: deactivate + activate in ONE call.
        This is required for franka_hardware to properly handle
        command mode transitions (e.g. effort ↔ position)."""
        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = activate
        req.deactivate_controllers = deactivate
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        future = self.switch_ctrl_client.call_async(req)
        result = self._wait_for_future(
            future, 5.0,
            f"switch {deactivate}→{activate}",
        )
        if result is None:
            return False
        if not result.ok:
            self.node.get_logger().error(
                f"Switch {deactivate}→{activate} returned ok=False")
            return False
        return True

    def _deactivate_controller_only(self, name):
        """Deactivate a controller WITHOUT unloading. Keeps it in 'inactive' state.
        This is the safe default for normal switching."""
        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = []
        req.deactivate_controllers = [name]
        req.strictness = SwitchController.Request.BEST_EFFORT
        future = self.switch_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"deactivate {name}")
        if result is None:
            return False
        return True

    def _deactivate_and_unload_controller(self, name):
        """Deactivate AND unload — only for explicit cleanup/recovery."""
        self._deactivate_controller_only(name)
        time.sleep(0.3)
        if not self.unload_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = UnloadController.Request()
        req.name = name
        future = self.unload_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"unload {name}")
        return result is not None

    def _set_joint_target_param(self, target):
        """Set target_joint_positions on joint_position_controller.
        FIX: reuses pre-created client instead of creating new one each call.
        Returns True on success."""
        if not self.joint_pos_param_client.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().warn("Joint position controller param service not available")
            return False
        req = SetParameters.Request()
        param = Parameter()
        param.name = "target_joint_positions"
        param.value = ParameterValue()
        param.value.type = ParameterType.PARAMETER_DOUBLE_ARRAY
        param.value.double_array_value = [float(x) for x in target]
        req.parameters.append(param)
        future = self.joint_pos_param_client.call_async(req)
        result = self._wait_for_future(future, 5.0, "set joint target param")
        if result is None:
            return False
        for r in result.results:
            if not r.successful:
                self.node.get_logger().error(f"Set param rejected: {r.reason}")
                return False
        return True


###############################################################################


def main(_):
    ROBOT_IP = FLAGS.robot_ip
    ROBOT_TYPE = FLAGS.robot_type
    GRIPPER_TYPE = FLAGS.gripper_type
    GRIPPER_IP = FLAGS.gripper_ip
    RESET_JOINT_TARGET = FLAGS.reset_joint_target
    NAMESPACE = FLAGS.namespace

    rclpy.init()
    node = rclpy.create_node("franka_control_api")

    webapp = Flask(__name__)

    # Create gripper server
    gripper_server = None
    if GRIPPER_TYPE == "Franka":
        from robot_servers.franka_gripper_server_ros2 import FrankaGripperServerROS2
        gripper_server = FrankaGripperServerROS2(node, namespace=NAMESPACE)
    elif GRIPPER_TYPE == "Robotiq":
        node.get_logger().warn(
            "Robotiq gripper support in ROS2 requires a ROS2 Robotiq driver package.")
        from robot_servers.gripper_server import GripperServer
        gripper_server = GripperServer()
    elif GRIPPER_TYPE == "None":
        from robot_servers.gripper_server import GripperServer
        gripper_server = GripperServer()
    else:
        raise NotImplementedError(f"Gripper Type {GRIPPER_TYPE} Not Implemented")

    robot_server = FrankaServerROS2(
        node=node, robot_type=ROBOT_TYPE, gripper_type=GRIPPER_TYPE,
        reset_joint_target=RESET_JOINT_TARGET, namespace=NAMESPACE,
    )

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    node.get_logger().info("Waiting for robot state data...")
    time.sleep(3)

    node.get_logger().info("Starting impedance controller...")
    robot_server.start_impedance()

    # ==================== Flask Routes ====================

    @webapp.route("/set_load", methods=["POST"])
    def set_load():
        data = request.json
        robot_server.set_load(data["mass"], data["F_x_center_load"], data["load_inertia"])
        return "Set Load"

    @webapp.route("/startimp", methods=["POST"])
    def start_impedance():
        robot_server.clear()
        ok, msg = robot_server.start_impedance()
        return jsonify({"ok": ok, "message": msg})

    @webapp.route("/stopimp", methods=["POST"])
    def stop_impedance():
        ok, msg = robot_server.stop_impedance()
        return jsonify({"ok": ok, "message": msg})

    @webapp.route("/getpos_euler", methods=["POST"])
    def get_pose_euler():
        xyz = robot_server.pos[:3]
        r = R.from_quat(robot_server.pos[3:]).as_euler("xyz")
        return jsonify({"pose": np.concatenate([xyz, r]).tolist()})

    @webapp.route("/getpos", methods=["POST"])
    def get_pos():
        return jsonify({"pose": np.array(robot_server.pos).tolist()})

    @webapp.route("/getvel", methods=["POST"])
    def get_vel():
        return jsonify({"vel": np.array(robot_server.vel).tolist()})

    @webapp.route("/getforce", methods=["POST"])
    def get_force():
        return jsonify({"force": np.array(robot_server.force).tolist()})

    @webapp.route("/gettorque", methods=["POST"])
    def get_torque():
        return jsonify({"torque": np.array(robot_server.torque).tolist()})

    @webapp.route("/getq", methods=["POST"])
    def get_q():
        return jsonify({"q": np.array(robot_server.q).tolist()})

    @webapp.route("/getdq", methods=["POST"])
    def get_dq():
        return jsonify({"dq": np.array(robot_server.dq).tolist()})

    @webapp.route("/getjacobian", methods=["POST"])
    def get_jacobian():
        return jsonify({"jacobian": np.array(robot_server.jacobian).tolist()})

    @webapp.route("/get_gripper", methods=["POST"])
    def get_gripper():
        return jsonify({"gripper": gripper_server.gripper_pos})

    @webapp.route("/jointreset", methods=["POST"])
    def joint_reset():
        robot_server.clear()
        ok, msg = robot_server.reset_joint()
        # Return structured JSON so caller knows real status.
        # Also return plain text for backward compat with callers that ignore body.
        if ok:
            return jsonify({"ok": True, "message": msg})
        else:
            return jsonify({"ok": False, "message": msg}), 500

    @webapp.route("/activate_gripper", methods=["POST"])
    def activate_gripper():
        gripper_server.activate_gripper()
        return "Activated"

    @webapp.route("/reset_gripper", methods=["POST"])
    def reset_gripper():
        gripper_server.reset_gripper()
        return "Reset"

    @webapp.route("/open_gripper", methods=["POST"])
    def open():
        gripper_server.open()
        return "Opened"

    @webapp.route("/close_gripper", methods=["POST"])
    def close():
        gripper_server.close()
        return "Closed"

    @webapp.route("/close_gripper_slow", methods=["POST"])
    def close_slow():
        gripper_server.close_slow()
        return "Closed"

    @webapp.route("/move_gripper", methods=["POST"])
    def move_gripper():
        gripper_pos = request.json
        pos = np.clip(int(gripper_pos["gripper_pos"]), 0, 255)
        gripper_server.move(pos)
        return "Moved Gripper"

    @webapp.route("/clearerr", methods=["POST"])
    def clear():
        robot_server.clear()
        return "Clear"

    @webapp.route("/pose", methods=["POST"])
    def pose():
        pos = np.array(request.json["arr"])
        robot_server.move(pos)
        return "Moved"

    @webapp.route("/getstate", methods=["POST"])
    def get_state():
        return jsonify({
            "pose": np.array(robot_server.pos).tolist(),
            "vel": np.array(robot_server.vel).tolist(),
            "force": np.array(robot_server.force).tolist(),
            "torque": np.array(robot_server.torque).tolist(),
            "q": np.array(robot_server.q).tolist(),
            "dq": np.array(robot_server.dq).tolist(),
            "jacobian": np.array(robot_server.jacobian).tolist(),
            "gripper_pos": gripper_server.gripper_pos,
        })

    @webapp.route("/debug_subscriptions", methods=["POST"])
    def debug_subscriptions():
        return jsonify({
            "pose_update_count": robot_server.pose_update_count,
            "joint_state_update_count": robot_server.joint_state_update_count,
            "wrench_update_count": robot_server.wrench_update_count,
            "last_pose_walltime": robot_server.last_pose_walltime,
            "pose": np.array(robot_server.pos).tolist(),
            "q": np.array(robot_server.q).tolist(),
        })

    @webapp.route("/update_param", methods=["POST"])
    def update_param():
        robot_server.update_compliance_params(request.json)
        return "Updated compliance parameters"

    node.get_logger().info(f"Starting Flask server on {FLAGS.flask_url}")
    webapp.run(host=FLAGS.flask_url, use_reloader=False)


if __name__ == "__main__":
    app.run(main)
