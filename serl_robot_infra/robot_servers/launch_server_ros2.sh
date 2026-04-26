#!/bin/bash
# Default ROS2 launch wrapper for the Flask robot server.
# This repository uses franka_server_ros2_v2.py as the only supported default.

set -euo pipefail

source_bash_env() {
    local file="$1"
    local restore_nounset=0

    # ROS setup scripts in Humble are not `set -u` safe.
    if [[ $- == *u* ]]; then
        restore_nounset=1
        set +u
    fi

    source "$file"

    if (( restore_nounset )); then
        set -u
    fi
}

# Source ROS2 and workspaces.
source_bash_env /opt/ros/humble/setup.bash
bash /home/pine/franka_ros2_ws/fix_serl_dsv.sh 2>/dev/null || true
source_bash_env /home/pine/franka_ros2_ws/install/setup.bash

ROBOT_IP="${ROBOT_IP:-172.16.0.2}"
ROBOT_TYPE="${ROBOT_TYPE:-fr3}"
GRIPPER_TYPE="${GRIPPER_TYPE:-Franka}"
RESET_JOINT_TARGET="${RESET_JOINT_TARGET:-0,0,0,-1.9,-0,2,0}"
FLASK_URL="${FLASK_URL:-127.0.0.1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

python franka_server_ros2_v2.py \
    --robot_ip="${ROBOT_IP}" \
    --robot_type="${ROBOT_TYPE}" \
    --gripper_type="${GRIPPER_TYPE}" \
    --reset_joint_target="${RESET_JOINT_TARGET}" \
    --flask_url="${FLASK_URL}"
