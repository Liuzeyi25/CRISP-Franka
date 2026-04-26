# HIL-SERL ROS1 -> ROS2 Migration Guide

This file is now a short archive note for the current checkout.

## Current Maintained Runtime

The supported Franka runtime path in this repository is:

- `serl_robot_infra/robot_servers/franka_server_ros2_v2.py`
- `serl_robot_infra/robot_servers/franka_gripper_server_ros2.py`
- `serl_robot_infra/robot_servers/launch_server_ros2.sh`
- `serl_robot_infra/serl_franka_controllers_ros2/`

For current bring-up, teleoperation, demo collection, and training, use:

- `docs/fr3_hilserl_guidance.md`

## What Has Been Removed From The Working Tree

The current repository no longer keeps the old ROS1 and legacy task paths that earlier migration notes described in detail, including:

- ROS1 robot servers and launch scripts
- `serl_franka_controllers/` (ROS1 controller package)
- `egg_flip_controller/`
- old task-specific experiment trees removed from `examples/experiments/`

## Why This File Is Short Now

The previous version of this document contained a full file-by-file ROS1 to ROS2 comparison. After the ROS1 stack and related legacy files were removed from the maintained checkout, that level of detail became more confusing than helpful for day-to-day use.

If you need the historical migration narrative, inspect git history from before the cleanup on 2026-04-22.
