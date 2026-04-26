# Training on Franka Arm Walkthrough

This repository now keeps a single maintained real-robot example task:
`insert_the_stick`.

For the current FR3 + ROS2 workflow, use
[fr3_hilserl_guidance.md](./fr3_hilserl_guidance.md) as the primary guide.

## Supported task

- `examples/experiments/insert_the_stick/`

## Recommended entry points

- Robot server: `serl_robot_infra/robot_servers/launch_server_ros2.sh`
- Actor: `examples/experiments/insert_the_stick/run_actor.sh`
- Learner: `examples/experiments/insert_the_stick/run_learner.sh`

## Notes

- Historical task folders such as RAM insertion, USB pickup insertion, object
  handover, and egg flip are no longer part of the maintained workflow in this
  worktree.
- If you need the previous multi-task walkthrough, recover it from git history
  instead of relying on the current tree.
