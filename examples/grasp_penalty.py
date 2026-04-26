from __future__ import annotations

import numpy as np


DEFAULT_GRASP_PENALTY = 0.1
GRIPPER_OPEN_THRESHOLD = 0.95
GRIPPER_ACTION_THRESHOLD = 0.5


def _scalar_or_none(value) -> float | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.size == 0:
        return None
    return float(array.reshape(-1)[-1])


def _gripper_positions_from_state(state) -> list[float]:
    if isinstance(state, dict):
        positions: list[float] = []
        for key in ("left_gripper_pose", "right_gripper_pose", "gripper_pose"):
            if key in state:
                scalar = _scalar_or_none(state[key])
                if scalar is not None:
                    positions.append(scalar)
        if positions:
            return positions

        for key in sorted(state):
            if not key.endswith("gripper_pose"):
                continue
            scalar = _scalar_or_none(state[key])
            if scalar is not None:
                positions.append(scalar)
        return positions

    scalar = _scalar_or_none(state)
    return [] if scalar is None else [scalar]


def infer_gripper_positions(observations) -> list[float]:
    if not isinstance(observations, dict) or "state" not in observations:
        return []
    return _gripper_positions_from_state(observations["state"])


def infer_gripper_actions(actions) -> list[float]:
    if actions is None:
        return []
    action_array = np.asarray(actions)
    if action_array.size == 0:
        return []
    flat = action_array.reshape(-1)
    if flat.size >= 14:
        return [float(flat[6]), float(flat[13])]
    if flat.size >= 7:
        return [float(flat[-1])]
    return []


def compute_grasp_penalty_from_observation_and_action(
    observations,
    actions,
    penalty: float = DEFAULT_GRASP_PENALTY,
    open_threshold: float = GRIPPER_OPEN_THRESHOLD,
    action_threshold: float = GRIPPER_ACTION_THRESHOLD,
) -> float:
    if penalty <= 0:
        return 0.0

    gripper_actions = infer_gripper_actions(actions)
    gripper_positions = infer_gripper_positions(observations)
    if not gripper_actions or not gripper_positions:
        return 0.0

    if len(gripper_positions) == 1 and len(gripper_actions) > 1:
        action_position_pairs = [(gripper_actions[-1], gripper_positions[0])]
    else:
        action_position_pairs = list(zip(gripper_actions, gripper_positions))

    total_penalty = 0.0
    for gripper_action, gripper_position in action_position_pairs:
        if gripper_action < -action_threshold and gripper_position > open_threshold:
            total_penalty -= float(penalty)
        elif gripper_action > action_threshold and gripper_position < open_threshold:
            total_penalty -= float(penalty)
    return float(total_penalty)


def ensure_grasp_penalty(transition: dict, penalty: float = DEFAULT_GRASP_PENALTY) -> float:
    if "grasp_penalty" in transition:
        transition["grasp_penalty"] = float(transition["grasp_penalty"])
        return transition["grasp_penalty"]

    info = transition.get("infos")
    if isinstance(info, dict) and "grasp_penalty" in info:
        transition["grasp_penalty"] = float(info["grasp_penalty"])
        return transition["grasp_penalty"]

    transition["grasp_penalty"] = compute_grasp_penalty_from_observation_and_action(
        transition.get("observations"),
        transition.get("actions"),
        penalty=penalty,
    )
    if isinstance(info, dict):
        info["grasp_penalty"] = transition["grasp_penalty"]
    return transition["grasp_penalty"]
