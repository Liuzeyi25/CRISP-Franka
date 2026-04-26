# Franka Episode Endings

This note summarizes how the current Franka real-robot stack ends an episode under the manual keyboard reward setup used by tasks such as `insert_the_stick`.

## Scope

This table describes the behavior when the environment is wrapped by `KeyboardSuccessWrapper`, which is the default path for tasks with:

- `reward_mode = "manual_keyboard"`
- `success_key = "space"`
- `failure_key = "f"`

Code paths:

- Base environment termination: `serl_robot_infra/franka_env/envs/franka_env.py`
- Manual success/failure override: `serl_robot_infra/franka_env/envs/wrappers.py`

## Episode Ending Table

| Trigger | Where it is handled | Immediate effect | Reward | Done | Success / failure labels | Typical use |
|---|---|---|---:|---:|---|---|
| `SPACE` | `KeyboardSuccessWrapper.step()` | Marks the current episode as a successful ending | `1` | `True` | `manual_success=True`, `succeed=True`, `episode_success=True`, `episode_failure=False` | Human confirms that the current trajectory should count as success |
| `f` | `KeyboardSuccessWrapper.step()` | Marks the current episode as a failed ending and resets on the next loop | `0` | `True` | `manual_failure=True`, `succeed=False`, `episode_success=False`, `episode_failure=True` | Human aborts a bad rollout and explicitly records it as failure |
| Timeout (`curr_path_length >= max_episode_length`) | `FrankaEnv.step()` | Ends the episode automatically when the max step budget is exhausted | `0` | `True` | `succeed=False`, `episode_success=False`, `episode_failure=True`, `time_limit_reached=True`, `time_limit_failure=True` | Automatic failure when the trajectory took too long without success |
| `ESC` | `FrankaEnv` keyboard listener sets `self.terminate=True`, then `FrankaEnv.step()` ends the episode | Software-level abort of the current episode | `0` | `True` | `succeed=False`, `episode_success=False`, `episode_failure=True`, `keyboard_terminated=True`, `keyboard_terminated_failure=True` | Human force-ends the current episode when the rollout should stop immediately |

## Important Distinctions

### `f` vs `ESC`

- `f` is the manual failure label in `KeyboardSuccessWrapper`.
- `ESC` is a lower-level environment termination signal.
- Both end the current episode with failure semantics, but they mean different things:
  - `f`: "This rollout is a failure."
  - `ESC`: "Stop this episode now."

### `SPACE` vs automatic reward

- Under the current manual-keyboard setup, `SPACE` is the main success signal.
- The base `FrankaEnv` still has a `compute_reward()` function, but for the current manual setup the outer wrapper is what determines the final success/failure outcome used by training and evaluation.

## Logging / Training Interpretation

For the current Franka training scripts, episode success is effectively counted from the returned `reward`:

- successful ending: `reward = 1`
- unsuccessful ending: `reward = 0`

The explicit outcome fields in `info` are there to make post-hoc analysis easier:

- `succeed`
- `episode_success`
- `episode_failure`
- `manual_success`
- `manual_failure`
- `time_limit_reached`
- `time_limit_failure`
- `keyboard_terminated`
- `keyboard_terminated_failure`

## Practical Recommendation

When analyzing replay buffers, logs, or videos:

- use `reward` or `episode_success` to count success
- use `episode_failure` to count all failed endings
- use `manual_failure`, `time_limit_failure`, and `keyboard_terminated_failure` to split failures by cause

The current checkout no longer includes the old HG-Dagger evaluation script, so the episode-ending paths listed above are the relevant ones for the maintained Franka workflow.
