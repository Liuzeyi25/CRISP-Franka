import copy
import os
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pickle as pkl
import datetime
from absl import app, flags

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 200, "Number of successful transistions to collect.")


success_key = False


def _enter_experiment_dir(exp_name: str) -> Path:
    exp_dir = Path(__file__).resolve().parent / "experiments" / exp_name
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
    os.chdir(exp_dir)
    return exp_dir


def on_press(key):
    global success_key
    try:
        if str(key) == "Key.space":
            success_key = True
    except AttributeError:
        pass


def main(_):
    global success_key
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    exp_dir = _enter_experiment_dir(FLAGS.exp_name)
    print(f"Experiment: {FLAGS.exp_name}")
    print(f"working_dir: {exp_dir}")
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    if not config.uses_classifier_reward():
        raise SystemExit(
            f"`{FLAGS.exp_name}` is configured for manual keyboard reward, so "
            "`record_success_fail.py` is not part of the maintained workflow. "
            "Use `record_demos.py` instead, press SPACE to mark success, and press f to end the "
            "current trajectory as failure."
        )

    try:
        from pynput import keyboard
    except ImportError as exc:
        keyboard = None
        print(f"Warning: keyboard listener unavailable ({exc}).")
    else:
        listener = keyboard.Listener(on_press=on_press)
        listener.start()

    env = config.get_environment(fake_env=False, save_video=False, classifier=False)

    obs, _ = env.reset()
    successes = []
    failures = []
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)

    while len(successes) < success_needed:
        actions = np.zeros(env.action_space.sample().shape)
        next_obs, rew, done, truncated, info = env.step(actions)
        if "intervene_action" in info:
            actions = info["intervene_action"]

        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
            )
        )
        obs = next_obs
        if success_key:
            successes.append(transition)
            pbar.update(1)
            success_key = False
        else:
            failures.append(transition)

        if done or truncated:
            obs, _ = env.reset()

    if not os.path.exists("./classifier_data"):
        os.makedirs("./classifier_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./classifier_data/{FLAGS.exp_name}_{success_needed}_success_images_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(successes, f)
        print(f"saved {success_needed} successful transitions to {file_name}")

    file_name = f"./classifier_data/{FLAGS.exp_name}_failure_images_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(failures, f)
        print(f"saved {len(failures)} failure transitions to {file_name}")


if __name__ == "__main__":
    app.run(main)
