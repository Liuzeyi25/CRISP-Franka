from __future__ import annotations

import importlib.util
from types import ModuleType

from absl import logging as absl_logging


def _load_checkpoints_without_tensorflow() -> ModuleType:
    """Import Flax checkpoints without triggering TensorFlow-backed gfile.

    The training scripts only read and write local paths on franka, so Flax's native
    filesystem shim is enough and keeps startup logs free of TensorFlow CPU/GPU noise.
    """

    original_find_spec = importlib.util.find_spec
    previous_verbosity = absl_logging.get_verbosity()

    def patched_find_spec(name: str, *args, **kwargs):
        if name == "tensorflow":
            return None
        return original_find_spec(name, *args, **kwargs)

    try:
        absl_logging.set_verbosity(absl_logging.ERROR)
        importlib.util.find_spec = patched_find_spec
        from flax.training import checkpoints as flax_checkpoints

        return flax_checkpoints
    finally:
        importlib.util.find_spec = original_find_spec
        absl_logging.set_verbosity(previous_verbosity)


checkpoints = _load_checkpoints_without_tensorflow()
