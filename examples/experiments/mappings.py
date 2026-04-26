from typing import Dict, Type

from experiments.config import DefaultTrainingConfig
from experiments.insert_the_stick.config import TrainConfig as InsertTheStickTrainConfig


CONFIG_MAPPING: Dict[str, Type[DefaultTrainingConfig]] = {
    "insert_the_stick": InsertTheStickTrainConfig,
}
