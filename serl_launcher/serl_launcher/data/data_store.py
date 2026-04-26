from threading import Lock
from typing import Union, Iterable, Optional

import gymnasium as gym
import jax
import numpy as np
from flax.core import frozen_dict
from serl_launcher.data.replay_buffer import ReplayBuffer
from serl_launcher.data.memory_efficient_replay_buffer import (
    MemoryEfficientReplayBuffer,
)

from agentlace.data.data_store import DataStoreBase


class ReplayBufferDataStore(ReplayBuffer, DataStoreBase):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
    ):
        ReplayBuffer.__init__(self, observation_space, action_space, capacity)
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()

    # ensure thread safety
    def insert(self, *args, **kwargs):
        with self._lock:
            super(ReplayBufferDataStore, self).insert(*args, **kwargs)

    # ensure thread safety
    def sample(self, *args, **kwargs):
        with self._lock:
            return super(ReplayBufferDataStore, self).sample(*args, **kwargs)

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        raise NotImplementedError  # TODO


class MemoryEfficientReplayBufferDataStore(MemoryEfficientReplayBuffer, DataStoreBase):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        image_keys: Iterable[str] = ("image",),
        include_grasp_penalty: Optional[bool] = False,
        include_label: Optional[bool] = False,
        include_alpha_correction: Optional[bool] = False,
        include_segment_ids: Optional[bool] = False,
        **kwargs,
    ):
        MemoryEfficientReplayBuffer.__init__(
            self, observation_space, action_space, capacity,
            pixel_keys=image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_label=include_label,
            include_alpha_correction=include_alpha_correction,
            include_segment_ids=include_segment_ids,
            **kwargs,
        )
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()

    # ensure thread safety
    def insert(self, *args, **kwargs):
        with self._lock:
            super(MemoryEfficientReplayBufferDataStore, self).insert(*args, **kwargs)

    # ensure thread safety
    def sample(self, *args, **kwargs):
        with self._lock:
            return super(MemoryEfficientReplayBufferDataStore, self).sample(
                *args, **kwargs
            )

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        raise NotImplementedError  # TODO (MemoryEfficientReplayBufferDataStore)


# =============================================================================
# [HIL-SERL Module 3] 干预偏好对缓冲区
# =============================================================================

from collections import deque


class PreferenceBufferDataStore(DataStoreBase):
    """
    轻量级干预偏好对缓冲区，存储 Module 3（BC 策略学习）和 Module 2（A_cf 计算）所需数据。

    每条数据代表一个干预事件的起始时刻 t_i，包含：
      - observations:   s_{t_i}，干预发生时的状态
      - human_actions:  a^h，操作员给出的替代动作
      - policy_actions: a^π_old，干预时策略的实际输出（用于 A_cf 计算）
      - segment_ids:    对应次优片段的全局唯一 ID（用于 get_by_segment_ids 匹配）
      - bc_weight:      (可选) 干预后衰减权重，1.0=干预点本身，<1.0=干预后附加 BC 引导

    线程安全：actor 写入（TrainerClient 端），learner 读取（TrainerServer 端），Lock 保护。
    """

    def __init__(self, capacity: int = 5000):
        super().__init__(capacity)
        self._capacity = capacity
        self._buffer: deque = deque(maxlen=capacity)
        self._lock = Lock()

    def insert(self, data: dict):
        with self._lock:
            self._buffer.append(data)

    def sample(self, batch_size: int) -> Optional[frozen_dict.FrozenDict]:
        """
        随机采样 batch_size 条偏好数据，返回 FrozenDict。
        数据不足 batch_size 时允许重复采样（replace=True）。
        """
        with self._lock:
            n = len(self._buffer)
            if n == 0:
                return None
            indices = np.random.choice(n, size=batch_size, replace=(n < batch_size))
            items = [self._buffer[i] for i in indices]

        batch = {}
        for key in items[0].keys():
            vals = [item[key] for item in items]
            if isinstance(vals[0], dict):
                batch[key] = {}
                for sub_key in vals[0].keys():
                    batch[key][sub_key] = np.stack([v[sub_key] for v in vals], axis=0)
            else:
                batch[key] = np.stack(vals, axis=0)
        return frozen_dict.freeze(batch)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    def latest_data_id(self) -> int:
        return len(self)

    def get_by_segment_ids(self, segment_ids: np.ndarray) -> dict:
        """
        按 segment_id 精确查找偏好条目，返回与输入等长的结果字典。

        Parameters
        ----------
        segment_ids : (N,) int32 数组
            来自 replay batch["segment_ids"]。

        Returns
        -------
        dict 包含：
          "observations"  : (N, ...) 数组，无匹配位置填零
          "human_actions" : (N, D) 数组，无匹配位置填零
          "policy_actions": (N, D) 数组，无匹配位置填零
          "valid_mask"    : (N,) bool，True 表示有对应的偏好样本
        """
        with self._lock:
            seg_index = {}
            for item in self._buffer:
                sid = int(item["segment_ids"])
                if sid >= 0:
                    seg_index[sid] = item

        seg_ids_list = segment_ids.tolist()
        matched = [seg_index.get(sid) for sid in seg_ids_list]
        valid_mask = np.array([m is not None for m in matched], dtype=bool)

        template = next((m for m in matched if m is not None), None)
        if template is None:
            return {"valid_mask": valid_mask}

        result = {"valid_mask": valid_mask}
        for key in ("observations", "human_actions", "policy_actions"):
            if key not in template:
                continue
            tmpl_val = template[key]
            if isinstance(tmpl_val, dict):
                result[key] = {}
                for sub_key, sub_val in tmpl_val.items():
                    arr = np.zeros((len(matched), *np.asarray(sub_val).shape),
                                   dtype=np.asarray(sub_val).dtype)
                    for i, m in enumerate(matched):
                        if m is not None:
                            arr[i] = np.asarray(m[key][sub_key])
                    result[key][sub_key] = arr
            else:
                arr = np.zeros((len(matched), *np.asarray(tmpl_val).shape),
                               dtype=np.asarray(tmpl_val).dtype)
                for i, m in enumerate(matched):
                    if m is not None:
                        arr[i] = np.asarray(m[key])
                result[key] = arr
        return result

    def get_latest_data(self, from_id: int):
        return []
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    Utility function to populate demonstrations data into data_store.
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                data_store.insert(transition)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store


def populate_data_store_with_z_axis_only(
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    Utility function to populate demonstrations data into data_store.
    This will remove the x and y cartesian coordinates from the state.
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                tmp = deepcopy(transition)
                tmp["observations"]["state"] = np.concatenate(
                    (
                        tmp["observations"]["state"][:, :4],
                        tmp["observations"]["state"][:, 6][None, ...],
                        tmp["observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                tmp["next_observations"]["state"] = np.concatenate(
                    (
                        tmp["next_observations"]["state"][:, :4],
                        tmp["next_observations"]["state"][:, 6][None, ...],
                        tmp["next_observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                data_store.insert(tmp)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store
