# 在线 Rollout Episode 恢复使用说明

最后更新：2026-04-22

这份文档只保留最常用的使用方法。

---

## 1. 先从 `buffer` 和 `demo_buffer` 恢复出 `episode_*.pkl`

恢复脚本路径：

```text
/home/pine/bofang/hil-serl/examples/recover_online_episodes.py
```

推荐命令：

```bash
ssh franka

/home/pine/miniconda3/envs/hil-serl-bofang/bin/python \
  /home/pine/bofang/hil-serl/examples/recover_online_episodes.py \
  --buffer-dir /home/pine/bofang/hil-serl/insert_the_stick/online_rollouts/20260422_195721/buffer \
  --demo-buffer-dir /home/pine/bofang/hil-serl/insert_the_stick/online_rollouts/20260422_195721/demo_buffer \
  --output-dir /home/pine/bofang/hil-serl/insert_the_stick/datasets/recovered_online_episodes/20260422_195721 \
  --overwrite
```

说明：

- `--buffer-dir`：必填。推荐直接传 `buffer/` 根目录。
- `--demo-buffer-dir`：建议传。推荐直接传 `demo_buffer/` 根目录。
- `--output-dir`：恢复结果输出目录。
- `--overwrite`：如果输出目录已存在，允许覆盖。

当前脚本行为：

- 如果输入是新格式 online 数据，脚本会自动合并 `by_time/` 和 `by_step/`，并按 `transition_id` 去重。
- 所以通常不需要你手动拼接多个 `.pkl`。
- 如果输入是旧格式数据，不支持精确恢复时，脚本会自动退回到 `by_step/` 优先，避免把旧时间快照重复拼进去。

输出目录结构：

```text
<output_dir>/
├── manifest.json
└── episodes/
    ├── episode_000000.pkl
    ├── episode_000001.pkl
    └── ...
```

其中：

- `manifest.json`：整个恢复结果的总清单。
- `episodes/episode_*.pkl`：每个文件就是一整条完整 episode。

---

## 2. 再把 `episode_*.pkl` 导出成视频、图片和 CSV

导出脚本路径：

```text
/home/pine/bofang/hil-serl/examples/export_recovered_episodes.py
```

推荐命令：

```bash
ssh franka

/home/pine/miniconda3/envs/hil-serl-bofang/bin/python \
  /home/pine/bofang/hil-serl/examples/export_recovered_episodes.py \
  /home/pine/bofang/hil-serl/insert_the_stick/datasets/recovered_online_episodes/20260422_195721 \
  --output-dir /home/pine/bofang/hil-serl/insert_the_stick/datasets/recovered_online_episode_exports/20260422_195721 \
  --overwrite
```

也可以把输入换成：

- 整个恢复目录
- `episodes/` 目录
- 单个 `episode_000000.pkl`

导出后每条 episode 会生成：

- `actions.csv`
- `rewards.csv`
- `dones.csv`
- `masks.csv`
- `intervention_flags.csv`
- `transition_metadata.jsonl`
- `frames/<camera_key>/*.png`
- `videos/<camera_key>.mp4`

---

## 3. 一个最常用的完整流程

先在 franka 当前终端里查看有哪些真正写出过 online `.pkl` 的 run：

```bash
find /home/pine/bofang/hil-serl/insert_the_stick/online_rollouts \
  -type f -name 'transitions_*.pkl' | sort
```

然后把下面命令里的 `RUN_ID` 改成你自己的 run id。

注意：

- 直接在你当前终端里执行，不要先输入 `bash`
- 不要把终端提示符一起复制进去
- `RECOVER_DIR` 和 `EXPORT_DIR` 不要写成同一个目录

先执行恢复：

```bash
# 改成你自己的 run id，例如 20260422_180700
RUN_ID=20260422_180700

# Python 环境
PY=/home/pine/miniconda3/envs/hil-serl-bofang/bin/python

# 仓库根目录
REPO=/home/pine/bofang/hil-serl

# 第一步恢复出来的 episode_*.pkl 目录
RECOVER_DIR=/home/pine/bofang/hil-serl/haoyuan_test/datasets/recovered_online_episodes/${RUN_ID}

# 从 buffer/demo_buffer 恢复成 episode_*.pkl
"${PY}" "${REPO}/examples/recover_online_episodes.py" \
  --buffer-dir "${REPO}/insert_the_stick/online_rollouts/${RUN_ID}/buffer" \
  --demo-buffer-dir "${REPO}/insert_the_stick/online_rollouts/${RUN_ID}/demo_buffer" \
  --output-dir "${RECOVER_DIR}" \
  --overwrite
```

再执行导出：

```bash
# 改成和上一步相同的 run id
RUN_ID=20260422_180700

# Python 环境
PY=/home/pine/miniconda3/envs/hil-serl-bofang/bin/python

# 仓库根目录
REPO=/home/pine/bofang/hil-serl

# 第一步恢复出来的 episode_*.pkl 目录
RECOVER_DIR=/home/pine/bofang/hil-serl/haoyuan_test/datasets/recovered_online_episodes/${RUN_ID}

# 第二步导出的视频、图片、csv 目录
EXPORT_DIR=/home/pine/bofang/hil-serl/haoyuan_test/datasets/recovered_online_episode_exports/${RUN_ID}

# 从 episode_*.pkl 导出视频、图片和 csv
"${PY}" "${REPO}/examples/export_recovered_episodes.py" \
  "${RECOVER_DIR}" \
  --output-dir "${EXPORT_DIR}" \
  --overwrite
```

如果你想判断某条 episode 是否发生过人工干预：

- 恢复后的 `episode_*.pkl` 里，每一步看 `step["transition_metadata"]["is_intervention"]`
- 恢复后的 `manifest.json` 里，看 `episodes[*]["has_intervention"]`
- 导出后的 `transition_metadata_summary.json` 里，也会有 `has_intervention`

推荐用法就是始终传：

- `online_rollouts/<run_id>/buffer`
- `online_rollouts/<run_id>/demo_buffer`

让脚本自己处理 `by_time + by_step` 的合并和去重。
