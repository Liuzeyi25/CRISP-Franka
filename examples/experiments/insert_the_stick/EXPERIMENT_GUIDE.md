# Franka HIL-BC 实验指南 — insert_the_stick

> **Algorithm reference**: HIL-SERL + Behavior Cloning correction  
> **Hardware**: Franka FR3 + wrist/side cameras  
> **Learner**: JAX/Flax, RLPD backbone + 3 HIL 算法模块  
> **Actor**: multi-thread (PolicyInferenceWorker + ActorIOWorker + ActorControlBridge)

---

## 算法模块概览

| 模块 | 功能 | 关键超参 |
|------|------|---------|
| **Module 1** — 次优段检测 | 在每个 episode 结束后识别人工干预的次优窗口，打上 segment_id | `--progress_model_path`, `--suboptimal_window` |
| **Module 2** — α 加权 Q 修正 | `ỹ_t = y_t - α(t)·A_cf(t)`，降低 critic 对次优轨迹的拟合 | `--alpha_lambda`, `--flat_alpha_correction` |
| **Module 3** — Pre-tanh BC 损失 | `L = L_RLPD + β·\|\|μ_θ(s) - atanh(a^h)\|\|²`，从人工干预动作中学 BC | `--contrastive_coef`, `--preference_batch_size` |

---

## 快速上手：实验流程

```
Phase 0: 环境准备
Phase 1: 收集 Demo（离线数据）
Phase 2: 训练 Progress Model（可选但推荐）
Phase 3: HIL-BC 在线训练（Learner + Actor 双机/同机）
```

所有脚本均位于：
```
examples/experiments/insert_the_stick/
├── run_common.sh           # 进程管理、run_id 管理、目录初始化
├── run_learner_hil_bc.sh   # 启动 Learner (train_rlpd_hil_bc.py)
├── run_actor_hil_bc.sh     # 启动 Actor  (train_rlpd_hil_bc.py --actor)
├── run_train_pm.sh         # 训练 Progress Model
├── run_learner.sh          # 原始 RLPD Learner（对比基准）
├── run_actor.sh            # 原始 RLPD Actor
├── config.py               # 环境 / 网络 / 训练超参配置
└── wrapper.py              # Gymnasium 环境 wrapper
```

---

## Phase 0：环境准备

### 0.1 激活 conda 环境

```bash
conda activate hil-serl-bofang
```

### 0.2 检查机械臂连接

```bash
cd examples/experiments/insert_the_stick
python ../../run_no_camera_robot_check.py \
    --task_config=config.py \
    --exp_name=insert_the_stick
```

### 0.3 确认相机

```bash
python ../../test_camera.py
```

---

## Phase 1：收集 Demo（离线数据）

```bash
cd examples/experiments/insert_the_stick

python ../../record_demos.py \
    --exp_name=insert_the_stick \
    --task_config=config.py \
    --num_demos=20 \
    --save_dir=../../../insert_the_stick/datasets/offline_demos
```

> **文件命名**：demo 文件保存为 `<save_dir>/demo_<YYYYMMDD_HHMMSS>.pkl`  
> `run_learner_hil_bc.sh` 会自动选取 `offline_demos/` 下**最新的** pkl 文件。

---

## Phase 2：训练 Progress Model（推荐）

Progress Model 用于识别每个 episode 中的"次优段"（Module 1），  
无需 Progress Model 时脚本会自动退回到**向前 N 步 fallback**。

### 2.1 在有 demo 数据后直接训练

```bash
cd examples/experiments/insert_the_stick
bash run_train_pm.sh
```

使用环境变量覆盖默认超参：

```bash
EPOCHS=500 HIDDEN_DIM=256 DEVICE=cuda bash run_train_pm.sh
```

### 2.2 输出路径

```
insert_the_stick/
└── progress_model/
    └── exp_001_20260501_1430/
        ├── progress_model_best.pt   ← 传给 PM_MODEL
        ├── state_stats.pt           ← 传给 PM_STATS
        ├── training_curves.png
        ├── demo_progress_curves.png
        └── eval_visuals/
```

### 2.3 Phase 3 在线评估（可选）

如果此时已有在线 buffer（运行过一段时间后），可以加入评估：

```bash
BUFFER_DIR=../../../insert_the_stick/online_rollouts/<run_id>/episodes \
bash run_train_pm.sh
```

---

## Phase 3：HIL-BC 在线训练

### 3.1 启动 Learner（Learner 机器 / 同一台机器的后台）

```bash
cd examples/experiments/insert_the_stick

# 不使用 Progress Model（fallback 模式）
bash run_learner_hil_bc.sh

# 使用 Progress Model
PM_MODEL=../../../insert_the_stick/progress_model/exp_001_20260501_1430/progress_model_best.pt \
PM_STATS=../../../insert_the_stick/progress_model/exp_001_20260501_1430/state_stats.pt \
bash run_learner_hil_bc.sh
```

常用超参调整：

```bash
ALPHA_LAMBDA=5.0 \
CONTRASTIVE_COEF=0.3 \
PREF_BATCH_SIZE=32 \
RUN_TAG=alpha5_coef03 \
bash run_learner_hil_bc.sh
```

续训（使用已有 run_id）：

```bash
RUN_ID=20260501_143022 bash run_learner_hil_bc.sh
```

### 3.2 启动 Actor（机器人控制机器）

```bash
cd examples/experiments/insert_the_stick

# Actor 会自动从 .active_run_id 读取当前 Learner 的 run_id
bash run_actor_hil_bc.sh

# 双机部署时指定 Learner IP
LEARNER_IP=192.168.1.100 bash run_actor_hil_bc.sh

# 使用 Progress Model（与 Learner 一致）
PM_MODEL=../../../insert_the_stick/progress_model/exp_001_20260501_1430/progress_model_best.pt \
PM_STATS=../../../insert_the_stick/progress_model/exp_001_20260501_1430/state_stats.pt \
bash run_actor_hil_bc.sh
```

### 3.3 人工干预操作（运行中）

Actor 启动后：
- **正常操作**：机器人执行策略动作，人工**不干预**
- **触发 BC**：当机器人运动错误时，接管 spacemouse 控制（`info["intervene_action"]` = True）
- **episode 结束**：到达 max_episode_steps 或 `done=True`
  - Learner 会自动检测该 episode 的次优段（Module 1）
  - 将次优段加入 PreferenceBuffer（Module 2 + 3 参与训练）

---

## 目录结构（运行时）

```
insert_the_stick/                     ← TASK_ROOT
├── .active_run_id                    # 当前活跃 run_id（run_common.sh 维护）
├── datasets/
│   └── offline_demos/
│       └── demo_20260501_143022.pkl  # Phase 1 的 demo 数据
├── progress_model/
│   └── exp_001_20260501_1430/
│       ├── progress_model_best.pt
│       └── state_stats.pt
├── online_rollouts/
│   └── <run_id>/
│       ├── episodes/                 # 在线 episode PKL（train_rlpd_hil_bc.py 写入）
│       │   └── transitions_ep_00001_step_0001234.pkl
│       ├── demo_episodes/            # 启动时 demo PKL 的副本
│       └── buffer/
│           └── by_step/             # ReplayBuffer 快照（franka CheckpointSnapshotManager）
├── checkpoints/
│   └── <run_id>/
│       └── by_step/
│           └── checkpoint_0010000/  # 模型参数 checkpoint
├── logs/
│   ├── pm_training.log              # run_train_pm.sh 日志（无 run_id）
│   └── <run_id>/
│       ├── learner_hil_bc.log
│       └── actor_hil_bc.log
└── wandb/
    └── <run_id>/                    # wandb 本地缓存
```

---

## Wandb 监控指标

| 指标 | 含义 | 期望趋势 |
|------|------|---------|
| `training/critic_loss` | Critic TD 误差 | 下降并稳定 |
| `training/actor_loss` | Actor 策略梯度 | 先降后稳 |
| `training/bc_loss` | BC MSE（Module 3）| 逐渐下降 |
| `training/action_distance` | `\|\|μ_θ - atanh(a^h)\|\|` | 收敛时趋近 0 |
| `training/correction_hit_rate` | α 修正激活比例（Module 2）| 0.1～0.5 为正常 |
| `training/correction_magnitude` | A_cf 均值（Module 2）| 正常运行时稳定 |
| `training/A_cf_mean` | `max(0, Q_π - Q_h)` 均值 | 下降说明人工动作更优 |
| `training/q_gap_where_valid` | Q_human − Q_policy（有效段）| 正值说明次优段被正确识别 |
| `training/pref_match_rate` | preference batch 匹配率 | > 0.5 为正常 |
| `rollout/episode_reward` | 在线 episode 总奖励 | 上升 |
| `rollout/success_rate` | 成功率（如 env 提供）| 上升 |
| `rollout/intervention_rate` | 干预比例 | 随训练下降 |

---

## 关键超参说明

### Learner 超参

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--alpha_lambda` | `3.0` | Module 2 中 α 的衰减率，越大修正越早减小 |
| `--flat_alpha_correction` | `false` | True 时使用固定 α=1（不衰减） |
| `--contrastive_coef` | `0.2` | Module 3 BC 损失权重 β |
| `--preference_batch_size` | `16` | 每次训练从 PreferenceBuffer 采样的 batch size |
| `--suboptimal_window` | `5` | fallback 模式：干预前 N 步标记为次优 |
| `--bc_post_steps` | `0` | episode 结束后额外纯 BC 训练步数 |

### Actor 超参

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--anomaly_window` | `4` | 回溯 N 步判断是否需要恢复 |
| `--delta_reg` | `0.045` | 进度回归检测阈值（Progress < current - delta） |
| `--delta_stag` | `0.001` | 进度停滞检测阈值 |
| `--detect_regression` | `true` | 开启回归检测 |
| `--detect_stagnation` | `false` | 开启停滞检测 |
| `--recovery_k` | `3` | 检测到异常后，向前回退 K 步 |
| `--inter_episode_pause` | `-1.0` | episode 间暂停秒数（-1 = 无暂停） |

---

## 常见问题

### Q1: Actor 报 "Connection refused" 无法连接 Learner

```
ConnectionRefusedError: [Errno 111] Connection refused
```

**原因**：Learner 还未启动完成（JAX 编译慢）。  
**解决**：等待 Learner 日志出现 `Waiting for actor...` 后再启动 Actor。

---

### Q2: Module 2 correction_hit_rate 为 0

**原因 1**：PreferenceBuffer 为空 — 还没有带干预的 episode 进入。  
**原因 2**：`alpha_lambda` 过大，α 衰减过快。  
**解决**：降低 `ALPHA_LAMBDA` 或使用 `FLAT_ALPHA=true`。

---

### Q3: bc_loss 不下降

**原因**：人工干预动作与当前策略差距太大，preference batch 匹配率低。  
**解决**：减小 `CONTRASTIVE_COEF`（0.1）或增大 `PREFERENCE_BATCH_SIZE`（32）。

---

### Q4: Progress Model 推理报维度错误

**原因**：`state_stats.pt` 与当前 `config.py` 的 obs 维度不匹配。  
**解决**：重新运行 `run_train_pm.sh` 生成与当前配置匹配的 stats 文件。

---

### Q5: 想重新训练不保留历史数据

```bash
PURGE_PREVIOUS_RUN_OUTPUTS=1 bash run_learner_hil_bc.sh
```

> ⚠️ 这会删除 `online_rollouts/`、`checkpoints/`、`logs/`、`wandb/`，  
> **不会** 删除 `datasets/offline_demos/`（需要额外设置 `PURGE_OFFLINE_DEMOS=1`）。

---

### Q6: 只想跑标准 RLPD 做对比基准

```bash
bash run_learner.sh
bash run_actor.sh
```

---

## 附录：Progress Model 训练超参

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | `300` | MLP 训练轮数 |
| `--hidden_dim` | `128` | MLP 隐层维度 |
| `--device` | `cpu` | `cpu` / `cuda` / `cuda:0` |
| `--lr` | `3e-4` | 学习率 |
| `--lambda_prog` | `1.0` | 进度单调损失权重 |
| `--lambda_mc` | `0.1` | 蒙特卡洛一致性损失权重 |
| `--lambda_td` | `0.1` | TD 平滑损失权重 |
| `--mc_last_n` | `5` | MC 损失使用的末段步数 |
| `--n_eval_trajs` | `50` | Phase 3 评估时采样的轨迹数 |

---

*最后更新：基于 hil-serl Franka 迁移版本*
