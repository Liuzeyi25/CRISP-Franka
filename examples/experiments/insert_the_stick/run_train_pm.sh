#!/usr/bin/env bash
# Progress Model 训练 — insert_the_stick
# 用法：
#   bash run_train_pm.sh                              # 使用默认路径（demo 自动发现）
#   bash run_train_pm.sh --epochs=500 --device=cuda   # 透传参数
#
# 输出目录：<TASK_ROOT>/progress_model/exp_NNN_YYYYMMDD_HHMM/
#   ├── progress_model_best.pt   ← 推理用（传给 PM_MODEL）
#   ├── state_stats.pt           ← 推理用（传给 PM_STATS）
#   ├── training_curves.png
#   ├── demo_progress_curves.png
#   └── eval_visuals/
#
# Phase 3 评估需要 buffer 中已有成功轨迹，若 buffer 为空请先收集少量在线数据。

if [[ -z "${BASH_VERSION:-}" ]]; then exec bash "$0" "$@"; exit 1; fi
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TASK_ROOT="$REPO_ROOT/insert_the_stick"

DEFAULT_PYTHON_BIN="/home/pine/miniconda3/envs/hil-serl-bofang/bin/python"
if [[ -x "$DEFAULT_PYTHON_BIN" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON_BIN}"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

# ── 路径自动发现 ──────────────────────────────────────────────────────────
# Demo 目录：task_root/datasets/offline_demos（存放 traj_*.pkl）
DEMO_DIR="${DEMO_DIR:-$TASK_ROOT/datasets/offline_demos}"

# Buffer 目录：task_root/online_rollouts/<run_id>/episodes（Phase 3 评估用）
# 若存在 .active_run_id 则读取当前 run_id 的 episodes 目录，否则置空（跳过 Phase 3）
RUN_ID_FILE="$TASK_ROOT/.active_run_id"
BUFFER_DIR="${BUFFER_DIR:-}"
if [[ -z "$BUFFER_DIR" ]]; then
    if [[ -s "$RUN_ID_FILE" ]]; then
        ACTIVE_RUN_ID="$(tr -d '[:space:]' < "$RUN_ID_FILE")"
        CANDIDATE="$TASK_ROOT/online_rollouts/$ACTIVE_RUN_ID/episodes"
        if [[ -d "$CANDIDATE" ]]; then
            BUFFER_DIR="$CANDIDATE"
        fi
    fi
fi
if [[ -z "$BUFFER_DIR" ]]; then
    # 无 buffer 时用 demo 目录占位（train_progress_model.py 会过滤空结果）
    BUFFER_DIR="$DEMO_DIR"
    echo "⚠️  未找到在线 buffer 目录，Phase 3 评估将使用 demo 目录替代（可能为空）。"
fi

OUTPUT_DIR="${OUTPUT_DIR:-$TASK_ROOT/progress_model}"

# ── 训练默认超参（可通过环境变量覆盖）────────────────────────────────────
EPOCHS="${EPOCHS:-300}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
DEVICE="${DEVICE:-cpu}"
LR="${LR:-3e-4}"
LAMBDA_PROG="${LAMBDA_PROG:-1.0}"
LAMBDA_MC="${LAMBDA_MC:-0.1}"
LAMBDA_TD="${LAMBDA_TD:-0.1}"
MC_LAST_N="${MC_LAST_N:-5}"
N_EVAL_TRAJS="${N_EVAL_TRAJS:-50}"
SEED="${SEED:-42}"

echo ""
echo "============================================================"
echo "  Progress Model 训练 — insert_the_stick"
echo "  demo_dir    : $DEMO_DIR"
echo "  buffer_dir  : $BUFFER_DIR"
echo "  output_dir  : $OUTPUT_DIR"
echo "  epochs      : $EPOCHS  hidden_dim: $HIDDEN_DIM  device: $DEVICE"
echo "  λ prog/mc/td: $LAMBDA_PROG / $LAMBDA_MC / $LAMBDA_TD"
echo "============================================================"
echo ""

cd "$SCRIPT_DIR"

"$PYTHON_BIN" ../../train_progress_model.py \
    --demo_dir="$DEMO_DIR" \
    --buffer_dir="$BUFFER_DIR" \
    --output_dir="$OUTPUT_DIR" \
    --epochs="$EPOCHS" \
    --hidden_dim="$HIDDEN_DIM" \
    --device="$DEVICE" \
    --lr="$LR" \
    --lambda_prog="$LAMBDA_PROG" \
    --lambda_mc="$LAMBDA_MC" \
    --lambda_td="$LAMBDA_TD" \
    --mc_last_n="$MC_LAST_N" \
    --n_eval_trajs="$N_EVAL_TRAJS" \
    --seed="$SEED" \
    "$@"

echo ""
echo "============================================================"
echo "训练完成！请将以下路径传给 Actor："
echo "  export PM_MODEL=\$(ls -td $OUTPUT_DIR/exp_*/ | head -1)progress_model_best.pt"
echo "  export PM_STATS=\$(ls -td $OUTPUT_DIR/exp_*/ | head -1)state_stats.pt"
echo "  bash run_actor_hil_bc.sh"
echo "============================================================"
