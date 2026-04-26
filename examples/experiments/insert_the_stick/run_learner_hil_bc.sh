#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TASK_ROOT="$REPO_ROOT/insert_the_stick"
RUN_ID_FILE="$TASK_ROOT/.active_run_id"
source "$SCRIPT_DIR/run_common.sh"
source "$REPO_ROOT/tools/load_personal_wandb_env.sh"
prepare_learner_run

# 自动找最新的 demo 文件，也可以用 DEMO_PATH=/path/to/demo.pkl 手动指定
if [[ -z "${DEMO_PATH:-}" ]]; then
    DEMO_PATH="$(find "$TASK_ROOT/datasets/offline_demos" -maxdepth 1 -name '*.pkl' | sort | tail -1)"
fi

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.3

/home/pine/miniconda3/envs/hil-serl-bofang/bin/python ../../train_rlpd_hil_bc.py \
    --exp_name=insert_the_stick \
    --run_id="$RUN_ID" \
    --demo_path="$DEMO_PATH" \
    --learner \
    "$@"
