#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TASK_ROOT="$REPO_ROOT/insert_the_stick"
RUN_ID_FILE="$TASK_ROOT/.active_run_id"
source "$SCRIPT_DIR/run_common.sh"
source "$REPO_ROOT/tools/load_personal_wandb_env.sh"
prepare_actor_run

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.1

/home/pine/miniconda3/envs/hil-serl-bofang/bin/python ../../train_rlpd_hil_bc.py \
    --exp_name=insert_the_stick \
    --run_id="$RUN_ID" \
    --actor \
    "$@"
