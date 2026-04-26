#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
    exec bash "$0" "$@"
    exit 1
fi
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TASK_ROOT="$REPO_ROOT/insert_the_stick"
RUN_ID_FILE="$TASK_ROOT/.active_run_id"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/run_common.sh"
DEFAULT_PYTHON_BIN="/home/pine/miniconda3/envs/hil-serl-bofang/bin/python"
if [[ -x "$DEFAULT_PYTHON_BIN" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON_BIN}"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

# Prompt for a temporary W&B API key when needed so shared-host startup stays
# one-command simple without persisting credentials on disk.
# shellcheck disable=SC1091
source "$REPO_ROOT/tools/load_personal_wandb_env.sh"

prepare_actor_run

LOG_DIR="$TASK_ROOT/logs/$RUN_ID"
WANDB_DIR="$TASK_ROOT/wandb/$RUN_ID"
mkdir -p "$LOG_DIR" "$WANDB_DIR"

echo "Actor run_id: $RUN_ID"
echo "Actor log path: $LOG_DIR/actor.log"

cd "$SCRIPT_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.1
export WANDB_DIR
"$PYTHON_BIN" ../../train_rlpd.py "$@" --exp_name=insert_the_stick --run_id="$RUN_ID" --actor 2>&1 | tee -a "$LOG_DIR/actor.log"
