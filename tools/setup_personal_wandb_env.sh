#!/usr/bin/env bash
set -euo pipefail

PERSONAL_BASE_DIR="${HIL_SERL_PERSONAL_DIR:-$HOME/bofang}"
ENV_FILE="${HIL_SERL_WANDB_ENV_FILE:-$PERSONAL_BASE_DIR/.config/hil-serl/wandb.env}"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
    echo "Usage:"
    echo "  WANDB_API_KEY=... [WANDB_ENTITY=...] bash $0"
    exit 1
fi

mkdir -p "$(dirname "$ENV_FILE")"
umask 077

{
    printf "WANDB_API_KEY=%q\n" "$WANDB_API_KEY"
    if [[ -n "${WANDB_ENTITY:-}" ]]; then
        printf "WANDB_ENTITY=%q\n" "$WANDB_ENTITY"
    fi
} > "$ENV_FILE"

chmod 600 "$ENV_FILE"
echo "Wrote personal W&B env to $ENV_FILE"
