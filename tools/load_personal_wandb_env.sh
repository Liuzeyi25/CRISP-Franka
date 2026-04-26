#!/usr/bin/env bash

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && "$SCRIPT_SOURCE" == "$0" ]]; then
    echo "Source this file from another shell script; do not execute it directly."
    exit 1
fi

DEFAULT_WANDB_ENTITY="${HIL_SERL_DEFAULT_WANDB_ENTITY:-bofang}"
PERSONAL_BASE_DIR="${HIL_SERL_PERSONAL_DIR:-$HOME/bofang}"
DEFAULT_WANDB_ENV_FILE="$PERSONAL_BASE_DIR/.config/hil-serl/wandb.env"
PERSISTED_WANDB_ENABLED="${HIL_SERL_ALLOW_PERSISTED_WANDB_ENV:-1}"

if [[ -z "${WANDB_ENTITY:-}" ]]; then
    export WANDB_ENTITY="$DEFAULT_WANDB_ENTITY"
fi

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    export HIL_SERL_WANDB_SOURCE="environment"
    return 0
fi

if [[ "$PERSISTED_WANDB_ENABLED" == "1" ]]; then
    if [[ -n "${HIL_SERL_WANDB_ENV_FILE:-}" ]]; then
        WANDB_ENV_CANDIDATES=("$HIL_SERL_WANDB_ENV_FILE")
    else
        WANDB_ENV_CANDIDATES=("$DEFAULT_WANDB_ENV_FILE")
    fi

    for wandb_env_file in "${WANDB_ENV_CANDIDATES[@]}"; do
        if [[ -f "$wandb_env_file" ]]; then
            set -a
            # shellcheck disable=SC1090
            source "$wandb_env_file"
            set +a
            export HIL_SERL_WANDB_SOURCE="persisted_env_file"
            export HIL_SERL_WANDB_ENV_FILE_RESOLVED="$wandb_env_file"
            return 0
        fi
    done
fi

if [[ ! -t 0 ]]; then
    echo "WANDB_API_KEY is not set and no interactive TTY is available." >&2
    echo "Export WANDB_API_KEY for this command or run the script interactively." >&2
    return 1
fi

printf "W&B API key for %s: " "$WANDB_ENTITY" >&2
read -r -s WANDB_API_KEY
printf "\n" >&2

if [[ -z "${WANDB_API_KEY:-}" ]]; then
    echo "Empty W&B API key; aborting." >&2
    return 1
fi

export WANDB_API_KEY
export HIL_SERL_WANDB_SOURCE="prompt"
