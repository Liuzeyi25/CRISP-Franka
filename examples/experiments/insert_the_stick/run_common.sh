#!/usr/bin/env bash

LEARNER_PORT="${LEARNER_PORT:-5588}"

ensure_task_dirs() {
    mkdir -p \
        "$TASK_ROOT/datasets/offline_demos" \
        "$TASK_ROOT/online_rollouts" \
        "$TASK_ROOT/checkpoints" \
        "$TASK_ROOT/logs" \
        "$TASK_ROOT/wandb"
}

read_active_run_id() {
    if [[ -s "$RUN_ID_FILE" ]]; then
        tr -d '[:space:]' <"$RUN_ID_FILE"
    fi
}

list_experiment_pids() {
    local role_filter="${1:-}"
    local run_id_filter="${2:-}"
    ps -eo pid=,args= | awk \
        -v role="--${role_filter}" \
        -v run_id="--run_id=${run_id_filter}" '
        index($0, "train_rlpd.py") &&
        index($0, "--exp_name=insert_the_stick") &&
        (role == "--" || index($0, role)) &&
        (run_id == "--run_id=" || index($0, run_id)) {
            print $1
        }
    '
}

kill_pids() {
    local label="$1"
    shift || true
    local pids=("$@")
    if ((${#pids[@]} == 0)); then
        return 0
    fi

    echo "Stopping stale ${label} process(es): ${pids[*]}"
    kill "${pids[@]}" 2>/dev/null || true
    sleep 2

    local still_running=()
    local pid
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            still_running+=("$pid")
        fi
    done

    if ((${#still_running[@]})); then
        echo "Force killing stale ${label} process(es): ${still_running[*]}"
        kill -9 "${still_running[@]}" 2>/dev/null || true
        sleep 1
    fi
}

stop_insert_the_stick_processes() {
    local scope="${1:-all}"
    local pids=()
    if [[ "$scope" == "all" ]]; then
        mapfile -t pids < <(list_experiment_pids)
    else
        mapfile -t pids < <(list_experiment_pids "$scope")
    fi
    kill_pids "insert_the_stick ${scope}" "${pids[@]}"
}

wait_for_learner_port_release() {
    local attempt
    for attempt in {1..10}; do
        if ! lsof -nP -iTCP:"$LEARNER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done

    echo "Learner port ${LEARNER_PORT} is still busy after cleanup."
    lsof -nP -iTCP:"$LEARNER_PORT" -sTCP:LISTEN || true
    return 1
}

purge_previous_outputs() {
    echo "PURGE_PREVIOUS_RUN_OUTPUTS=1, removing previous insert_the_stick outputs under $TASK_ROOT"
    rm -rf \
        "$TASK_ROOT/online_rollouts" \
        "$TASK_ROOT/checkpoints" \
        "$TASK_ROOT/logs" \
        "$TASK_ROOT/wandb"

    if [[ "${PURGE_OFFLINE_DEMOS:-0}" == "1" ]]; then
        echo "PURGE_OFFLINE_DEMOS=1, removing $TASK_ROOT/datasets/offline_demos"
        rm -rf "$TASK_ROOT/datasets/offline_demos"
    fi
}

# Preserve historical run directories by default; opt in to destructive cleanup
# only when explicitly requested.
prepare_new_run_state() {
    if [[ "${PURGE_PREVIOUS_RUN_OUTPUTS:-0}" == "1" ]]; then
        purge_previous_outputs
    fi

    rm -f "$RUN_ID_FILE"
    ensure_task_dirs
}

run_id_exists() {
    local run_id="$1"
    [[ -e "$TASK_ROOT/online_rollouts/$run_id" ]] \
        || [[ -e "$TASK_ROOT/checkpoints/$run_id" ]] \
        || [[ -e "$TASK_ROOT/logs/$run_id" ]] \
        || [[ -e "$TASK_ROOT/wandb/$run_id" ]]
}

fresh_run_id() {
    local base_id
    local candidate
    local suffix

    base_id="$(date +%Y%m%d_%H%M%S)"
    candidate="$base_id"
    suffix=1

    while run_id_exists "$candidate"; do
        printf -v candidate '%s_%02d' "$base_id" "$suffix"
        suffix=$((suffix + 1))
    done

    printf '%s\n' "$candidate"
}

begin_new_run() {
    stop_insert_the_stick_processes all
    wait_for_learner_port_release
    prepare_new_run_state

    if [[ -z "${RUN_ID:-}" ]]; then
        RUN_ID="$(fresh_run_id)"
    fi
    export RUN_ID
    printf '%s\n' "$RUN_ID" > "$RUN_ID_FILE"
    echo "Starting fresh insert_the_stick run_id: $RUN_ID"
}

learner_running_for_run() {
    local run_id="$1"
    local pids=()
    mapfile -t pids < <(list_experiment_pids learner "$run_id")
    ((${#pids[@]} > 0))
}

prepare_learner_run() {
    begin_new_run
}

prepare_actor_run() {
    ensure_task_dirs
    stop_insert_the_stick_processes actor

    if [[ -n "${RUN_ID:-}" ]]; then
        export RUN_ID
        printf '%s\n' "$RUN_ID" > "$RUN_ID_FILE"
        echo "Using explicit actor run_id: $RUN_ID"
        return 0
    fi

    local active_run_id=""
    active_run_id="$(read_active_run_id || true)"
    if [[ -n "$active_run_id" ]] && learner_running_for_run "$active_run_id"; then
        RUN_ID="$active_run_id"
        export RUN_ID
        printf '%s\n' "$RUN_ID" > "$RUN_ID_FILE"
        echo "Reusing active learner run_id for actor: $RUN_ID"
        return 0
    fi

    begin_new_run
}
