#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 8 "$0 INIT_TIME LEAD_HOUR PACKAGEROOT DATAROOT N_ENSEMBLES N_WORKERS TASK_INDEX RUN_DA" "$#"

INIT_TIME=$1
LEAD_HOUR=$2
PACKAGEROOT=$3
DATAROOT=$4
N_ENSEMBLES=$5
N_WORKERS=$6
TASK_INDEX=$7
RUN_DA=$8

if MEMBER_RANGE=$(hrrrcast_member_range "${TASK_INDEX}" "${N_ENSEMBLES}" "${N_WORKERS}"); then
    :
else
    status=$?
    if (( status != 1 )); then
        exit "${status}"
    fi
    echo "No members assigned to task ${TASK_INDEX} (N_ENSEMBLES=${N_ENSEMBLES}, N_WORKERS=${N_WORKERS}). Exiting."
    exit 0
fi

args=()
if [[ "${RUN_DA}" == "YES" ]]; then
    args+=(--run_da --sda_model_path "${PACKAGEROOT}/net-diffusion/model_da.keras")
fi

echo "In forecast, init_time=${INIT_TIME}, lead_hour=${LEAD_HOUR}, task_index=${TASK_INDEX}, member_range=${MEMBER_RANGE}, base_dir=${DATAROOT}, run_da=${RUN_DA}"
python3 "${PACKAGEROOT}/src/fcst.py" "${PACKAGEROOT}/net-diffusion/model.keras" "${INIT_TIME}" "${LEAD_HOUR}" \
    --num_members "${N_ENSEMBLES}" --members "${MEMBER_RANGE}" --base_dir "${DATAROOT}" --output_dir "${DATAROOT}" \
    "${args[@]}"
