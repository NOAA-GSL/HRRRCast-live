#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 7 "$0 INIT_TIME LEAD_HOUR PACKAGEROOT DATAROOT N_ENSEMBLES N_WORKERS TASK_INDEX_OR_SUMMARY" "$#"

INIT_TIME=$1
LEAD_HOUR=$2
PACKAGEROOT=$3
DATAROOT=$4
N_ENSEMBLES=$5
N_WORKERS=$6
TASK_INDEX=$7

if [[ "${TASK_INDEX}" == "summary" ]]; then
    MEMBERS=(avg spr prob)
    MEMBER_DESCRIPTION="avg spr prob"
else
    if MEMBER_RANGE=$(hrrrcast_member_range "${TASK_INDEX}" "${N_ENSEMBLES}" "${N_WORKERS}"); then
        :
    else
        status=$?
        if (( status != 1 )); then
            exit "${status}"
        fi
        echo "No members assigned to plot task ${TASK_INDEX} (N_ENSEMBLES=${N_ENSEMBLES}, N_WORKERS=${N_WORKERS}). Exiting."
        exit 0
    fi
    MEMBERS=("${MEMBER_RANGE}")
    MEMBER_DESCRIPTION=${MEMBER_RANGE}
fi

echo "In plot, init_time=${INIT_TIME}, lead_hour=${LEAD_HOUR}, task_index=${TASK_INDEX}, members=${MEMBER_DESCRIPTION}"
python3 "${PACKAGEROOT}/src/plot.py" "${INIT_TIME}" "${LEAD_HOUR}" --members "${MEMBERS[@]}" \
    --forecast_dir "${DATAROOT}" --output_dir "${DATAROOT}" --observation_dir "${DATAROOT}"
