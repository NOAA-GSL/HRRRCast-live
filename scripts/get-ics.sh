#!/usr/bin/env bash
set -euo pipefail

INIT_TIME=$1
PACKAGEROOT=$2
DATAROOT=$3
RUN_DA=$4

source "$PACKAGEROOT/scripts/common.sh"
hrrrcast_require_args 4 "$0 INIT_TIME PACKAGEROOT DATAROOT RUN_DA" "$#"

args=()
if [[ "${RUN_DA}" == "YES" ]]; then
    args+=(--forecast-background)
fi

echo "In get_ics, init_time=${INIT_TIME}, run_da=${RUN_DA}"
python "${PACKAGEROOT}/src/get_ics.py" "${INIT_TIME}" --base_dir "${DATAROOT}" "${args[@]}"
