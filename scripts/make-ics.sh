#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 4 "$0 INIT_TIME PACKAGEROOT DATAROOT RUN_DA" "$#"

INIT_TIME=$1
PACKAGEROOT=$2
DATAROOT=$3
RUN_DA=$4

args=()
if [[ "${RUN_DA}" == "YES" ]]; then
    args+=(--forecast-background)
fi

echo "In make_ics, init_time=${INIT_TIME}, run_da=${RUN_DA}"
python3 "${PACKAGEROOT}/src/make_ics.py" "${PACKAGEROOT}/net-diffusion/normalize-stats.nc" "${INIT_TIME}" \
    --base_dir "${DATAROOT}" --output_dir "${DATAROOT}" "${args[@]}"
