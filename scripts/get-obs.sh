#!/usr/bin/env bash
set -euo pipefail

INIT_TIME=$1
PACKAGEROOT=$2
DATAROOT=$3

source "$PACKAGEROOT/scripts/common.sh"
hrrrcast_require_args 3 "$0 INIT_TIME PACKAGEROOT DATAROOT" "$#"

echo "In get_obs, init_time=${INIT_TIME}"
python "${PACKAGEROOT}/src/get_obs.py" "${INIT_TIME}" --base_dir "${DATAROOT}"
