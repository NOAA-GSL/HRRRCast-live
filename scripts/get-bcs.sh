#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 5 "$0 INIT_TIME LEAD_HOUR PACKAGEROOT DATAROOT GFS_CYCLE_DELAY_HOURS" "$#"

INIT_TIME=$1
LEAD_HOUR=$2
PACKAGEROOT=$3
DATAROOT=$4
GFS_CYCLE_DELAY_HOURS=$5

echo "In get_bcs, init_time=${INIT_TIME}, lead_hour=${LEAD_HOUR}, gfs_cycle_delay_hours=${GFS_CYCLE_DELAY_HOURS}"
python3 "${PACKAGEROOT}/src/get_bcs.py" "${INIT_TIME}" "${LEAD_HOUR}" --base_dir "${DATAROOT}" --cycle_delay_hours "${GFS_CYCLE_DELAY_HOURS}"
