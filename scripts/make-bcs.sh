#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 4 "$0 INIT_TIME LEAD_HOUR PACKAGEROOT DATAROOT" "$#"

INIT_TIME=$1
LEAD_HOUR=$2
PACKAGEROOT=$3
DATAROOT=$4

echo "In make_bcs, init_time=${INIT_TIME}, lead_hour=${LEAD_HOUR}"
python3 "${PACKAGEROOT}/src/make_bcs.py" "${PACKAGEROOT}/net-diffusion/normalize-stats.nc" "${INIT_TIME}" "${LEAD_HOUR}" \
    --base_dir "${DATAROOT}" --output_dir "${DATAROOT}"
