#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 3 "$0 INIT_TIME PACKAGEROOT DATAROOT" "$#"

INIT_TIME=$1
PACKAGEROOT=$2
DATAROOT=$3

echo "In get_obs, init_time=${INIT_TIME}"
python3 "${PACKAGEROOT}/src/get_obs.py" "${INIT_TIME}" --base_dir "${DATAROOT}"
