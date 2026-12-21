#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
hrrrcast_require_args 5 "$0 INIT_TIME LEAD_HOUR PACKAGEROOT DATAROOT N_ENSEMBLES" "$#"

INIT_TIME=$1
LEAD_HOUR=$2
PACKAGEROOT=$3
DATAROOT=$4
N_ENSEMBLES=$5

echo "In compute_pmm, init_time=${INIT_TIME}, lead_hour=${LEAD_HOUR}, n_ensembles=${N_ENSEMBLES}"
python3 "${PACKAGEROOT}/src/compute_pmm.py" "${INIT_TIME}" "${LEAD_HOUR}" \
    --forecast_dir "${DATAROOT}" --output_dir "${DATAROOT}" --n_ensembles "${N_ENSEMBLES}"
