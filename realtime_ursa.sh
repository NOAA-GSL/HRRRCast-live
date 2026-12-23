#!/bin/bash --login

set -euo pipefail

# Get the absolute path of this script and its directory.
SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname -- "$SCRIPT_PATH")

# Configuration for near-real-time workflow.
CYCLE_LAG_HOURS=${CYCLE_LAG_HOURS:-4}
N_ENSEMBLES=${N_ENSEMBLES:-18}
N_GPUS=${N_GPUS:-3}
PACKAGEROOT=${PACKAGEROOT:-$SCRIPT_DIR}
DATAROOT=${DATAROOT:-/scratch3/NCEPDEV/stmp/Linlin.Cui/hrrrcast}
ACCNR=${ACCNR:-gpu-ai4wp}
FCST_ACCNR=${FCST_ACCNR:-rtgpu-ai4wp}
FCST_QOS=${FCST_QOS:-gpu}
FCST_RESERVATION=${FCST_RESERVATION:-rtgslgpu}
RUNPLOT=${RUNPLOT:-NO}
RUNCLEANUP=${RUNCLEANUP:-YES}
RUNDA=${RUNDA:-NO}

# Submit the workflow.
exec env \
    CYCLE_LAG_HOURS="$CYCLE_LAG_HOURS" \
    N_ENSEMBLES="$N_ENSEMBLES" \
    N_GPUS="$N_GPUS" \
    PACKAGEROOT="$PACKAGEROOT" \
    DATAROOT="$DATAROOT" \
    ACCNR="$ACCNR" \
    FCST_ACCNR="$FCST_ACCNR" \
    FCST_QOS="$FCST_QOS" \
    FCST_RESERVATION="$FCST_RESERVATION" \
    RUNPLOT="$RUNPLOT" \
    RUNCLEANUP="$RUNCLEANUP" \
    RUNDA="$RUNDA" \
    "${PACKAGEROOT}/submit_all.sh"
