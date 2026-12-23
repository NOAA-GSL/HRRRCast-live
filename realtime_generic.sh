#!/bin/bash --login

set -euo pipefail

# Get the absolute path of this script and its directory.
SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname -- "$SCRIPT_PATH")

# Configuration for near-real-time workflow.
CYCLE_LAG_HOURS=${CYCLE_LAG_HOURS:-4}
N_ENSEMBLES=${N_ENSEMBLES:-1}
N_GPUS=${N_GPUS:-1}
PACKAGEROOT=${PACKAGEROOT:-$SCRIPT_DIR}
RUNPLOT=${RUNPLOT:-YES}
RUNCLEANUP=${RUNCLEANUP:-YES}
RUNDA=${RUNDA:-NO}

# Submit the workflow.
exec env \
    CYCLE_LAG_HOURS="$CYCLE_LAG_HOURS" \
    N_ENSEMBLES="$N_ENSEMBLES" \
    N_GPUS="$N_GPUS" \
    RUNPLOT="$RUNPLOT" \
    RUNCLEANUP="$RUNCLEANUP" \
    RUNDA="$RUNDA" \
    "${PACKAGEROOT}/submit_all.sh"
