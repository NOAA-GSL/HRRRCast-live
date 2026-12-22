#!/bin/bash --login

set -euo pipefail

# Configuration for near-real-time workflow.
CYCLE_LAG_HOURS=${CYCLE_LAG_HOURS:-4}
N_ENSEMBLES=${N_ENSEMBLES:-18}
N_GPUS=${N_GPUS:-3}
PACKAGEROOT=${PACKAGEROOT:-/scratch3/BMC/gsd-hpcs/Daniel.Abdi/hrrrcast-live}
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
