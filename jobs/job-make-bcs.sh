#!/bin/bash
#SBATCH --job-name=make_bcs
#SBATCH --output=logs/make_bcs_%j.out
#SBATCH --partition=u1-compute
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=@[LEAD_HOUR]
#SBATCH --time=@[MAKE_BCS_WALLTIME]
#SBATCH --deadline=@[DEADLINE]
#SBATCH --exclusive

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
LEAD_HOUR=@[LEAD_HOUR]
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
ENVMODE="@[ENVMODE]"

source "${PACKAGEROOT}/etc/env.sh"
bash "${PACKAGEROOT}/scripts/make-bcs.sh" "${INIT_TIME}" "${LEAD_HOUR}" "${PACKAGEROOT}" "${DATAROOT}"
