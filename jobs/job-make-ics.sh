#!/bin/bash
#SBATCH --job-name=make_ics
#SBATCH --output=logs/make_ics_%j.out
#SBATCH --partition=u1-compute
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=@[MAKE_ICS_WALLTIME]
#SBATCH --deadline=@[DEADLINE]

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
RUNDA="@[RUNDA]"
ENVMODE="@[ENVMODE]"

source "${PACKAGEROOT}/etc/env.sh"
exec "${PACKAGEROOT}/scripts/make-ics.sh" "${INIT_TIME}" "${PACKAGEROOT}" "${DATAROOT}" "${RUNDA}"
