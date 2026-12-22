#!/bin/bash
#SBATCH --job-name=get_ics
#SBATCH --output=logs/get_ics_%j.out
#SBATCH --partition=u1-service
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=@[GET_ICS_WALLTIME]
#SBATCH --deadline=@[DEADLINE]

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
RUNDA="@[RUNDA]"
ENVMODE="@[ENVMODE]"

source "${PACKAGEROOT}/etc/env.sh"
exec "${PACKAGEROOT}/scripts/get-ics.sh" "${INIT_TIME}" "${PACKAGEROOT}" "${DATAROOT}" "${RUNDA}"
