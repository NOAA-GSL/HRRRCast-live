#!/bin/bash
#SBATCH --job-name=get_bcs
#SBATCH --output=logs/get_bcs_%j.out
#SBATCH --partition=u1-service
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=@[GET_BCS_WALLTIME]
#SBATCH --deadline=@[DEADLINE]

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
LEAD_HOUR=@[LEAD_HOUR]
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
GFS_CYCLE_DELAY_HOURS=@[GFS_CYCLE_DELAY_HOURS]
ENVMODE="@[ENVMODE]"

source "${PACKAGEROOT}/etc/env.sh"
exec "${PACKAGEROOT}/scripts/get-bcs.sh" "${INIT_TIME}" "${LEAD_HOUR}" "${PACKAGEROOT}" "${DATAROOT}" "${GFS_CYCLE_DELAY_HOURS}"
