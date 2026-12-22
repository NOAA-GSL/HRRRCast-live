#!/bin/bash
#SBATCH --job-name=make_obs
#SBATCH --output=logs/make_obs_%j.out
#SBATCH --partition=u1-compute
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=@[MAKE_OBS_WALLTIME]
#SBATCH --deadline=@[DEADLINE]

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
ENVMODE="@[ENVMODE]"

source "${PACKAGEROOT}/etc/env.sh"
exec "${PACKAGEROOT}/scripts/make-obs.sh" "${INIT_TIME}" "${PACKAGEROOT}" "${DATAROOT}"