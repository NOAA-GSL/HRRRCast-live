#!/bin/bash
#SBATCH --job-name=plot
#SBATCH --output=logs/plot_%j.out
#SBATCH --partition=u1-compute
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=@[LEAD_HOUR]
#SBATCH --time=@[PLOT_WALLTIME]
#SBATCH --deadline=@[DEADLINE]
#SBATCH --exclusive

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
LEAD_HOUR=@[LEAD_HOUR]
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
N_ENSEMBLES=@[N_ENSEMBLES]
N_GPUS=@[N_GPUS]
ENVMODE="@[ENVMODE]"

source "${PACKAGEROOT}/etc/env.sh"
TASK_INDEX=${SLURM_ARRAY_TASK_ID:-summary}
exec "${PACKAGEROOT}/scripts/plot.sh" "${INIT_TIME}" "${LEAD_HOUR}" "${PACKAGEROOT}" "${DATAROOT}" \
    "${N_ENSEMBLES}" "${N_GPUS}" "${TASK_INDEX}"
