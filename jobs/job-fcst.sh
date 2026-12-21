#!/bin/bash
#SBATCH --job-name=fcst
#SBATCH --output=logs/fcst_%j.out
#SBATCH --partition=u1-h100
#SBATCH --qos=@[FCST_QOS]
#SBATCH --gres=gpu:h100:1
#SBATCH --account=@[FCST_ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=@[FCST_WALLTIME]
#SBATCH --deadline=@[DEADLINE]
#SBATCH --mem=160G

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
LEAD_HOUR=@[LEAD_HOUR]
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
ENVMODE="@[ENVMODE]"
N_ENSEMBLES=@[N_ENSEMBLES]
N_GPUS=@[N_GPUS]
RUNDA="@[RUNDA]"

export NETCDF2GRIB_SECTION3="@[NETCDF2GRIB_SECTION3]"
export WGRIB2="@[WGRIB2]"

source "${PACKAGEROOT}/etc/env.sh"
hrrrcast_load_wgrib2
TASK_INDEX=${SLURM_ARRAY_TASK_ID:-0}
bash "${PACKAGEROOT}/scripts/forecast.sh" "${INIT_TIME}" "${LEAD_HOUR}" "${PACKAGEROOT}" "${DATAROOT}" \
    "${N_ENSEMBLES}" "${N_GPUS}" "${TASK_INDEX}" "${RUNDA}"
