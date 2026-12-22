#!/bin/bash
#SBATCH --job-name=compute_pmm
#SBATCH --output=logs/compute_pmm_%j.out
#SBATCH --partition=u1-compute
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=@[PMM_WALLTIME]
#SBATCH --deadline=@[DEADLINE]
#SBATCH --mem=128G

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
LEAD_HOUR=@[LEAD_HOUR]
N_ENSEMBLES=@[N_ENSEMBLES]
ENVMODE="@[ENVMODE]"

export PMM_POLL_SECONDS=@[PMM_POLL_SECONDS]
export PMM_MIN_AGE_SECONDS=@[PMM_MIN_AGE_SECONDS]
export PMM_TIMEOUT_SECONDS=@[PMM_TIMEOUT_SECONDS]
export NETCDF2GRIB_SECTION3="@[NETCDF2GRIB_SECTION3]"
export WGRIB2="@[WGRIB2]"

source "${PACKAGEROOT}/etc/env.sh"
hrrrcast_load_wgrib2
exec "${PACKAGEROOT}/scripts/compute-pmm.sh" "${INIT_TIME}" "${LEAD_HOUR}" "${PACKAGEROOT}" "${DATAROOT}" "${N_ENSEMBLES}"
