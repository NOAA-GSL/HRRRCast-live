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

# set vars
INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"

# extract date and hour
DATE=${INIT_TIME%%T*}
DATE=${DATE//-/}
HOUR=${INIT_TIME#*T}

# conda
source ${PACKAGEROOT}/etc/env.sh

# job
echo "In make_obs, init_time=${INIT_TIME}"
python3 ${PACKAGEROOT}/src/make_obs.py ${PACKAGEROOT}/net-diffusion/normalize-stats.nc ${INIT_TIME} --hrrr_grid_file ${DATAROOT}/${DATE}/${HOUR}/hrrr_${DATE}_${HOUR}_surface.grib2 --base_dir ${DATAROOT} --output_dir ${DATAROOT}