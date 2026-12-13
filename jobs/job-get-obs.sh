#!/bin/bash
#SBATCH --job-name=get_obs
#SBATCH --output=logs/get_obs_%j.out
#SBATCH --partition=u1-service
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=@[GET_OBS_WALLTIME]
#SBATCH --deadline=@[DEADLINE]

# set vars
INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"

# conda
source ${PACKAGEROOT}/etc/env.sh

# earthdata token
export EARTHDATA_TOKEN="@[EARTHDATA_TOKEN]"

# job
echo "In get_obs, init_time=${INIT_TIME}"
python3 ${PACKAGEROOT}/src/get_obs.py ${INIT_TIME} --base_dir ${DATAROOT}