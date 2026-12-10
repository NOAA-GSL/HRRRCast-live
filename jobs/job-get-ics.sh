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

# set vars
INIT_TIME="@[INIT_TIME]"
PACKAGEROOT="@[PACKAGEROOT]"
DATAROOT="@[DATAROOT]"
RUNDA="@[RUNDA]"

# conda
source ${PACKAGEROOT}/etc/env.sh

# job
GET_ICS_ARGS=()
if [ "$RUNDA" == "YES" ]; then
    GET_ICS_ARGS+=(--forecast-background)
fi

echo "In get_ics, init_time=${INIT_TIME}, run_da=${RUNDA}"
python3 ${PACKAGEROOT}/src/get_ics.py ${INIT_TIME} --base_dir ${DATAROOT} "${GET_ICS_ARGS[@]}"
