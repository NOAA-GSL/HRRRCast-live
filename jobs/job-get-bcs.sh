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

# set vars
INIT_TIME="@[INIT_TIME]"
LEAD_HOUR=@[LEAD_HOUR]
PACKAGEROOT=@[PACKAGEROOT]
DATAROOT=@[DATAROOT]
GFS_CYCLE_DELAY_HOURS=@[GFS_CYCLE_DELAY_HOURS]
 
# conda
source ${PACKAGEROOT}/etc/env.sh

# job
echo "In get_bcs, init_time=${INIT_TIME}, lead_hour=${LEAD_HOUR}, gfs_cycle_delay_hours=${GFS_CYCLE_DELAY_HOURS}"
python3 ${PACKAGEROOT}/src/get_bcs.py ${INIT_TIME} ${LEAD_HOUR} --base_dir ${DATAROOT} --cycle_delay_hours ${GFS_CYCLE_DELAY_HOURS}
