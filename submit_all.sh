#!/bin/bash

set -x

INIT_TIME=${1:-"2024-07-17T23"}
LEAD_HOUR=${2:-18}
N_ENSEMBLES=${3:-1}
N_GPUS=${4:-1}
PACKAGEROOT=${5:-`pwd`}
DATAROOT=${6:-`pwd`}
RUNPLOT=${7:-"YES"}
ENVMODE=${8:-``}
RUNCLEANUP=${9:-"NO"}
RUNDA=${10:-"NO"}

ACCNR=${ACCNR:-gsd-hpcs}
FCST_ACCNR=${FCST_ACCNR:-$ACCNR}
FCST_QOS=${FCST_QOS:-gpuwf}
FCST_RESERVATION=${FCST_RESERVATION:-}

if [ -n "$FCST_RESERVATION" ]; then
    FCST_RESERVATION="--reservation=${FCST_RESERVATION}"
fi

# set wall clock time limits
hr=$(echo "$INIT_TIME" | grep -oP '\d{2}$')
if [[ "$hr" =~ ^(00|06|12|18)$ ]]; then
    FCST_WALLTIME="02:20:00"
    PMM_WALLTIME="02:35:00"
    GET_BCS_WALLTIME="00:30:00"
    MAKE_BCS_WALLTIME="01:00:00"
else
    FCST_WALLTIME="01:00:00"
    PMM_WALLTIME="01:15:00"
    GET_BCS_WALLTIME="00:15:00"
    MAKE_BCS_WALLTIME="00:30:00"
fi

GET_ICS_WALLTIME="00:10:00"
MAKE_ICS_WALLTIME="00:10:00"
GET_OBS_WALLTIME="00:15:00"
MAKE_OBS_WALLTIME="00:15:00"
PLOT_WALLTIME="00:30:00"

# set deadline only for near-realtime non-synoptic runs
INIT_EPOCH=$(date -u -d "${INIT_TIME}:00:00 UTC" +"%s")
NOW_EPOCH=$(date -u +"%s")
if [[ "$hr" =~ ^(00|06|12|18)$ ]]; then
    DEADLINE="2100-01-01T00:00:00"
elif (( NOW_EPOCH - INIT_EPOCH <= 6*3600 )); then
    DEADLINE=$(date -u -d "${INIT_TIME}:00:00 UTC +10 hours" +"%Y-%m-%dT%H:%M:%S")
else
    DEADLINE="2100-01-01T00:00:00"
fi

# set environment variables
PMM_POLL_SECONDS="60"
PMM_MIN_AGE_SECONDS="90"
PMM_TIMEOUT_SECONDS="600"
NETCDF2GRIB_SECTION3=
WGRIB2="wgrib2"

# GFS delay is 4 hrs
GFS_PUBLICATION_DELAY_HOURS=4

# compute by how many hours to lag GFS forecast data
GFS_REMAINING_DELAY_SECONDS=$((
    INIT_EPOCH + GFS_PUBLICATION_DELAY_HOURS * 3600 - NOW_EPOCH
))
if (( GFS_REMAINING_DELAY_SECONDS > 0 )); then
    GFS_CYCLE_DELAY_HOURS=$((
        (GFS_REMAINING_DELAY_SECONDS + 3599) / 3600
    ))
else
    GFS_CYCLE_DELAY_HOURS=0
fi
echo "GFS cycle delay: ${GFS_CYCLE_DELAY_HOURS} hours"

# submit job and check for failures
submit_with_check() {
    local jobid
    jobid=$(eval "$@")
    if [[ $? -ne 0 || -z "$jobid" ]]; then
        echo "Failed to submit job: $*" >&2
        exit 1
    fi
    echo "$jobid"
}

source ./atparse.bash
if [ ! -d "$DATAROOT/logs" ]; then
    mkdir -p $DATAROOT/logs
fi
cd $DATAROOT

echo "PACKAGEROOT=$PACKAGEROOT,DATAROOT=$DATAROOT"

atparse < $PACKAGEROOT/jobs/job-get-ics.sh > $DATAROOT/logs/job-get-ics.sh
jobid1=$(submit_with_check sbatch --parsable $DATAROOT/logs/job-get-ics.sh)
echo "Submitted job: $jobid1"

atparse < $PACKAGEROOT/jobs/job-get-bcs.sh > $DATAROOT/logs/job-get-bcs.sh
jobid2=$(submit_with_check sbatch --parsable $DATAROOT/logs/job-get-bcs.sh)
echo "Submitted job: $jobid2"

if [ "$RUNDA" == "YES" ]; then
    atparse < $PACKAGEROOT/jobs/job-get-obs.sh > $DATAROOT/logs/job-get-obs.sh
    jobid_obs_get=$(submit_with_check sbatch --parsable $DATAROOT/logs/job-get-obs.sh)
    echo "Submitted observation download job: $jobid_obs_get"
fi

atparse < $PACKAGEROOT/jobs/job-make-ics.sh > $DATAROOT/logs/job-make-ics.sh
jobid3=$(submit_with_check sbatch --dependency=afterok:$jobid1 --parsable $DATAROOT/logs/job-make-ics.sh)
echo "Submitted job: $jobid3"

atparse < $PACKAGEROOT/jobs/job-make-bcs.sh > $DATAROOT/logs/job-make-bcs.sh
jobid4=$(submit_with_check sbatch --dependency=afterok:$jobid2 --parsable $DATAROOT/logs/job-make-bcs.sh)
echo "Submitted job: $jobid4"

forecast_dependencies="$jobid3:$jobid4"
if [ "$RUNDA" == "YES" ]; then
    atparse < $PACKAGEROOT/jobs/job-make-obs.sh > $DATAROOT/logs/job-make-obs.sh
    jobid_obs_make=$(submit_with_check sbatch --dependency=afterok:$jobid1:$jobid_obs_get --parsable $DATAROOT/logs/job-make-obs.sh)
    echo "Submitted observation preparation job: $jobid_obs_make"
    forecast_dependencies="$forecast_dependencies:$jobid_obs_make"
fi

# submit forecasts as a job array over GPU slots; member range computed in job-fcst.sh
atparse < $PACKAGEROOT/jobs/job-fcst.sh > $DATAROOT/logs/job-fcst.sh
jobid5=$(submit_with_check sbatch --dependency=afterok:$forecast_dependencies --array=0-$((N_GPUS-1)) --wait-all-nodes=1 ${FCST_RESERVATION} --parsable $DATAROOT/logs/job-fcst.sh)
echo "Submitted forecast job array: $jobid5"
last_jobid=$jobid5

# submit plots as job array
if [ "$RUNPLOT" == "YES" ]; then
    atparse < $PACKAGEROOT/jobs/job-plot.sh > $DATAROOT/logs/job-plot.sh
    jobid6=$(submit_with_check sbatch --dependency=afterok:$jobid5 --array=0-$((N_GPUS-1)) --wait-all-nodes=1 --parsable $DATAROOT/logs/job-plot.sh)
    echo "Submitted plot job array: $jobid6"
    last_jobid=$jobid6
fi

# ensemble PMM
if [ $N_ENSEMBLES -ge 2 ]; then
    atparse < $PACKAGEROOT/jobs/job-compute-pmm.sh > $DATAROOT/logs/job-compute-pmm.sh
    jobid7=$(submit_with_check sbatch --dependency=after:$jobid5 --parsable $DATAROOT/logs/job-compute-pmm.sh)
    echo "Submitted job: $jobid7"
    last_jobid=$jobid7

    if [ "$RUNPLOT" == "YES" ]; then
        atparse < $PACKAGEROOT/jobs/job-plot.sh > $DATAROOT/logs/job-plot-pmm.sh
        jobid8=$(submit_with_check sbatch --dependency=afterok:$jobid7 --parsable $DATAROOT/logs/job-plot-pmm.sh)
        echo "Submitted job: $jobid8"
        last_jobid=$jobid8
    fi
fi

# submit cleanup job to run after all jobs complete
if [ "$RUNCLEANUP" == "YES" ]; then
    atparse < $PACKAGEROOT/jobs/job-cleanup.sh > $DATAROOT/logs/job-cleanup.sh
    jobid_cleanup=$(submit_with_check sbatch --dependency=afterany:$last_jobid --parsable $DATAROOT/logs/job-cleanup.sh)
    echo "Submitted cleanup job: $jobid_cleanup (depends on job $last_jobid)"
fi

