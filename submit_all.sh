#!/bin/bash

set -eo pipefail

# init time
CYCLE_LAG_HOURS=${CYCLE_LAG_HOURS:-4}
if [[ -n "${1:-}" ]]; then
    INIT_TIME=$1
else
    INIT_TIME=$(date -u -d "${CYCLE_LAG_HOURS} hours ago" '+%Y-%m-%dT%H')
fi

# lead time
CYCLE_HOUR=$(echo "$INIT_TIME" | grep -oP '\d{2}$')
if [[ -n "${2:-}" ]]; then
    LEAD_HOUR=$2
elif [[ "$CYCLE_HOUR" =~ ^(00|06|12|18)$ ]]; then
    LEAD_HOUR=48
else
    LEAD_HOUR=18 
fi

# number of ensembles and gpus
N_ENSEMBLES=${N_ENSEMBLES:-${3:-1}}
N_GPUS=${N_GPUS:-${4:-1}}

echo "Initialization time: ${INIT_TIME}"
echo "Lead hour: ${LEAD_HOUR}; ensemble members: ${N_ENSEMBLES}; GPU slots: ${N_GPUS}"

# Get the absolute path of this script and its directory.
SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname -- "$SCRIPT_PATH")

# other environment variables
PACKAGEROOT=${PACKAGEROOT:-${SCRIPT_DIR}}
DATAROOT=${DATAROOT:-${PACKAGEROOT}}
RUNPLOT=${RUNPLOT:-"YES"}
RUNCLEANUP=${RUNCLEANUP:-"NO"}
RUNDA=${RUNDA:-"NO"}
RENDER_ONLY=${RENDER_ONLY:-"NO"}

if [[ -z "${ENVMODE:-}" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        ENVMODE="URSA"
    else
        ENVMODE="GENERIC"
    fi
fi
ACCNR=${ACCNR:-gsd-hpcs}
FCST_ACCNR=${FCST_ACCNR:-$ACCNR}
FCST_QOS=${FCST_QOS:-gpuwf}
FCST_RESERVATION=${FCST_RESERVATION:-}

if [ -n "$FCST_RESERVATION" ]; then
    FCST_RESERVATION="--reservation=${FCST_RESERVATION}"
fi

# set wall clock time limits
if [[ "$LEAD_HOUR" > 18 ]]; then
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
if [[ "$CYCLE_HOUR" =~ ^(00|06|12|18)$ ]]; then
    DEADLINE="2100-01-01T00:00:00"
elif (( NOW_EPOCH - INIT_EPOCH <= 6*3600 )); then
    DEADLINE=$(date -u -d "${INIT_TIME}:00:00 UTC +10 hours" +"%Y-%m-%dT%H:%M:%S")
else
    DEADLINE="2100-01-01T00:00:00"
fi

# set environment variables
PMM_POLL_SECONDS=${PMM_POLL_SECONDS:-60}
PMM_MIN_AGE_SECONDS=${PMM_MIN_AGE_SECONDS:-90}
PMM_TIMEOUT_SECONDS=${PMM_TIMEOUT_SECONDS:-600}
NETCDF2GRIB_SECTION3=${NETCDF2GRIB_SECTION3:-}
WGRIB2=${WGRIB2:-wgrib2}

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

source "${PACKAGEROOT}/utils/atparse.bash"
if [ ! -d "$DATAROOT/logs" ]; then
    mkdir -p "${DATAROOT}/logs"
fi
cd "${DATAROOT}"

echo "PACKAGEROOT=${PACKAGEROOT},DATAROOT=${DATAROOT},ENVMODE=${ENVMODE}"

# =========================================
# Render job scripts from templates
# =========================================

render_job() {
    local template=$1
    local output=$2

    atparse < "${PACKAGEROOT}/jobs/${template}" > "${DATAROOT}/logs/${output}"
    if grep -Fq '@[' "${DATAROOT}/logs/${output}"; then
        echo "Unresolved template variable in ${template}" >&2
        return 1
    fi
    bash -n "${DATAROOT}/logs/${output}"
}

render_job job-get-ics.sh job-get-ics.sh
render_job job-get-bcs.sh job-get-bcs.sh
render_job job-get-obs.sh job-get-obs.sh
render_job job-make-ics.sh job-make-ics.sh
render_job job-make-bcs.sh job-make-bcs.sh
render_job job-make-obs.sh job-make-obs.sh
render_job job-fcst.sh job-fcst.sh
render_job job-plot.sh job-plot.sh
render_job job-plot.sh job-plot-pmm.sh
render_job job-compute-pmm.sh job-compute-pmm.sh
render_job job-cleanup.sh job-cleanup.sh

if [[ "${RENDER_ONLY}" == "YES" ]]; then
    echo "Rendered and validated job scripts under ${DATAROOT}/logs; no jobs submitted."
    exit 0
fi

# =========================================
# Submit jobs in order, with dependencies
# =========================================

# Submit through Slurm or execute the rendered script locally.
submit_with_check() {
    local arg
    local array_spec=
    local array_start
    local array_end
    local jobid
    local job_script
    local task_index

    if ! command -v sbatch >/dev/null 2>&1; then
        job_script=${!#}
        if [[ ! -r "${job_script}" ]]; then
            echo "Cannot read rendered job script: ${job_script}" >&2
            return 1
        fi

        for arg in "$@"; do
            case "${arg}" in
                --array=*) array_spec=${arg#--array=} ;;
            esac
        done

        if [[ -n "${array_spec}" ]]; then
            if [[ ! "${array_spec}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
                echo "Unsupported local array range: ${array_spec}" >&2
                return 1
            fi
            array_start=${BASH_REMATCH[1]}
            array_end=${BASH_REMATCH[2]}
            for ((task_index = array_start; task_index <= array_end; task_index++)); do
                echo "Running ${job_script} locally with task index ${task_index}" >&2
                SLURM_ARRAY_TASK_ID=${task_index} bash "${job_script}" >&2 || return 1
            done
        else
            echo "Running ${job_script} locally" >&2
            bash "${job_script}" >&2 || return 1
        fi

        echo "local-${BASHPID}"
        return 0
    fi

    if ! jobid=$("$@"); then
        echo "Failed to submit job: $*" >&2
        return 1
    fi

    if [[ -z "${jobid}" ]]; then
        echo "Failed to submit job: $*" >&2
        return 1
    fi
    echo "${jobid}"
}

report_job_result() {
    local description=$1
    local jobid=$2

    if [[ "${jobid}" == local-* ]]; then
        echo "Completed ${description} locally (${jobid})"
    else
        echo "Submitted ${description}: ${jobid}"
    fi
}

jobid1=$(submit_with_check sbatch --parsable "${DATAROOT}/logs/job-get-ics.sh")
report_job_result "initial-condition download" "${jobid1}"

jobid2=$(submit_with_check sbatch --parsable "${DATAROOT}/logs/job-get-bcs.sh")
report_job_result "boundary-condition download" "${jobid2}"

if [ "$RUNDA" == "YES" ]; then
    jobid_obs_get=$(submit_with_check sbatch --parsable "${DATAROOT}/logs/job-get-obs.sh")
    report_job_result "observation download" "${jobid_obs_get}"
fi

jobid3=$(submit_with_check sbatch --dependency=afterok:$jobid1 --parsable "${DATAROOT}/logs/job-make-ics.sh")
report_job_result "initial-condition preparation" "${jobid3}"

jobid4=$(submit_with_check sbatch --dependency=afterok:$jobid2 --parsable "${DATAROOT}/logs/job-make-bcs.sh")
report_job_result "boundary-condition preparation" "${jobid4}"

forecast_dependencies="$jobid3:$jobid4"
if [ "$RUNDA" == "YES" ]; then
    jobid_obs_make=$(submit_with_check sbatch --dependency=afterok:$jobid1:$jobid_obs_get --parsable "${DATAROOT}/logs/job-make-obs.sh")
    report_job_result "observation preparation" "${jobid_obs_make}"
    forecast_dependencies="$forecast_dependencies:$jobid_obs_make"
fi

# submit forecasts as a job array over GPU slots; member range computed in job-fcst.sh
jobid5=$(submit_with_check sbatch --dependency=afterok:$forecast_dependencies --array=0-$((N_GPUS-1)) --wait-all-nodes=1 ${FCST_RESERVATION} --parsable "${DATAROOT}/logs/job-fcst.sh")
report_job_result "forecast array" "${jobid5}"
last_jobid=$jobid5

# submit plots as job array
if [ "$RUNPLOT" == "YES" ]; then
    jobid6=$(submit_with_check sbatch --dependency=afterok:$jobid5 --array=0-$((N_GPUS-1)) --wait-all-nodes=1 --parsable "${DATAROOT}/logs/job-plot.sh")
    report_job_result "member-plot array" "${jobid6}"
    last_jobid=$jobid6
fi

# ensemble PMM
if [ $N_ENSEMBLES -ge 2 ]; then
    jobid7=$(submit_with_check sbatch --dependency=after:$jobid5 --parsable "${DATAROOT}/logs/job-compute-pmm.sh")
    report_job_result "ensemble processing" "${jobid7}"
    last_jobid=$jobid7

    if [ "$RUNPLOT" == "YES" ]; then
        jobid8=$(submit_with_check sbatch --dependency=afterok:$jobid7 --parsable "${DATAROOT}/logs/job-plot-pmm.sh")
        report_job_result "ensemble plotting" "${jobid8}"
        last_jobid=$jobid8
    fi
fi

# submit cleanup job to run after all jobs complete
if [ "$RUNCLEANUP" == "YES" ]; then
    jobid_cleanup=$(submit_with_check sbatch --dependency=afterany:$last_jobid --parsable "${DATAROOT}/logs/job-cleanup.sh")
    report_job_result "cleanup" "${jobid_cleanup}"
fi

