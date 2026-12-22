#!/bin/bash
#SBATCH --job-name=cleanup
#SBATCH --output=logs/cleanup_%j.out
#SBATCH --partition=u1-service
#SBATCH --account=@[ACCNR]
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --mem=4G

set -eo pipefail

INIT_TIME="@[INIT_TIME]"
DATAROOT="@[DATAROOT]"
PACKAGEROOT="@[PACKAGEROOT]"

exec "${PACKAGEROOT}/scripts/cleanup.sh" "${INIT_TIME}" "${PACKAGEROOT}" "${DATAROOT}"
