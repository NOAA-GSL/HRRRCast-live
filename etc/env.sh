#!/usr/bin/env bash

# Machine-specific runtime setup. Override the defaults with
# HRRRCAST_CONDA_ROOT and HRRRCAST_CONDA_ENV when needed.
ENVMODE=${ENVMODE:-URSA}
ENVMODE=${ENVMODE^^}
HRRRCAST_CONDA_ENV=${HRRRCAST_CONDA_ENV:-hrrrcast}

case "${ENVMODE}" in
	URSA)
		HRRRCAST_CONDA_ROOT=${HRRRCAST_CONDA_ROOT:-/scratch3/BMC/gsd-hpcs/Daniel.Abdi/miniconda3}
		;;
	GENERIC)
		HRRRCAST_CONDA_ROOT=${HRRRCAST_CONDA_ROOT:-}
		;;
	*)
		echo "Unsupported ENVMODE '${ENVMODE}'. Expected URSA or GENERIC." >&2
		return 2
		;;
esac

if [[ -n "${HRRRCAST_CONDA_ROOT}" ]]; then
	conda_setup="${HRRRCAST_CONDA_ROOT}/etc/profile.d/conda.sh"
	if [[ ! -f "${conda_setup}" ]]; then
		echo "Conda initialization file not found: ${conda_setup}" >&2
		return 1
	fi
	source "${conda_setup}"
elif command -v conda >/dev/null 2>&1; then
	eval "$(conda shell.bash hook)"
else
	echo "Conda is unavailable. Set HRRRCAST_CONDA_ROOT for ENVMODE=${ENVMODE}." >&2
	return 1
fi

export PYTHONNOUSERSITE=1
conda activate "${HRRRCAST_CONDA_ENV}"
