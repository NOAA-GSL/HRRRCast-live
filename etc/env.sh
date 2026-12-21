#!/usr/bin/env bash

# Machine-specific runtime setup. Override the defaults with
# HRRRCAST_CONDA_ROOT and HRRRCAST_CONDA_ENV when needed.
ENVMODE=${ENVMODE:-URSA}
ENVMODE=${ENVMODE^^}
HRRRCAST_CONDA_ENV=${HRRRCAST_CONDA_ENV:-hrrrcast}

case "${ENVMODE}" in
	OPN)
		HRRRCAST_CONDA_ROOT=${HRRRCAST_CONDA_ROOT:-/scratch3/NCEPDEV/nems/Linlin.Cui/miniforge3}
		;;
	URSA)
		HRRRCAST_CONDA_ROOT=${HRRRCAST_CONDA_ROOT:-/scratch3/BMC/gsd-hpcs/Daniel.Abdi/miniconda3}
		;;
	GENERIC)
		HRRRCAST_CONDA_ROOT=${HRRRCAST_CONDA_ROOT:-}
		;;
	*)
		echo "Unsupported ENVMODE '${ENVMODE}'. Expected OPN, URSA, or GENERIC." >&2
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

conda activate "${HRRRCAST_CONDA_ENV}"

# Load wgrib2 if needed
hrrrcast_load_wgrib2() {
	export WGRIB2=${WGRIB2:-wgrib2}
	if command -v "${WGRIB2}" >/dev/null 2>&1; then
		return 0
	fi

	case "${ENVMODE}" in
		OPN|URSA)
			module use /contrib/spack-stack/spack-stack-1.9.1/envs/ue-oneapi-2024.2.1/install/modulefiles/Core/
			module load stack-oneapi
			module load wgrib2
			;;
		GENERIC)
			;;
	esac

	command -v "${WGRIB2}" >/dev/null 2>&1 || {
		echo "${WGRIB2} is unavailable for ENVMODE=${ENVMODE}. Install wgrib2 or set WGRIB2 to its executable." >&2
		return 1
	}
}
