#!/usr/bin/env bash
set -euo pipefail

INIT_TIME=$1
PACKAGEROOT=$2
DATAROOT=$3

source "$PACKAGEROOT/scripts/common.sh"
hrrrcast_require_args 3 "$0 INIT_TIME PACKAGEROOT DATAROOT" "$#"
PRESERVE_PATTERN=${PRESERVE_PATTERN:-hrrrcast.*.pgrb2*}
YYYYMMDD=$(cut -dT -f1 <<<"${INIT_TIME}" | tr -d '-')
HH=$(cut -dT -f2 <<<"${INIT_TIME}")
CLEANUP_DIR="${DATAROOT}/${YYYYMMDD}/${HH}"

if [[ ! -d "${CLEANUP_DIR}" ]]; then
    echo "Cleanup directory does not exist: ${CLEANUP_DIR}; nothing to do."
    exit 0
fi
if [[ "${CLEANUP_DIR}" == "/" || "${CLEANUP_DIR}" == "${HOME}" ]]; then
    echo "Cleanup directory cannot be the root or home directory" >&2
    exit 1
fi

total_files=$(find "${CLEANUP_DIR}" -type f | wc -l)
preserve_files=$(find "${CLEANUP_DIR}" -type f -name "${PRESERVE_PATTERN}" | wc -l)
echo "Cleaning ${CLEANUP_DIR}: $((total_files - preserve_files)) files to delete, ${preserve_files} to preserve"

deleted_count=0
error_count=0
while IFS= read -r -d '' file; do
    if rm -f "${file}"; then
        deleted_count=$((deleted_count + 1))
    else
        echo "Failed to delete ${file}" >&2
        error_count=$((error_count + 1))
    fi
done < <(find "${CLEANUP_DIR}" -type f ! -name "${PRESERVE_PATTERN}" -print0)

echo "Cleanup complete: deleted=${deleted_count}, errors=${error_count}, preserved=${preserve_files}"
(( error_count == 0 ))
