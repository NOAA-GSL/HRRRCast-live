#!/usr/bin/env bash

hrrrcast_require_args() {
    local expected=$1
    local usage=$2
    local actual=$3
    if (( actual != expected )); then
        echo "Usage: ${usage}" >&2
        return 2
    fi
}

hrrrcast_member_range() {
    local task_index=$1
    local member_count=$2
    local worker_count=$3

    if [[ ! "${task_index}" =~ ^[0-9]+$ || ! "${member_count}" =~ ^[0-9]+$ || ! "${worker_count}" =~ ^[0-9]+$ ]]; then
        echo "Member assignment values must be non-negative integers" >&2
        return 2
    fi
    if (( member_count < 1 || worker_count < 1 || task_index < 0 || task_index >= worker_count )); then
        echo "Invalid member assignment: task_index=${task_index}, member_count=${member_count}, worker_count=${worker_count}" >&2
        return 2
    fi

    local chunk=$((member_count / worker_count))
    local remainder=$((member_count % worker_count))
    local extra=0
    local start
    local end

    if (( task_index < remainder )); then
        extra=1
        start=$((task_index * chunk + task_index))
    else
        start=$((task_index * chunk + remainder))
    fi
    end=$((start + chunk + extra - 1))

    if (( start > end )); then
        return 1
    fi
    printf '%s-%s\n' "${start}" "${end}"
}
