#!/usr/bin/env bash

set -euo pipefail

API_KEY="${PRISM_API_KEY:?Please set PRISM_API_KEY}"
BASE_DIR="${1:-$PWD}"

if ! command -v axs &>/dev/null; then
    echo "ERROR: axs not found on PATH" >&2
    exit 1
fi

run_ids=()

for dir in "$BASE_DIR"/*/; do
    [[ -d "$dir" ]] || continue
    entry="${dir%/}"

    echo "Registering $entry..." >&2

    output=$(axs byname register_run , run \
            --prism_api_key="$API_KEY" \
            --entry_path="$entry" 2>&1) || {
        echo "ERROR: axs failed for $entry" >&2
        echo "$output" >&2
        continue
    }

    line=$(grep 'Run created:' <<< "$output" || true)
    run_id="${line#*Run created: }"

    if [[ -n "$run_id" ]]; then
        run_ids+=("$run_id")
        echo "Run ID: $run_id" >&2
    else
        echo "WARNING: Could not extract run ID from $entry" >&2
    fi
done

if [[ ${#run_ids[@]} -eq 0 ]]; then
    echo "ERROR: No run IDs registered." >&2
    exit 1
fi

old_ifs="$IFS"
IFS=:
echo "${run_ids[*]}"
IFS="$old_ifs"