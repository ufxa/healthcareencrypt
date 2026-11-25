#!/bin/bash
# Input cohort for every Article 14 job and submit script (sourced, not run).
# data/ACTIVE_DATA, when present, names the cohort file; it is written only by
# `bash slurm/make_bundle.sh physionet2012`. Without it the synthetic cohort is
# used, so the original campaign behaves exactly as before.
DATA_FILE="data/cohort.csv"
if [[ -f data/ACTIVE_DATA ]]; then
    DATA_FILE="$(tr -d '[:space:]' < data/ACTIVE_DATA)"
fi
if [[ ! -f "${DATA_FILE}" ]]; then
    echo "Input cohort ${DATA_FILE} not found; copy the full bundle." >&2
    exit 2
fi
export DATA_FILE
