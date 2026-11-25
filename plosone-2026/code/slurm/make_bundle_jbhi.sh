#!/bin/bash
# Local (your machine): pack the JBHI campaign (M1 + P1 + P2) for Apollo.
#   bash slurm/make_bundle_jbhi.sh   ->  dist/hemed_apollo_jbhi.tar.gz
# Contents: src/, tests/, slurm/, the PhysioNet 2012 cohort as data/physionet2012.csv
# (+ data/ACTIVE_DATA so every job uses it), the Opacus wheels for P2
# (wheels_extra/, pure Python, pinned) and data/SHA256SUMS_jbhi, which
# submit_jbhi.sh checks before submitting.
# On Apollo: unpack into its own directory (e.g. ~/artigo14_jbhi) and
# `ln -s ~/artigo14/.venv .venv` (same environment as the 2026-11-17 campaign).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
OUT=dist/hemed_apollo_jbhi.tar.gz
COHORT=data/processed/physionet2012.csv
EXPECTED_COHORT_SHA=eac2417ad1130b8b
mkdir -p dist
[[ -f "${COHORT}" ]] || { echo "${COHORT} missing" >&2; exit 2; }
[[ "$(sha256sum "${COHORT}" | cut -c1-16)" == "${EXPECTED_COHORT_SHA}" ]] \
    || { echo "${COHORT} is not the cohort used on 2026-11-17" >&2; exit 2; }

STAGE=$(mktemp -d)
trap 'rm -rf "${STAGE}"' EXIT
cp -r src tests slurm requirements-hpc.txt requirements.txt LICENSE "${STAGE}/"
find "${STAGE}" -name '__pycache__' -prune -exec rm -rf {} +
mkdir -p "${STAGE}/data" "${STAGE}/wheels_extra"
cp "${COHORT}" "${STAGE}/data/physionet2012.csv"
cp data/processed/physionet2012_build.json data/processed/physionet2012_record_ids.csv "${STAGE}/data/"
echo "data/physionet2012.csv" > "${STAGE}/data/ACTIVE_DATA"
"${PY}" -m pip download --quiet --no-deps --only-binary=:all: --python-version 3.11 \
    -d "${STAGE}/wheels_extra" opacus==1.6.0 opt_einsum==3.4.0
(cd "${STAGE}" && find . -type f ! -path ./data/SHA256SUMS_jbhi | sed 's|^\./||' | sort \
    | xargs sha256sum > data/SHA256SUMS_jbhi)
tar -czf "${OUT}" -C "${STAGE}" .
echo "${OUT}: $(du -h "${OUT}" | cut -f1)"
sha256sum "${OUT}"
