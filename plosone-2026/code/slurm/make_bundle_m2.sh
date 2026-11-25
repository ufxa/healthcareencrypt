#!/bin/bash
# Local: pack the M2 job for Apollo -> dist/hemed_apollo_m2.tar.gz
# Unpack it inside ~/artigo14_jbhi (keeps runs_m1/ from the M1 campaign).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=dist/hemed_apollo_m2.tar.gz
mkdir -p dist
[[ "$(sha256sum data/processed/physionet2012.csv | cut -c1-16)" == "eac2417ad1130b8b" ]] || { echo "unexpected PhysioNet cohort" >&2; exit 2; }
[[ -f data/processed/eicu_demo.csv ]] || { echo "run scripts/build_eicu_demo_cohort.py first" >&2; exit 2; }
STAGE=$(mktemp -d)
trap 'rm -rf "${STAGE}"' EXIT
cp -r src slurm "${STAGE}/"
find "${STAGE}" -name '__pycache__' -prune -exec rm -rf {} +
mkdir -p "${STAGE}/data"
cp data/processed/physionet2012.csv "${STAGE}/data/physionet2012.csv"
cp data/processed/eicu_demo.csv data/processed/eicu_demo_build.json "${STAGE}/data/"
(cd "${STAGE}" && find . -type f ! -path ./data/SHA256SUMS_m2 | sed 's|^\./||' | sort \
    | xargs sha256sum > data/SHA256SUMS_m2)
tar -czf "${OUT}" -C "${STAGE}" .
echo "${OUT}: $(du -h "${OUT}" | cut -f1)"
sha256sum "${OUT}"
