#!/bin/bash
# Local (your machine): pack only what the Article 14 cpuq campaign needs.
#   bash slurm/make_bundle.sh                 ->  dist/hemed_apollo.tar.gz (synthetic cohort)
#   bash slurm/make_bundle.sh physionet2012   ->  dist/hemed_apollo_physionet2012.tar.gz
# The physionet2012 bundle also carries data/ACTIVE_DATA, which makes every job
# and submit script use data/physionet2012.csv (see slurm/_dataset.sh). Unpack
# it into its own directory on Apollo so its runs/ never mix with the synthetic
# campaign.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
VARIANT="${1:-synthetic}"
FILES=(src tests slurm data/cohort.csv requirements-hpc.txt requirements.txt LICENSE README.md)

case "${VARIANT}" in
    synthetic)
        OUT=dist/hemed_apollo.tar.gz
        tar --exclude='__pycache__' --exclude='*.pyc' -czf "${OUT}" "${FILES[@]}"
        ;;
    physionet2012)
        OUT=dist/hemed_apollo_physionet2012.tar.gz
        for f in data/physionet2012.csv data/physionet2012_build.json data/physionet2012_record_ids.csv; do
            [[ -f "${f}" ]] || { echo "${f} missing: run python scripts/build_physionet2012_cohort.py" >&2; exit 2; }
        done
        STAGE=$(mktemp -d)
        trap 'rm -rf "${STAGE}"' EXIT
        mkdir -p "${STAGE}/data"
        echo "data/physionet2012.csv" > "${STAGE}/data/ACTIVE_DATA"
        tar --exclude='__pycache__' --exclude='*.pyc' -cf "${OUT%.gz}" "${FILES[@]}" \
            data/physionet2012.csv data/physionet2012_build.json data/physionet2012_record_ids.csv
        tar -rf "${OUT%.gz}" -C "${STAGE}" data/ACTIVE_DATA
        gzip -f "${OUT%.gz}"
        ;;
    *)
        echo "unknown variant '${VARIANT}' (use: synthetic | physionet2012)" >&2
        exit 2
        ;;
esac

echo "${OUT}: $(du -h "${OUT}" | cut -f1)"
tar -tzf "${OUT}" | grep -cE '\.(py|sh|sbatch)$' | xargs echo "code files:"
sha256sum "${OUT}"
