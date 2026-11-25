#!/bin/bash
# Local (your machine): download the Linux x86_64 / Python 3.11 wheels the
# campaign needs, because Apollo compute nodes have no internet access. The
# setup job then installs them offline, inside Slurm.
#   bash slurm/fetch_wheels.sh   ->  dist/hemed_wheels.tar
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf wheels && mkdir -p wheels dist
TARGET=(--only-binary=:all: --python-version 3.11
        --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64
        --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64)

# CPU-only PyTorch (cpuq has no GPU; CUDA wheels are ~2 GB).
python3 -m pip download -q -d wheels "${TARGET[@]}" torch \
    --index-url https://download.pytorch.org/whl/cpu
python3 -m pip download -q -d wheels "${TARGET[@]}" -r requirements-hpc.txt

tar -cf dist/hemed_wheels.tar wheels
echo "dist/hemed_wheels.tar: $(du -h dist/hemed_wheels.tar | cut -f1), $(ls wheels | wc -l) wheels"
ls wheels | sed 's/-[0-9].*//' | sort -u | tr '\n' ' '; echo
