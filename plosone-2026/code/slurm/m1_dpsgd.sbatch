#!/bin/bash
# P2 (JBHI): DP-SGD baseline (epsilon=1), 10 seeds, on the active cohort
# (src/experiments/run_dpsgd.py). Opacus is not in the shared .venv; its pure-
# Python wheels travel in the bundle (wheels_extra/) and are installed here,
# inside the job, into a job-local directory (no internet on compute nodes,
# no change to the shared environment).
# Sizing: local laptop test (2026-11-20, PhysioNet, 2 threads): 111 s per seed,
# so 10 seeds ~20 min; 4 CPUs, 8G, 1 h.
#SBATCH --job-name=hemed_m1_dpsgd
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=hemed_m1_dpsgd_%j.out
#SBATCH --error=hemed_m1_dpsgd_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module load python/3.11.9-quwmrvs
set -u
source slurm/_resource_lock.sh
source .venv/bin/activate
source slurm/_dataset.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HEMED_PLATFORM="cenapad-apollo-cpuq"
export PYTHONUNBUFFERED=1

EXTRA_SITE="${PWD}/extras_site"
rm -rf "${EXTRA_SITE}"
python -m pip install --no-index --no-deps --quiet --target "${EXTRA_SITE}" wheels_extra/*.whl
export PYTHONPATH="${EXTRA_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import opacus; print('opacus', opacus.__version__)"

mkdir -p extras
/usr/bin/time -v python -m src.experiments.run_dpsgd \
    --data "${DATA_FILE}" \
    --runs 10 \
    --out extras/dpsgd.json
