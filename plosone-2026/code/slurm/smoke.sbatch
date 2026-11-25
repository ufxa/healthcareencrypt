#!/bin/bash
# Environment check, run as a job (never on the apollo headnode): unit tests, then
# 1 epoch + shallow CKKS I/O at n=2^13. Single-threaded, so it asks for 1 CPU.
# Not evidence. Always re-runs (no resume), since it checks the current environment.
#SBATCH --job-name=hemed_smoke
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=hemed_smoke_%j.out
#SBATCH --error=hemed_smoke_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
# Make the 'module' command available in this non-interactive shell; system
# profile scripts may reference unset variables, so relax -u while loading.
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module load python/3.11.9-quwmrvs
set -u
# Pin to exactly the allocated CPUs; refuse to run otherwise (see the file).
source slurm/_resource_lock.sh
source .venv/bin/activate
source slurm/_dataset.sh  # input cohort (synthetic or PhysioNet 2012)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HEMED_PLATFORM="cenapad-apollo-cpuq"
export PYTHONUNBUFFERED=1  # progress lines reach the .out file immediately

python -m unittest discover tests

/usr/bin/time -v python -m src.experiments.run_replications \
    --smoke-test --step all --device cpu --workers 1 --no-skip-completed \
    --data "${DATA_FILE}"
