#!/bin/bash
# Evidence for the paper's n=2^14 statement: run the degree-3 network at
# n=2^14 on the FULL test set, with the trained model of campaign replica 0, so
# it compares directly with that replica's n=2^15 results. Not part of runs/.
#SBATCH --job-name=hemed_n14
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=hemed_n14_%j.out
#SBATCH --error=hemed_n14_%j.err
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

CHECKPOINT=replication_state/replica-000/checkpoint.pt
[[ -f "${CHECKPOINT}" ]] || { echo "missing ${CHECKPOINT}" >&2; exit 2; }
mkdir -p n14_check

/usr/bin/time -v python -m src.he_inference \
    --model "${CHECKPOINT}" \
    --data data/cohort.csv \
    --ckks-n 14 \
    --workers "${WORKERS}" \
    --out n14_check/he_n14_replica000.json
