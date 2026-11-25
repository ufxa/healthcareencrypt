#!/bin/bash
# P1 (JBHI): encrypted logistic regression on the active cohort (PhysioNet
# 2012), n=2^13, full test set, 10 timing repetitions (src/he_logreg.py).
# Sizing: local test on the synthetic cohort ~1 min, 408 MiB peak; single
# process -> 1 CPU. --time 1 h is generous on purpose (module loading has
# stalled for >15 min before).
#SBATCH --job-name=hemed_m1_logreg
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=hemed_m1_logreg_%j.out
#SBATCH --error=hemed_m1_logreg_%j.err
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

mkdir -p extras
/usr/bin/time -v python -m src.he_logreg \
    --data "${DATA_FILE}" \
    --repeats 10 \
    --out extras/he_logreg.json \
    --audit-log extras/he_logreg_audit.jsonl
