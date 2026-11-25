#!/bin/bash
# Logistic-regression baseline under CKKS (src/he_logreg.py): n=2^13, chain
# 60+40+60, one weighted sum per batch, full test set, 10 timing repetitions.
# Answers "why an MLP?" and gives the latency of a depth-1 encrypted model on
# the same node type as the campaign. Not part of runs/.
#
# Sizing (local test on 2026-10-29, not on Apollo): ~0.35 s per 512-record
# batch, 9 batches x 10 repetitions ~ 1 min of compute, 408 MiB peak RSS.
# Single process, so one CPU. --time (1 h) is far over 3x the estimate on
# purpose: nothing was measured on Apollo yet, the node may be slower than the
# laptop, and module loading has stalled for >15 min before. A job killed at
# its limit loses its output and the limit cannot be raised afterwards.
# --mem is ~5x the measured peak.
# Submit through slurm/submit_logreg.sh (CENAPAD-UFC rule checks).
#SBATCH --job-name=hemed_logreg
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=hemed_logreg_%j.out
#SBATCH --error=hemed_logreg_%j.err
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
export HEMED_PLATFORM="cenapad-apollo-cpuq"
export PYTHONUNBUFFERED=1

mkdir -p logreg_he
/usr/bin/time -v python -m src.he_logreg \
    --data data/cohort.csv \
    --repeats 10 \
    --out logreg_he/he_logreg.json \
    --audit-log logreg_he/audit.jsonl
