#!/bin/bash
# M2 (JBHI): extra encrypted measurements in one job (src/experiments/run_m2.py):
#   c030  - C030-inspired 48-16-1 x^2 network, 10 seeds, CKKS n=2^13 (minutes);
#   slots - M1 deg-7 network (replica 0) with the whole test set / 16,384 slots in one
#           batch, n=2^15 (2 encrypted passes);
#   eicu  - the 10 M1 deg-7 networks under CKKS on the eICU-CRD Demo cohort (10 passes).
# Sizing: same circuit and 16 workers as the 2026-11-17/20 campaigns (pilot PSS peak
# 46.6 GB -> 59G; one n=2^15 pass of this network took ~200-330 s there); 12 passes
# ~ 1 h, so --time 3 h keeps ~3x headroom. Needs runs_m1/ from the M1 campaign.
#SBATCH --job-name=hemed_m2
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=03:00:00
#SBATCH --output=hemed_m2_%j.out
#SBATCH --error=hemed_m2_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module load python/3.11.9-quwmrvs
set -u
source slurm/_resource_lock.sh
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HEMED_PLATFORM="cenapad-apollo-cpuq"
export PYTHONUNBUFFERED=1

/usr/bin/time -v python -m src.experiments.run_m2 \
    --part all \
    --workers "${WORKERS}" \
    --dev data/physionet2012.csv \
    --eicu data/eicu_demo.csv \
    --runs-dir runs_m1 \
    --out m2_results
