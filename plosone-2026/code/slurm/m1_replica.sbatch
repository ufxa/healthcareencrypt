#!/bin/bash
# M1 (JBHI): one replica (seed 42+REPLICA_INDEX) of approximation-aware
# training + real CKKS inference (src/experiments/run_m1.py). Submit through
# slurm/submit_jbhi.sh, which sets REPLICA_INDEX and chains the replicas.
#
# Sizing comes from the PhysioNet 2012 campaign of 2026-11-17 on Apollo, which
# runs the same circuit (n=2^15, degree 7 and degree 3, 5 test batches, 16
# workers): pilot PSS peak 46.6 GB -> --mem 59G; replicas took 34 min-1h02.
# M1 adds the reference training plus 8 small trainings (local test: ~3 min
# in total). --time 3 h keeps ~2.5x headroom: a job killed at its limit loses
# its work and the limit cannot be raised afterwards.
#SBATCH --job-name=hemed_m1r
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time=03:00:00
#SBATCH --output=hemed_m1r_%j.out
#SBATCH --error=hemed_m1r_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module load python/3.11.9-quwmrvs
set -u
# Pin to exactly the allocated CPUs; refuse to run otherwise (see the file).
source slurm/_resource_lock.sh
source .venv/bin/activate
source slurm/_dataset.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HEMED_PLATFORM="cenapad-apollo-cpuq"
export PYTHONUNBUFFERED=1

: "${REPLICA_INDEX:?set REPLICA_INDEX (submit through slurm/submit_jbhi.sh)}"
/usr/bin/time -v python -m src.experiments.run_m1 \
    --data "${DATA_FILE}" \
    --replica-index "${REPLICA_INDEX}" \
    --workers "${WORKERS}" \
    --runs-dir runs_m1 \
    --state-dir m1_state
