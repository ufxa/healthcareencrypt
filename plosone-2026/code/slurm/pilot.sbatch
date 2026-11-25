#!/bin/bash
# Sizing run: trains replica 0 and runs the FULL n=2^15 network (degree 7 and
# degree 3) on one 512-record batch. Not evidence. Use its manifests to size
# replicas.sbatch: memory.process_tree_pss_peak_bytes and latency.jsonl.
#SBATCH --job-name=hemed_pilot
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=hemed_pilot_%j.out
#SBATCH --error=hemed_pilot_%j.err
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
# HE parallelism is process-based; keep every process single-threaded so
# workers never oversubscribe the reserved cores.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HEMED_PLATFORM="cenapad-apollo-cpuq"
export PYTHONUNBUFFERED=1  # progress lines reach the .out file immediately

# WORKERS is forced to the allocated CPU count by _resource_lock.sh.
/usr/bin/time -v python -m src.experiments.run_replications \
    --pilot --step all --device cpu --workers "${WORKERS}" \
    --data "${DATA_FILE}"
