#!/bin/bash
# Evidence run: one job per replica (seed 42+i), either as an array task or
# as an individual job with REPLICA_INDEX set (submit_campaign.sh default). Each task trains its
# replica on CPU, then measures plaintext, HE degree 7 and HE degree 3 on the
# SAME node, so the HEPI latency pairing is same-hardware.
# Re-submitting is safe: finished replicas are skipped, and interrupted ones
# never leave partial directories in runs/.
# Submit through slurm/submit_campaign.sh: it overrides --cpus-per-task, --mem
# and --time with values measured by the pilot. The values below are only
# fallbacks for a manual sbatch.
#SBATCH --job-name=hemed_rep
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=hemed_rep_%j.out
#SBATCH --error=hemed_rep_%j.err
# For the final latency numbers, uncomment to keep other jobs off the node
# (CENAPAD asks to use this sparingly):
##SBATCH --exclusive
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

N_RUNS="${N_RUNS:-10}"
# WORKERS was forced to the allocated CPU count by _resource_lock.sh.

/usr/bin/time -v python -m src.experiments.run_replications \
    --step all \
    --data "${DATA_FILE}" \
    --n-runs "${N_RUNS}" \
    --replica-index "${REPLICA_INDEX:-${SLURM_ARRAY_TASK_ID}}" \
    --device cpu \
    --workers "${WORKERS}" \
    --runs-dir runs \
    --state-dir replication_state
