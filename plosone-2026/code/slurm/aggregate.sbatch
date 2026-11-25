#!/bin/bash
# Builds results_table.csv (mean and 95% CI per method, paired HEPI) from runs/.
# Submit with --dependency=afterok:<replicas array job id>.
#SBATCH --job-name=hemed_agg
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=hemed_agg_%j.out
#SBATCH --error=hemed_agg_%j.err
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

python -m src.evaluation.aggregate_real_runs --runs-dir runs --output results_table.csv
