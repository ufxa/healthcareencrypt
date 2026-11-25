#!/bin/bash
# Summary of the M1 campaign and the P1/P2 extras -> m1_summary.json/.csv.
# Runs after every other JBHI job ended (afterany), so a partial summary is
# produced even if a job failed.
#SBATCH --job-name=hemed_m1_sum
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=hemed_m1_sum_%j.out
#SBATCH --error=hemed_m1_sum_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module load python/3.11.9-quwmrvs
set -u
source slurm/_resource_lock.sh
source .venv/bin/activate

python -m src.evaluation.summarize_m1 --runs-dir runs_m1 --extras-dir extras --out m1_summary.json
