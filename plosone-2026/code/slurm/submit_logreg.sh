#!/bin/bash
# Submit the encrypted logistic-regression baseline (slurm/he_logreg.sbatch).
# Run on the apollo headnode, from the repository root or anywhere inside it:
#
#   bash slurm/submit_logreg.sh
#
# Same CENAPAD-UFC gate as the campaign: confirms project scope (rule 4),
# refuses inside a job, and refuses while other Article 14 jobs are active.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/_rules.sh
ensure_not_on_compute_node
confirm_project_scope
ensure_no_active_hemed_jobs

[[ -f data/cohort.csv ]] || { echo "data/cohort.csv not found" >&2; exit 2; }
[[ -f src/he_logreg.py ]] || { echo "src/he_logreg.py not found; copy the updated bundle first" >&2; exit 2; }
[[ -d .venv ]] || { echo ".venv not found; run slurm/setup_env.sbatch first" >&2; exit 2; }

sbatch slurm/he_logreg.sbatch
echo "Follow with: squeue -u \$USER ; results in logreg_he/he_logreg.json"
