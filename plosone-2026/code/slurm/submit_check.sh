#!/bin/bash
# Stage 1, run on the apollo headnode (only sbatch calls: simple commands).
# Chains: environment setup job (if .venv is missing) -> smoke -> pilot,
# each starting only if the previous one succeeded.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/_rules.sh
ensure_not_on_compute_node
confirm_project_scope
ensure_no_active_hemed_jobs

source slurm/_dataset.sh
echo "input cohort: ${DATA_FILE}"

DEPENDENCY=()
if [[ ! -x .venv/bin/python ]]; then
    SETUP_ID=$(sbatch --parsable slurm/setup_env.sbatch | cut -d';' -f1)
    DEPENDENCY=(--dependency=afterok:"${SETUP_ID}")
    echo "setup job : ${SETUP_ID}  (builds .venv inside a job; logs: hemed_setup_${SETUP_ID}.out/.err)"
fi

SMOKE_ID=$(sbatch --parsable ${DEPENDENCY[@]+"${DEPENDENCY[@]}"} slurm/smoke.sbatch | cut -d';' -f1)
PILOT_ID=$(sbatch --parsable --dependency=afterok:"${SMOKE_ID}" slurm/pilot.sbatch | cut -d';' -f1)

echo "smoke job : ${SMOKE_ID}  (unit tests + environment check; logs: hemed_smoke_${SMOKE_ID}.out/.err)"
echo "pilot job : ${PILOT_ID}  (starts after smoke succeeds; logs: hemed_pilot_${PILOT_ID}.out/.err)"
echo
echo "Follow with:  bash slurm/status.sh"
echo "When the pilot finishes:  bash slurm/submit_campaign.sh"
