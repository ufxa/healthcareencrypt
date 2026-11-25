#!/bin/bash
# JBHI revision: submits EVERYTHING in one go (run on the apollo headnode,
# inside the unpacked JBHI bundle):
#
#   bash slurm/submit_jbhi.sh            # asks the CENAPAD-UFC rule-4 question
#   DRY_RUN=1 bash slurm/submit_jbhi.sh  # shows what would be submitted
#
#   - 10 M1 replica jobs (slurm/m1_replica.sbatch), two chains, at most 2 at a
#     time, 16 CPUs / 59G / 3 h each (sizing: PhysioNet campaign 2026-11-17);
#   - P1 encrypted logistic regression (1 CPU / 2G / 1 h);
#   - P2 DP-SGD, 10 seeds (4 CPUs / 8G / 1 h);
#   - the summary (1 CPU / 2G / 15 min) after all of them end.
# Re-running after a failure is safe: finished replicas are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/_rules.sh
ensure_not_on_compute_node
confirm_project_scope
ensure_no_active_hemed_jobs

N_RUNS="${N_RUNS:-10}"
source slurm/_dataset.sh
echo "input cohort: ${DATA_FILE}"
[[ -d .venv ]] || { echo ".venv not found: ln -s ~/artigo14/.venv .venv" >&2; exit 2; }
[[ -f src/experiments/run_m1.py ]] || { echo "src/experiments/run_m1.py missing: copy the JBHI bundle" >&2; exit 2; }
compgen -G "wheels_extra/opacus-*.whl" > /dev/null || { echo "wheels_extra/opacus-*.whl missing" >&2; exit 2; }
if ! sha256sum -c data/SHA256SUMS_jbhi --quiet; then
    echo "bundle files do not match data/SHA256SUMS_jbhi; copy the bundle again" >&2
    exit 2
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY RUN (nothing submitted):"
    echo "  ${N_RUNS} x m1_replica.sbatch (cpuq, 16 CPUs, 59G, 3:00:00), 2 chains"
    echo "  1 x m1_logreg.sbatch (1 CPU, 2G, 1:00:00)"
    echo "  1 x m1_dpsgd.sbatch  (4 CPUs, 8G, 1:00:00)"
    echo "  1 x m1_summary.sbatch (1 CPU, 2G, 0:15:00) after all of them"
    exit 0
fi

LANE_LAST=("" "")
IDS=()
for (( i = 0; i < N_RUNS; i++ )); do
    lane=$(( i % 2 ))
    DEP=()
    [[ -n "${LANE_LAST[lane]}" ]] && DEP=(--dependency=afterany:"${LANE_LAST[lane]}")
    id=$(REPLICA_INDEX="${i}" sbatch --parsable --job-name="hemed_m1r${i}" \
            --output="hemed_m1r${i}_%j.out" --error="hemed_m1r${i}_%j.err" \
            ${DEP[@]+"${DEP[@]}"} slurm/m1_replica.sbatch | cut -d';' -f1)
    LANE_LAST[lane]="${id}"
    IDS+=("${id}")
done
# P1/P2 are submitted only if their result is not there yet (safe re-runs).
EXTRA_IDS=()
LOGREG_ID="already done (extras/he_logreg.json)"
DPSGD_ID="already done (extras/dpsgd.json)"
if [[ ! -f extras/he_logreg.json ]]; then
    LOGREG_ID=$(sbatch --parsable slurm/m1_logreg.sbatch | cut -d';' -f1)
    EXTRA_IDS+=("${LOGREG_ID}")
fi
if [[ ! -f extras/dpsgd.json ]]; then
    DPSGD_ID=$(sbatch --parsable slurm/m1_dpsgd.sbatch | cut -d';' -f1)
    EXTRA_IDS+=("${DPSGD_ID}")
fi
ALL="$(IFS=:; echo "${IDS[*]} ${EXTRA_IDS[*]+${EXTRA_IDS[*]}}" | tr ' ' ':' | sed 's/:*$//')"
SUM_ID=$(sbatch --parsable --dependency="afterany:${ALL}" slurm/m1_summary.sbatch | cut -d';' -f1)

echo "M1 replicas : ${IDS[*]}  (2 chains, at most 2 running)"
echo "P1 logreg   : ${LOGREG_ID}"
echo "P2 DP-SGD   : ${DPSGD_ID}"
echo "summary     : ${SUM_ID}  (after all the jobs above -> m1_summary.json)"
echo
echo "Follow with:  squeue -u \$USER"
echo "When done, copy runs_m1/ m1_state/*/manifest.json extras/ m1_summary.* hemed_m1*.out/.err to your machine."
