#!/bin/bash
# Submit the M2 job (slurm/m2_apollo.sbatch). Run on the apollo headnode inside
# ~/artigo14_jbhi (where runs_m1/ from the M1 campaign lives), after unpacking
# hemed_apollo_m2.tar.gz there.
#   DRY_RUN=1 bash slurm/submit_m2.sh
#   bash slurm/submit_m2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/_rules.sh
ensure_not_on_compute_node
confirm_project_scope
ensure_no_active_hemed_jobs
[[ -d .venv ]] || { echo ".venv not found: ln -s ~/artigo14/.venv .venv" >&2; exit 2; }
n=$(grep -l '"aat7_cleartext"' runs_m1/*/metrics.json 2>/dev/null | wc -l)
[[ "${n}" -eq 10 ]] || { echo "runs_m1/ must hold the 10 aat7 checkpoints (found ${n})" >&2; exit 2; }
sha256sum -c data/SHA256SUMS_m2 --quiet || { echo "bundle files do not match data/SHA256SUMS_m2" >&2; exit 2; }
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY RUN: 1 x m2_apollo.sbatch (cpuq, 16 CPUs, 59G, 3:00:00); runs_m1 checkpoints: ${n}"
    exit 0
fi
id=$(sbatch --parsable slurm/m2_apollo.sbatch | cut -d';' -f1)
echo "M2 job: ${id}   follow with: squeue -u \$USER ; results in m2_results/"
