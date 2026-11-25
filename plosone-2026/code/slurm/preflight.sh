#!/bin/bash
# Read-only preflight on the apollo headnode. Simple commands only (CENAPAD-UFC
# guide): no installs, no Python workloads, no processing. Run from the project root:
#   bash slurm/preflight.sh
cd "$(dirname "$0")/.."
PYTHON_MODULE="python/3.11.9-quwmrvs"
status=0
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh

echo "== host"
hostname
[[ -n "${SLURM_JOB_ID:-}" ]] && { echo "Run this on the headnode, not inside a job." >&2; exit 2; }

echo "== cpuq partition"
sinfo -p cpuq -o "%P %a %l %D %c %m %t" || status=1

echo "== cpuq node topology (SMT check)"
NODE=$(sinfo -p cpuq -h -N -o "%N" | head -n 1)
if [[ -n "${NODE}" ]]; then
    scontrol show node "${NODE}" | grep -oE "(CPUTot|Sockets|CoresPerSocket|ThreadsPerCore|RealMemory)=[^ ]+" | tr '\n' ' '
    echo
    TPC=$(scontrol show node "${NODE}" | grep -oE "ThreadsPerCore=[0-9]+" | cut -d= -f2)
    if [[ "${TPC}" -gt 1 ]]; then
        echo "SMT is ON (${TPC} threads/core): Slurm CPUs are hardware threads."
        echo "Scripts run one HE worker per allocated thread (no idle reserved CPUs);"
        echo "manifests record physical_cores_available for the paper's hardware table."
    fi
else
    echo "No cpuq node listed." >&2; status=1
fi

echo "== python module"
if module avail "${PYTHON_MODULE}" 2>&1 | grep -q "${PYTHON_MODULE}"; then
    echo "${PYTHON_MODULE}: available"
else
    echo "${PYTHON_MODULE}: NOT found. Python modules available:" >&2
    module avail python 2>&1 | grep -i python >&2
    status=1
fi

echo "== project files"
source slurm/_dataset.sh
echo "input cohort: ${DATA_FILE}"
for f in "${DATA_FILE}" requirements-hpc.txt src/experiments/run_replications.py slurm/setup_env.sbatch; do
    [[ -f "${f}" ]] && echo "ok  ${f}" || { echo "MISSING ${f}" >&2; status=1; }
done
[[ -d .venv ]] && echo ".venv already exists (setup job will be skipped)"

echo "== disk"
df -h "${HOME}" . | awk 'NR==1 || !seen[$0]++'

echo "== my jobs"
squeue -u "${USER}"

echo
[[ ${status} -eq 0 ]] && echo "PREFLIGHT OK: next step is  bash slurm/submit_check.sh" \
                      || echo "PREFLIGHT FOUND PROBLEMS (see above); do not submit yet." >&2
exit ${status}
