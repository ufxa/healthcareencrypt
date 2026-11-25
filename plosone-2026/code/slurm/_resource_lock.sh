#!/bin/bash
# Resource lock, sourced by every job script right after loading modules.
#
# CENAPAD-UFC Apollo does not confine jobs: a process can see and use the whole
# node (256 CPUs, 540 GB) no matter what --cpus-per-task/--mem requested. On
# 2026-10-21 that let a 16-CPU job run ~106 processes on a shared node. This
# lock makes over-use impossible at the OS level:
#   1. the job (and every process it starts) is pinned to exactly the number of
#      CPUs Slurm allocated, preferring the CPU IDs Slurm reports for the job;
#   2. the job refuses to start if the pin cannot be verified;
#   3. the HE worker count is forced to the allocated CPU count.
# Memory is enforced at run time by the MemoryGuard in run_replications.py,
# which stops the job at 90% of --mem (the kernel cannot be asked to do it
# here without a job cgroup).

lock_fail() {
    echo "RESOURCE LOCK: $*; refusing to run." >&2
    exit 90
}

[[ -n "${SLURM_JOB_ID:-}" ]] || lock_fail "not inside a Slurm job"
[[ "${SLURM_CPUS_PER_TASK:-}" =~ ^[0-9]+$ ]] || lock_fail "--cpus-per-task is not set"
[[ "${SLURM_MEM_PER_NODE:-}" =~ ^[0-9]+$ ]] || lock_fail "--mem is not set"
command -v taskset >/dev/null || lock_fail "taskset is not available"

ALLOC_CPUS="${SLURM_CPUS_PER_TASK}"

# Expand a CPU list such as "0-3,128-131" into one id per line.
expand_cpu_list() {
    local part
    for part in ${1//,/ }; do
        if [[ "${part}" == *-* ]]; then
            seq "${part%-*}" "${part#*-}"
        else
            echo "${part}"
        fi
    done
}

# CPUs this process may currently use (the whole node on Apollo).
CURRENT=$(taskset -cp $$ | awk -F': ' '{print $2}') || lock_fail "cannot read CPU affinity"
mapfile -t AVAILABLE < <(expand_cpu_list "${CURRENT}")

# Prefer the CPU IDs Slurm assigned to this job on this node, if it reports them
# and they are all usable; otherwise take the first N available CPUs. Either way
# the job ends up on exactly ALLOC_CPUS CPUs.
SLURM_IDS=$(scontrol show job -d "${SLURM_JOB_ID}" 2>/dev/null \
    | grep -oE "CPU_IDs=[0-9,-]+" | head -n 1 | cut -d= -f2 || true)
CHOSEN=()
if [[ -n "${SLURM_IDS}" ]]; then
    mapfile -t CHOSEN < <(expand_cpu_list "${SLURM_IDS}" | head -n "${ALLOC_CPUS}")
fi
if [[ ${#CHOSEN[@]} -ne ${ALLOC_CPUS} ]]; then
    CHOSEN=("${AVAILABLE[@]:0:${ALLOC_CPUS}}")
fi
[[ ${#CHOSEN[@]} -eq ${ALLOC_CPUS} ]] || lock_fail "could not choose ${ALLOC_CPUS} CPUs"

PIN=$(IFS=,; echo "${CHOSEN[*]}")
taskset -cp "${PIN}" $$ >/dev/null || lock_fail "taskset could not pin to ${PIN}"

# Verify: what the shell (and therefore every child) may now use.
PINNED=$(nproc)
[[ "${PINNED}" -eq "${ALLOC_CPUS}" ]] || lock_fail "pinned to ${PINNED} CPUs, expected ${ALLOC_CPUS}"

export HEMED_LOCKED_CPUS="${PIN}"
export WORKERS="${ALLOC_CPUS}"   # never more HE workers than allocated CPUs
echo "RESOURCE LOCK: job ${SLURM_JOB_ID} pinned to ${PINNED} CPUs (${PIN}); memory limit $((SLURM_MEM_PER_NODE / 1024)) GB enforced by MemoryGuard"
