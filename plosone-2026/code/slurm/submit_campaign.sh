#!/bin/bash
# Stage 2: evidence campaign, sized from the pilot so the jobs request only what
# they use (CENAPAD policy). Checks, from the pilot's own measurements:
#   - memory peak (PSS of all job processes) -> --mem = peak x 1.25
#     (refuses if the pilot used > 85% of its allocation)
#   - wall time    -> --time  = pilot-based estimate for all test batches x 1.9 (TIME_FACTOR)
#   - CPU efficiency (CPU time / wall / CPUs) must be >= 50%, else refuses
#   - worker count -> reused from the pilot, so memory per job stays as measured
# Then submits the replica array and the aggregation job (afterok).
#
#   bash slurm/submit_campaign.sh
#   EXCLUSIVE=1 bash slurm/submit_campaign.sh   # final latency numbers only; use sparingly
#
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
EXCLUSIVE="${EXCLUSIVE:-0}"

if ! compgen -G "pilot_runs/*/manifest.json" > /dev/null; then
    echo "No pilot results in pilot_runs/. Run bash slurm/submit_check.sh and wait for the pilot." >&2
    exit 2
fi
PILOT_ERR=$(ls -t hemed_pilot_*.err 2>/dev/null | head -n 1 || true)
if [[ -z "${PILOT_ERR}" ]]; then
    echo "Pilot log hemed_pilot_*.err not found; it is needed for the CPU-efficiency check." >&2
    exit 2
fi

SIZING=$(.venv/bin/python - "${PILOT_ERR}" <<'EOF'
import glob, json, math, os, re, sys

def fail(message, code):
    print(message, file=sys.stderr)
    sys.exit(code)

manifests = [json.load(open(p)) for p in glob.glob("pilot_runs/*/manifest.json")]
# PSS summed over the whole process tree: the job cgroup value is meaningless on
# Apollo, which does not confine jobs.
peak = max((m.get("memory") or {}).get("process_tree_pss_peak_bytes") or 0 for m in manifests)
limit = min((m.get("host") or {}).get("memory_limit_bytes") or 2 ** 62 for m in manifests)
cpus = min((m.get("host") or {}).get("cpus_available") or 0 for m in manifests)
workers = max(m.get("workers") or 0 for m in manifests)
if not peak or not cpus or not workers:
    fail("Pilot manifests lack memory/CPU/worker data; inspect pilot_runs/ manually.", 3)

he_batch_s = 0.0
for run in glob.glob("pilot_runs/*"):
    metrics = json.load(open(f"{run}/metrics.json"))
    if metrics.get("is_he"):
        lines = [json.loads(l) for l in open(f"{run}/latency.jsonl") if l.strip()]
        he_batch_s += sum(l["latency_ms"] for l in lines) / len(lines) / 1000

err = open(sys.argv[1], errors="replace").read()
pct = re.search(r"Percent of CPU this job got:\s*(\d+)%", err)
wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([\d:.]+)", err)
if not pct or not wall:
    fail(f"{sys.argv[1]} has no /usr/bin/time report; did the pilot finish?", 3)
parts = [float(x) for x in wall.group(1).split(":")]
pilot_wall_s = sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
efficiency = int(pct.group(1)) / (100 * cpus)

print(f"pilot: {cpus} CPUs, {workers} workers, peak {peak/1e9:.1f} of {limit/1e9:.1f} GB, "
      f"CPU efficiency {100*efficiency:.0f}%, wall {pilot_wall_s/60:.0f} min, "
      f"HE batch (deg7+deg3) {he_batch_s/60:.1f} min", file=sys.stderr)
if peak > 0.85 * limit:
    fail("Pilot memory peak above 85% of its allocation: raise --mem in slurm/pilot.sbatch "
         "or lower workers, and rerun the pilot.", 4)
if efficiency < 0.50:
    fail("Pilot CPU efficiency below the 50% CENAPAD minimum. Lower --cpus-per-task in "
         "slurm/pilot.sbatch (e.g. 12, lowering --mem to match) and rerun the pilot before the campaign.", 4)

mem_gb = max(8, math.ceil(peak / 1e9 * 1.25))
# Test batches of the active cohort (80/20 split: ceil(0.2 n) test records):
# 9 for the synthetic cohort, 5 for PhysioNet 2012. The pilot ran 1 of them.
with open(os.environ["DATA_FILE"]) as stream:
    n_rows = sum(1 for _ in stream) - 1
n_batches = math.ceil(math.ceil(0.2 * n_rows) / 512)
replica_s = pilot_wall_s + (n_batches - 1) * he_batch_s
# Slack factor 1.9: the pilot timed a single batch of each kind, batch latency
# varied 11-28% (SD) in earlier runs, and nodes are shared. A job that hits its
# limit is killed and must be redone, which costs more than reserved headroom
# (the scheduler frees the node as soon as the job ends).
time_min = max(60, math.ceil(replica_s * float(os.environ.get("TIME_FACTOR", "1.9")) / 60))
print(f"{mem_gb} {time_min} {workers} {cpus}")
EOF
)
read -r MEM_GB TIME_MIN WORKERS CPUS <<< "${SIZING}"
TIME_SLURM=$(printf '%d:%02d:00' $((TIME_MIN / 60)) $((TIME_MIN % 60)))

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY RUN (nothing submitted): ${N_RUNS} replica jobs, 2 at a time, each"
    echo "  --partition=cpuq --cpus-per-task=${CPUS} --mem=${MEM_GB}G --time=${TIME_SLURM}"
    echo "  workers forced to ${CPUS} by the resource lock; exclusive=${EXCLUSIVE}"
    echo "  + 1 aggregation job (1 CPU, 2G, 10 min) after all replicas succeed"
    exit 0
fi

EXTRA=()
if [[ "${EXCLUSIVE}" == "1" ]]; then
    EXTRA+=(--exclusive)
fi

echo "sizing per replica: ${CPUS} CPUs, ${MEM_GB}G, ${TIME_SLURM}, ${WORKERS} workers"
# Default: individual jobs in two dependency chains (at most 2 replicas at a
# time). On Apollo, array jobs stay pending with Reason=InvalidAccount while
# plain jobs run; SUBMIT_MODE=array keeps the array form for other clusters.
SUBMIT_MODE="${SUBMIT_MODE:-chain}"
COMMON=(--parsable --cpus-per-task="${CPUS}" --mem="${MEM_GB}G" --time="${TIME_SLURM}")
if [[ "${SUBMIT_MODE}" == "array" ]]; then
    ARRAY_ID=$(N_RUNS="${N_RUNS}" WORKERS="${WORKERS}" \
        sbatch "${COMMON[@]}" --array=0-$((N_RUNS - 1))%2 \
            --output=hemed_rep_%A_%a.out --error=hemed_rep_%A_%a.err \
            ${EXTRA[@]+"${EXTRA[@]}"} slurm/replicas.sbatch | cut -d';' -f1)
    DEPEND="afterok:${ARRAY_ID}"
    echo "replicas array : ${ARRAY_ID}  (${N_RUNS} tasks, 2 at a time, exclusive=${EXCLUSIVE})"
else
    LANE_LAST=("" "")
    IDS=()
    for (( i = 0; i < N_RUNS; i++ )); do
        lane=$(( i % 2 ))
        DEP=()
        [[ -n "${LANE_LAST[lane]}" ]] && DEP=(--dependency=afterany:"${LANE_LAST[lane]}")
        id=$(N_RUNS="${N_RUNS}" WORKERS="${WORKERS}" REPLICA_INDEX="${i}" \
            sbatch "${COMMON[@]}" --job-name="hemed_rep${i}" \
                --output="hemed_rep${i}_%j.out" --error="hemed_rep${i}_%j.err" \
                ${DEP[@]+"${DEP[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} slurm/replicas.sbatch | cut -d';' -f1)
        LANE_LAST[lane]="${id}"
        IDS+=("${id}")
    done
    DEPEND="afterok:$(IFS=:; echo "${IDS[*]}")"
    echo "replica jobs   : ${IDS[*]}  (2 chains, at most 2 running, exclusive=${EXCLUSIVE})"
fi
AGG_ID=$(sbatch --parsable --dependency="${DEPEND}" slurm/aggregate.sbatch | cut -d';' -f1)
echo "aggregate job  : ${AGG_ID}  (runs after every replica succeeds -> results_table.csv)"
echo
echo "Follow with:  bash slurm/status.sh"
echo "When done, copy runs/, results_table.csv and hemed_*.out/.err to your machine (no backups on CENAPAD)."
