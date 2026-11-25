#!/bin/bash
# Progress overview: queue, finished replicas, recent errors.
cd "$(dirname "$0")/.."

echo "== queue"
squeue -u "${USER}" -o "%.18i %.12j %.8T %.10M %.10l %.6C %.8m %R" 2>/dev/null || echo "(squeue unavailable)"

echo
echo "== replicas finished"
done_count=$(ls replication_state/*/inference_done.json 2>/dev/null | wc -l)
echo "${done_count} of ${N_RUNS:-10}"
ls -d replication_state/*/staging 2>/dev/null | sed 's/^/in progress or interrupted: /'

echo
echo "== pilot / smoke results"
for dir in smoke_runs pilot_runs; do
    [[ -d "${dir}" ]] && echo "${dir}: $(ls "${dir}" | wc -l) executions"
done

echo
echo "== last errors in job logs"
grep -l -i -E "error|traceback|oom|killed" hemed_*.err 2>/dev/null | tail -n 5 | while read -r f; do
    echo "--- ${f}"
    grep -i -E "error|traceback|oom|killed" "${f}" | tail -n 3
done

[[ -f results_table.csv ]] && { echo; echo "== results_table.csv"; cat results_table.csv; }
