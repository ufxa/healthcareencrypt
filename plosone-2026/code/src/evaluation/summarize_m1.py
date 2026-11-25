"""Summarize the M1 campaign (runs_m1/) and the P1/P2 extras into one table.

Paired statistics use only replicas that have every method involved; the
test split is the same for all of them (split seed 42). H3 threshold from the
blueprint: the paired 95% CI of AUROC(he_aat7) - AUROC(plaintext) is compared
with -0.003. This script reports numbers and the rule's flags; it decides
nothing about the paper.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

H3_THRESHOLD = -0.003
PAIRS = (
    ("he_aat7", "plaintext", "H3: encrypted approximation-aware deg 7 vs plaintext ReLU"),
    ("he_aat3", "plaintext", "encrypted approximation-aware deg 3 vs plaintext ReLU"),
    ("relu_swap_poly7_cleartext", "plaintext", "post-training swap deg 7 (2026-11-17 setting)"),
    ("relu_swap_poly3_cleartext", "plaintext", "post-training swap deg 3"),
    ("he_aat7", "relu_swap_poly7_cleartext", "AUROC recovered by M1, deg 7"),
    ("he_aat3", "relu_swap_poly3_cleartext", "AUROC recovered by M1, deg 3"),
    ("he_aat7", "aat7_cleartext", "CKKS error, deg 7"),
    ("he_aat3", "aat3_cleartext", "CKKS error, deg 3"),
)


def _ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None, None
    half = float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def load_runs(runs_dir):
    by_replica = defaultdict(dict)
    datasets = set()
    for run in sorted(Path(runs_dir).glob("*/metrics.json")):
        metrics = json.loads(run.read_text())
        manifest = json.loads((run.parent / "manifest.json").read_text())
        lat = [json.loads(line)["latency_ms"] for line in
               (run.parent / "latency.jsonl").read_text().splitlines() if line.strip()]
        metrics["latency_ms_per_batch_mean"] = float(np.mean(lat))
        datasets.add((manifest.get("dataset") or {}).get("data_sha256"))
        by_replica[metrics["replica_id"]][metrics["method"]] = metrics
    return by_replica, datasets


def summarize(runs_dir, extras_dir=None):
    by_replica, datasets = load_runs(runs_dir)
    methods = sorted({m for reps in by_replica.values() for m in reps})
    per_method = {}
    for method in methods:
        rows = [reps[method] for reps in by_replica.values() if method in reps]
        mean, lo, hi = _ci([r["auroc"] for r in rows])
        per_method[method] = {
            "n": len(rows), "auroc_mean": mean, "auroc_ci95": [lo, hi],
            "accuracy_mean": float(np.mean([r.get("accuracy", np.nan) for r in rows])),
            "ece_mean": float(np.mean([r.get("ece", np.nan) for r in rows])),
            "latency_ms_per_batch_mean": float(np.mean([r["latency_ms_per_batch_mean"] for r in rows])),
            "evidence_eligible_all": all(r.get("evidence_eligible") for r in rows),
        }
    paired = []
    for a, b, label in PAIRS:
        reps = sorted(r for r, m in by_replica.items() if a in m and b in m)
        if not reps:
            continue
        diffs = [by_replica[r][a]["auroc"] - by_replica[r][b]["auroc"] for r in reps]
        mean, lo, hi = _ci(diffs)
        p = float(stats.ttest_1samp(diffs, 0.0).pvalue) if len(diffs) > 1 else None
        entry = {"a": a, "b": b, "label": label, "n": len(diffs), "diff_mean": mean,
                 "diff_ci95": [lo, hi], "paired_t_p": p, "per_replica": diffs}
        if (a, b) == ("he_aat7", "plaintext") and lo is not None:
            entry["h3"] = {"threshold": H3_THRESHOLD,
                           "ci_entirely_above_threshold": lo >= H3_THRESHOLD,
                           "refuted_ci_entirely_below_threshold": hi < H3_THRESHOLD}
        paired.append(entry)
    selections = defaultdict(lambda: defaultdict(int))
    for reps in by_replica.values():
        for degree in (7, 3):
            sel = (reps.get(f"aat{degree}_cleartext") or {}).get("selection")
            if sel:
                selections[str(degree)][f"{sel['init']}/lambda={sel['lambda']}"] += 1
    summary = {"runs_dir": str(runs_dir), "replicas": len(by_replica),
               "dataset_sha256": sorted(d for d in datasets if d),
               "per_method": per_method, "paired_auroc": paired,
               "aat_selected_configurations": {k: dict(v) for k, v in selections.items()}}
    if extras_dir:
        extras = {}
        for name in ("he_logreg.json", "dpsgd.json"):
            path = Path(extras_dir) / name
            if path.is_file():
                data = json.loads(path.read_text())
                keep = ("auroc_he", "auroc_cleartext", "max_abs_logit_error",
                        "latency_ms_per_batch_mean", "accuracy_he", "auroc_mean", "auroc_sd",
                        "epsilon_actual_mean", "evidence_eligible")
                extras[name] = {k: data[k] for k in keep if k in data}
        summary["extras"] = extras
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default="runs_m1")
    parser.add_argument("--extras-dir", default="extras")
    parser.add_argument("--out", default="m1_summary.json")
    args = parser.parse_args()
    summary = summarize(args.runs_dir, args.extras_dir)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    with open(Path(args.out).with_suffix(".csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "n", "auroc_mean", "ci_low", "ci_high", "latency_ms_per_batch"])
        for method, row in summary["per_method"].items():
            writer.writerow([method, row["n"], f"{row['auroc_mean']:.4f}",
                             *(f"{v:.4f}" if v is not None else "" for v in row["auroc_ci95"]),
                             f"{row['latency_ms_per_batch_mean']:.1f}"])
    for entry in summary["paired_auroc"]:
        lo, hi = entry["diff_ci95"]
        ci = f"[{lo:+.4f}, {hi:+.4f}]" if lo is not None else ""
        print(f"{entry['label']}: {entry['diff_mean']:+.4f} {ci} (n={entry['n']})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
