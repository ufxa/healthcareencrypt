"""P2 (JBHI): DP-SGD baseline on the active cohort with a traceable manifest.

Ten seeds (42..51), same split, architecture and threshold rule as the
campaign; (epsilon=1, delta=1e-5) via Opacus. Writes one JSON with per-seed
metrics, test predictions, host, package versions and the cohort's SHA-256.
"""

import argparse
import json
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from src.datagen.preprocessing import load_and_preprocess
from src.experiments import run_replications as rr


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--out", default="extras/dpsgd.json")
    args = parser.parse_args()

    slurm_cpus = rr._slurm_cpus()
    if slurm_cpus and rr._affinity_cpus() > slurm_cpus:
        raise RuntimeError("process is not pinned to its Slurm allocation")
    from src.train_dpsgd import train_one_run_dp  # imports opacus

    torch.set_num_threads(rr._cpus_available())
    X_tr, X_te, y_tr, y_te, _ = load_and_preprocess(args.data, seed=rr.SPLIT_SEED)
    device = torch.device("cpu")
    runs = []
    started = time.time()
    for run in range(args.runs):
        seed = 42 + run
        m = train_one_run_dp(X_tr, y_tr, X_te, y_te, device, seed, epsilon=args.epsilon,
                             return_predictions=True)
        m["seed"] = seed
        runs.append(m)
        print(f"seed {seed}: AUROC={m['auroc']:.4f} eps={m['epsilon_actual']:.3f} "
              f"train={m['train_time_s']:.0f}s", flush=True)

    aurocs = [m["auroc"] for m in runs]
    versions = rr._package_versions()
    try:
        versions["opacus"] = metadata.version("opacus")
    except metadata.PackageNotFoundError:
        versions["opacus"] = None
    host = rr._host_info()
    host["versions"] = versions
    result = {
        "method": "dpsgd", "n_runs": args.runs, "epsilon_target": args.epsilon, "delta": 1e-5,
        "auroc_mean": float(np.mean(aurocs)), "auroc_sd": float(np.std(aurocs, ddof=1)),
        "epsilon_actual_mean": float(np.mean([m["epsilon_actual"] for m in runs])),
        "dataset": {"data_path": args.data, "data_sha256": rr._file_sha256(args.data)},
        "split_seed": rr.SPLIT_SEED,
        "test_labels": np.asarray(y_te).astype(int).tolist(),
        "runs": runs, "host": host, "job": rr._job_info(),
        "wall_s": time.time() - started,
        "note": "AUROC, accuracy and epsilon are hardware-independent; train time is not.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(f"DP-SGD AUROC {result['auroc_mean']:.4f} +/- {result['auroc_sd']:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
