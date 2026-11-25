"""Robustness analyses for H3 and the secondary contrasts (suggested by the stage-03 audit).

Inputs: runs_m1/*/predictions.csv (10 seeds x methods, same fixed test set).
Contrast per seed: AUROC(a) - AUROC(b); target: mean over seeds.

1. Exact sign-flip permutation test over the 10 per-seed differences (2^10 sign
   patterns; assumes symmetry/exchangeability of the differences):
   - two-sided p for H0: mean difference = 0;
   - one-sided p for the H3 margin, H0: mean difference <= -0.003 (differences
     shifted by +0.003; small p supports "loss smaller than 0.003").
2. Paired patient bootstrap: resample the test patients with replacement, keeping
   every seed's predictions together; CI of the seed-mean difference. Captures
   test-sample uncertainty for these fixed trained models.
3. Two-level bootstrap: resample seeds, then patients, each draw; a wider CI that
   mixes training-seed and test-sample variability. Neither bootstrap re-trains,
   so none of them covers a new cohort or centre (external validation would).

Only H3 (he_aat7 - plaintext) is confirmatory; the rest are exploratory.

    python3 scripts/robustez_h3.py [--runs-dir ...] [--out ...] [--n-boot 2000]
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

RUNS = Path("data/results/cluster_raw/jbhi_m1_2026-11/runs_m1")
OUT = Path("data/results/m1_jbhi/robustez")
MARGIN = -0.003
CONTRASTS = (
    ("he_aat7", "plaintext", "confirmatory (H3)"),
    ("he_aat7", "relu_swap_poly7_cleartext", "exploratory: recovered by M1, deg 7"),
    ("relu_swap_poly7_cleartext", "plaintext", "exploratory: post-training swap, deg 7"),
    ("he_aat3", "plaintext", "exploratory: M1 deg 3"),
    ("he_aat3", "relu_swap_poly3_cleartext", "exploratory: recovered by M1, deg 3"),
)


def load(runs_dir):
    probs, labels = {}, None
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text())
        rows = np.genfromtxt(path.parent / "predictions.csv", delimiter=",", names=True)
        order = np.argsort(rows["test_index"])
        y = rows["label"][order].astype(int)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise SystemExit("test labels differ between runs")
        probs.setdefault(m["method"], {})[m["replica_id"]] = rows["probability"][order]
    seeds = sorted(next(iter(probs.values())))
    return {k: np.vstack([v[s] for s in seeds]) for k, v in probs.items()}, labels, seeds


def sign_flip(diffs, shift=0.0):
    d = np.asarray(diffs) + shift
    observed = d.mean()
    means = np.array([(d * np.array(signs)).mean()
                      for signs in itertools.product((1, -1), repeat=len(d))])
    two_sided = float(np.mean(np.abs(means) >= abs(observed) - 1e-15))
    upper = float(np.mean(means >= observed - 1e-15))  # one-sided, H1: mean > 0
    return two_sided, upper


def auc_rows(P, y, idx):
    return np.array([roc_auc_score(y[idx], p[idx]) for p in P])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    probs, y, seeds = load(args.runs_dir)
    n, k = len(y), len(seeds)
    rng = np.random.default_rng(20261123)
    # Stratified resampling keeps the number of deaths fixed (AUROC needs both classes).
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
             for _ in range(args.n_boot)]
    seed_draws = [rng.integers(0, k, k) for _ in range(args.n_boot)]
    full = np.arange(n)

    results = []
    for a, b, role in CONTRASTS:
        per_seed = auc_rows(probs[a], y, full) - auc_rows(probs[b], y, full)
        p0, _ = sign_flip(per_seed)
        _, p_margin = sign_flip(per_seed, shift=-MARGIN)
        patient, twolevel = [], []
        for idx, s in zip(boots, seed_draws):
            d = auc_rows(probs[a], y, idx) - auc_rows(probs[b], y, idx)
            patient.append(d.mean())
            twolevel.append(d[s].mean())
        patient, twolevel = np.array(patient), np.array(twolevel)
        row = {
            "contrast": f"{a} - {b}", "role": role, "n_seeds": k, "n_patients": n,
            "mean_diff": float(per_seed.mean()),
            "signflip_p_two_sided_vs_0": p0,
            "signflip_p_one_sided_vs_margin": p_margin if a == "he_aat7" and b == "plaintext" else None,
            "patient_boot_ci95": [float(np.percentile(patient, 2.5)), float(np.percentile(patient, 97.5))],
            "patient_boot_share_below_margin": float(np.mean(patient < MARGIN)),
            "twolevel_boot_ci95": [float(np.percentile(twolevel, 2.5)), float(np.percentile(twolevel, 97.5))],
            "twolevel_boot_share_below_margin": float(np.mean(twolevel < MARGIN)),
            "per_seed": [float(v) for v in per_seed],
        }
        results.append(row)
        print(f"{row['contrast']:48s} {row['mean_diff']:+.4f}  signflip p={p0:.3f}"
              f"  patient CI [{row['patient_boot_ci95'][0]:+.4f}, {row['patient_boot_ci95'][1]:+.4f}]"
              f"  two-level CI [{row['twolevel_boot_ci95'][0]:+.4f}, {row['twolevel_boot_ci95'][1]:+.4f}]",
              flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"margin": MARGIN, "n_boot": args.n_boot, "rng_seed": 20261123,
               "stratified_patient_resampling": True, "seeds": seeds, "contrasts": results}
    (args.out / "robustez_h3.json").write_text(json.dumps(summary, indent=1))
    with open(args.out / "robustez_h3.csv", "w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["contrast", "role", "mean_diff", "signflip_p_vs_0", "signflip_p_vs_margin",
                    "patient_ci_low", "patient_ci_high", "twolevel_ci_low", "twolevel_ci_high"])
        for r in results:
            w.writerow([r["contrast"], r["role"], f"{r['mean_diff']:.5f}",
                        f"{r['signflip_p_two_sided_vs_0']:.4f}",
                        "" if r["signflip_p_one_sided_vs_margin"] is None else f"{r['signflip_p_one_sided_vs_margin']:.4f}",
                        *(f"{v:.5f}" for v in r["patient_boot_ci95"] + r["twolevel_boot_ci95"])])


if __name__ == "__main__":
    main()
