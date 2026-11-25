"""External validation on eICU-CRD Demo of the networks trained on PhysioNet 2012.

No re-training and no refitting on eICU: the 10 replicas' checkpoints from the M1
campaign (runs_m1/) and the development preprocessing (src/datagen/external.py)
are applied unchanged. Probabilities are computed in cleartext with the exact
function each circuit evaluates (ReLU network; the same weights with the degree-7
polynomial swapped in; approximation-aware networks with their polynomial). On
PhysioNet the CKKS outputs matched these functions within 2.5e-5 in probability;
encrypted inference on the external cohort is measured separately on Apollo.

Reported per method: AUROC (mean over seeds, seed CI, and paired patient
bootstrap CI of the seed-mean), paired differences vs ReLU, Brier, calibration
slope/intercept, ECE, net benefit at 10%/20% and sensitivity/specificity at risk
>= 10%, raw and after the Platt recalibration fitted on each replica's PhysioNet
validation split (transported, not refitted). Comparator: APACHE IVa predicted
hospital mortality on the stays where it is available.

    python3 scripts/external_validation_m1.py [--cohort data/processed/eicu_demo.csv]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clinical_utility as cu  # noqa: E402
from src.datagen.external import DevelopmentPreprocessor  # noqa: E402
from src.models import ClinicalMLP  # noqa: E402

RUNS = Path("data/results/cluster_raw/jbhi_m1_2026-11/runs_m1")
DEV = Path("data/processed/physionet2012.csv")
METHODS = ("plaintext", "relu_swap_poly7_cleartext", "aat7", "aat3")
LABEL = {"plaintext": "ReLU (plaintext)", "relu_swap_poly7_cleartext": "Post-training swap, deg 7",
         "aat7": "M1 deg 7", "aat3": "M1 deg 3"}
N_BOOT = 2000


def load_checkpoints(runs_dir):
    out = {}
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text())
        if m["method"] in ("plaintext", "aat7_cleartext", "aat3_cleartext"):
            out.setdefault(m["replica_id"], {})[m["method"]] = (path.parent / "checkpoint.pt",
                                                               m["train_seed"])
    if len(out) != 10 or any(len(v) != 3 for v in out.values()):
        raise SystemExit("expected 10 replicas with plaintext/aat7/aat3 checkpoints")
    return dict(sorted(out.items()))


def model(path):
    net = ClinicalMLP(in_dim=48)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def predict(nets, X):
    return {"plaintext": cu.plaintext_probs(nets["plaintext"], X),
            "relu_swap_poly7_cleartext": cu.polynomial_probs(nets["plaintext"], X, 7),
            "aat7": cu.polynomial_probs(nets["aat7_cleartext"], X, 7),
            "aat3": cu.polynomial_probs(nets["aat3_cleartext"], X, 3)}


def ci_t(values):
    v = np.asarray(values, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cohort", type=Path, default=Path("data/processed/eicu_demo.csv"))
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or Path("data/results/m2_externa") / args.cohort.stem
    out.mkdir(parents=True, exist_ok=True)

    prep = DevelopmentPreprocessor(DEV)
    from src.datagen.preprocessing import load_and_preprocess
    X_tr_ref, X_te_ref, *_ = load_and_preprocess(str(DEV), seed=42)
    if not (np.array_equal(prep.X_train, X_tr_ref) and np.array_equal(prep.X_test, X_te_ref)):
        raise SystemExit("development preprocessing not reproduced exactly")

    ext = pd.read_csv(args.cohort)
    meta = pd.read_csv(str(args.cohort).replace(".csv", "_meta.csv"))
    y = ext["mortality"].to_numpy().astype(int)
    X = prep.transform(ext.drop(columns=["mortality"]))
    ckpts = load_checkpoints(args.runs_dir)

    raw, cal = {k: [] for k in METHODS}, {k: [] for k in METHODS}
    for replica, c in ckpts.items():
        seed = c["plaintext"][1]
        nets = {k: model(v[0]) for k, v in c.items()}
        _, X_val, _, y_val = train_test_split(prep.X_train, prep.y_train, test_size=0.10,
                                              random_state=seed, stratify=prep.y_train)
        y_val = np.asarray(y_val).astype(int)
        p_ext, p_val = predict(nets, X), predict(nets, X_val)
        for k in METHODS:
            a, b = cu.fit_recalibration(p_val[k], y_val)
            raw[k].append(p_ext[k])
            cal[k].append(cu.apply_recalibration(p_ext[k], a, b))
    raw = {k: np.vstack(v) for k, v in raw.items()}
    cal = {k: np.vstack(v) for k, v in cal.items()}

    rng = np.random.default_rng(20261124)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
             for _ in range(N_BOOT)]

    def seed_mean_auc(P, idx):
        return float(np.mean([roc_auc_score(y[idx], p[idx]) for p in P]))

    summary = {"cohort": str(args.cohort), "n": int(len(y)), "deaths": int(y.sum()),
               "prevalence": float(y.mean()), "n_hospitals": int(meta["hospitalid"].nunique()),
               "methods": {}, "paired": [], "apache": None}
    boot_auc = {}
    for k in METHODS:
        aucs = [roc_auc_score(y, p) for p in raw[k]]
        boot_auc[k] = np.array([seed_mean_auc(raw[k], b) for b in boots])
        m, lo, hi = ci_t(aucs)
        rows = {"auroc_mean": m, "auroc_seed_ci95": [lo, hi],
                "auroc_patient_boot_ci95": [float(np.percentile(boot_auc[k], 2.5)),
                                            float(np.percentile(boot_auc[k], 97.5))]}
        for version, P in (("raw", raw[k]), ("recalibrated", cal[k])):
            per = []
            for p in P:
                c = cu.calibration(y, p)
                op = cu.confusion(y, p, 0.10)
                per.append({**c, "nb10": cu.net_benefit(y, p, 0.10), "nb20": cu.net_benefit(y, p, 0.20),
                            "sens10": op["sensitivity"], "spec10": op["specificity"]})
            rows[version] = {key: ci_t([r[key] for r in per]) for key in per[0]}
        summary["methods"][k] = rows
        print(f"{LABEL[k]:28s} AUROC {m:.4f} seed[{lo:.4f},{hi:.4f}] "
              f"boot[{rows['auroc_patient_boot_ci95'][0]:.4f},{rows['auroc_patient_boot_ci95'][1]:.4f}] "
              f"ECE raw {rows['raw']['ece'][0]:.3f} recal {rows['recalibrated']['ece'][0]:.3f} "
              f"slope {rows['raw']['calibration_slope'][0]:.2f}", flush=True)
    for a, b in (("aat7", "plaintext"), ("relu_swap_poly7_cleartext", "plaintext"),
                 ("aat7", "relu_swap_poly7_cleartext"), ("aat3", "plaintext")):
        per_seed = [roc_auc_score(y, pa) - roc_auc_score(y, pb) for pa, pb in zip(raw[a], raw[b])]
        m, lo, hi = ci_t(per_seed)
        d = boot_auc[a] - boot_auc[b]
        summary["paired"].append({"contrast": f"{a} - {b}", "mean": m, "seed_ci95": [lo, hi],
                                  "patient_boot_ci95": [float(np.percentile(d, 2.5)),
                                                        float(np.percentile(d, 97.5))],
                                  "per_seed": per_seed})
        print(f"  {a} - {b}: {m:+.4f} seed[{lo:+.4f},{hi:+.4f}] boot[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]")

    apache = meta["apache_iva_pred_hosp_mortality"].to_numpy()
    have = ~np.isnan(apache)
    if have.sum() > 50:
        ya, pa = y[have], apache[have]
        idx_pos, idx_neg = np.flatnonzero(ya == 1), np.flatnonzero(ya == 0)
        bs = [np.concatenate([rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))])
              for _ in range(N_BOOT)]
        res = {"n": int(have.sum()), "deaths": int(ya.sum()), "auroc_apache": float(roc_auc_score(ya, pa))}
        for k in ("plaintext", "aat7"):
            P = raw[k][:, have]
            point = np.mean([roc_auc_score(ya, p) for p in P]) - res["auroc_apache"]
            diffs = [np.mean([roc_auc_score(ya[b], p[b]) for p in P]) - roc_auc_score(ya[b], pa[b]) for b in bs]
            res[f"{k}_minus_apache"] = {"mean": float(point),
                                        "patient_boot_ci95": [float(np.percentile(diffs, 2.5)),
                                                              float(np.percentile(diffs, 97.5))]}
            res[f"auroc_{k}_same_patients"] = float(np.mean([roc_auc_score(ya, p) for p in P]))
        summary["apache"] = res
        print("APACHE IVa:", json.dumps(res))

    (out / "validacao_externa.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "predicoes_externas.npz", y=y, **{f"raw_{k}": v for k, v in raw.items()},
                        **{f"cal_{k}": v for k, v in cal.items()})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
