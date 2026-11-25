"""A2: ICU-type analyses on PhysioNet 2012 (exploratory).

Part 1 (no training): AUROC by ICU type (Coronary Care, Cardiac Surgery Recovery,
Medical, Surgical) on the fixed test split, from the M1 campaign predictions
(plaintext ReLU, post-training swap deg 7, M1 deg 7 under CKKS), 10 seeds.

Part 2 (leave-one-ICU-type-out, cleartext): for each ICU type T and seed 42..51,
train on the development split rows of the other three types and test on ALL
rows of type T. Preprocessing is fitted on the training rows only; the three ICU
indicator features are set to 0 everywhere (the held-out type would otherwise be
an unseen category). Methods: ReLU network (train_one_run), the same weights with
the degree-7 polynomial swapped in, and the approximation-aware degree-7 network
(run_m1.train_aat, inits scratch/finetune, penalty 0 - the penalty was never
selected in the campaign; selection on validation). Cleartext only: on PhysioNet
the CKKS circuit matched the cleartext polynomial within 2.5e-5 in probability.

    python3 scripts/icu_type_analysis.py [--part 1|2|all] [--seeds 10]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datagen.preprocessing import MAX_MISSING_RATE  # noqa: E402
from src.experiments import run_m1  # noqa: E402
from src.train_plaintext import train_one_run  # noqa: E402

DEV = Path("data/processed/physionet2012.csv")
RUNS = Path("data/results/cluster_raw/jbhi_m1_2026-11/runs_m1")
OUT = Path("data/results/m2_icu_tipo")
TYPES = {"CCU": None, "CSRU": "icu_csru", "MICU": "icu_micu", "SICU": "icu_sicu"}
ICU_COLS = ["icu_csru", "icu_micu", "icu_sicu"]
RELU_DOMAIN = (-5.0, 5.0)  # same as src/he_inference.py (TenSEAL is not needed here)
run_m1._domain_bound = lambda: RELU_DOMAIN[1]


def chebyshev_relu(degree):
    """Identical to he_inference.fit_chebyshev_relu, without importing TenSEAL."""
    x = np.linspace(*RELU_DOMAIN, 4001)
    cheb = np.polynomial.chebyshev.Chebyshev.fit(x, np.maximum(0, x), degree, domain=list(RELU_DOMAIN))
    return cheb.convert(kind=np.polynomial.Polynomial).coef


def icu_label(df):
    lab = np.full(len(df), "CCU", dtype=object)
    for name, col in TYPES.items():
        if col:
            lab[df[col].to_numpy() == 1] = name
    return lab


def ci_t(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def part1():
    df = pd.read_csv(DEV)
    y = df["mortality"].to_numpy()
    _, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
    lab_te = icu_label(df.iloc[idx_te])
    preds = {}
    for path in sorted(RUNS.glob("*/metrics.json")):
        m = json.loads(path.read_text())
        if m["method"] in ("plaintext", "relu_swap_poly7_cleartext", "he_aat7"):
            rows = np.genfromtxt(path.parent / "predictions.csv", delimiter=",", names=True)
            if not np.array_equal(rows["label"].astype(int), y[idx_te].astype(int)):
                raise SystemExit("prediction labels do not match the test split")
            preds.setdefault(m["method"], []).append(rows["probability"])
    out = {}
    for t in TYPES:
        mask = lab_te == t
        yt = y[idx_te][mask]
        out[t] = {"n": int(mask.sum()), "deaths": int(yt.sum())}
        for k, P in preds.items():
            out[t][k] = ci_t([roc_auc_score(yt, p[mask]) for p in P])
        d = [roc_auc_score(yt, a[mask]) - roc_auc_score(yt, b[mask])
             for a, b in zip(preds["he_aat7"], preds["plaintext"])]
        out[t]["he_aat7_minus_plaintext"] = ci_t(d)
        print(f"{t}: n={out[t]['n']} deaths={out[t]['deaths']} "
              + " ".join(f"{k}={out[t][k][0]:.3f}" for k in preds)
              + f" diff={out[t]['he_aat7_minus_plaintext'][0]:+.4f}", flush=True)
    return out


def preprocess(train_df, test_df, seed=42):
    """Same steps as load_and_preprocess, fitted on train_df only."""
    Xtr, Xte = train_df.copy(), test_df.copy()
    miss = Xtr.isna().mean()
    high = miss[miss > MAX_MISSING_RATE].index.tolist()
    for c in high:
        med = Xtr[c].median()
        Xtr[c] = Xtr[c].fillna(med)
        Xte[c] = Xte[c].fillna(med)
    rem = [c for c in Xtr.columns if c not in high]
    imp = IterativeImputer(random_state=seed, max_iter=10, sample_posterior=False)
    Xtr[rem] = imp.fit_transform(Xtr[rem])
    Xte[rem] = imp.transform(Xte[rem])
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1.0)
    return (((Xtr - mu) / sd).clip(-1, 1).values.astype(np.float32),
            ((Xte - mu) / sd).clip(-1, 1).values.astype(np.float32))


def part2(n_seeds):
    df = pd.read_csv(DEV)
    y = df["mortality"].to_numpy().astype(np.float32)
    idx_tr, _ = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
    lab = icu_label(df)
    X_df = df.drop(columns=["mortality"]).copy()
    X_df[ICU_COLS] = 0.0
    coeffs = chebyshev_relu(7)
    device = torch.device("cpu")
    out = {}
    for t in TYPES:
        train_rows = idx_tr[lab[idx_tr] != t]
        test_rows = np.flatnonzero(lab == t)
        Xtr, Xte = preprocess(X_df.iloc[train_rows], X_df.iloc[test_rows])
        ytr, yte = y[train_rows], y[test_rows].astype(int)
        res = {"n_train": int(len(train_rows)), "n_test": int(len(test_rows)),
               "deaths_test": int(yte.sum()), "per_seed": []}
        for s in range(n_seeds):
            seed = 42 + s
            t0 = time.time()
            ref, _ = train_one_run(Xtr, ytr, Xte, yte.astype(np.float32), device, seed)
            p_ref = run_m1._sigmoid(ref(torch.tensor(Xte)).detach().numpy().astype(np.float64))
            p_swap = run_m1._sigmoid(run_m1.cleartext_polynomial_logits(ref, Xte, coeffs)[0])
            cands = [run_m1.train_aat(Xtr, ytr, seed, coeffs, init, 0.0, ref.state_dict(), device)
                     for init in run_m1.INITS]
            aat, info, rule = run_m1.select_configuration(cands)
            p_aat = run_m1._sigmoid(run_m1.cleartext_polynomial_logits(aat, Xte, coeffs)[0])
            row = {"seed": seed, "relu": roc_auc_score(yte, p_ref),
                   "swap7": roc_auc_score(yte, p_swap), "aat7": roc_auc_score(yte, p_aat),
                   "aat7_init": info["init"]}
            res["per_seed"].append(row)
            print(f"LOIO {t} seed {seed}: relu {row['relu']:.4f} swap7 {row['swap7']:.4f} "
                  f"aat7 {row['aat7']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        for k in ("relu", "swap7", "aat7"):
            res[k] = ci_t([r[k] for r in res["per_seed"]])
        res["aat7_minus_relu"] = ci_t([r["aat7"] - r["relu"] for r in res["per_seed"]])
        res["aat7_minus_swap7"] = ci_t([r["aat7"] - r["swap7"] for r in res["per_seed"]])
        out[t] = res
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("1", "2", "all"), default="all")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    if args.part in ("1", "all"):
        (OUT / "subgrupos_tipo_uti.json").write_text(json.dumps(part1(), indent=1))
    if args.part in ("2", "all"):
        (OUT / "deixa_um_tipo_fora.json").write_text(json.dumps(part2(args.seeds), indent=1))


if __name__ == "__main__":
    main()
