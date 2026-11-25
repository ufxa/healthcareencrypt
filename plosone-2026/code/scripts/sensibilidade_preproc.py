"""W2 (review stage 06): preprocessing fitted only on the inner training split.

Post-review, exploratory analysis in cleartext (no CKKS). It does not touch H3 or the
preserved campaign results. CKKS reproduced the same networks in cleartext within
2.5e-5 in the M1 campaign, so every network here is scored with the cleartext function
of the circuit (``run_m1.cleartext_polynomial_logits``).

For each replica (train seed 42..51, outer split seed 42 as in the campaign) two arms
are trained on this machine:

  original  ``load_and_preprocess`` exactly as in the campaign: missingness rule (>40%)
            on all rows, median/IterativeImputer/standardization+clip fitted on the
            outer training split (which contains the validation split);
  isolado   the same transformations fitted ONLY on the inner training split (the 90%
            of the outer training split left after removing that seed's validation
            split), and applied to validation and test without refitting; the >40%
            rule also looks only at the inner training split.

In each arm: ReLU reference (``train_one_run``, same hyperparameters), post-training
swap to the degree-7 polynomial, and M1 degree 7 (same 2x2 grid of ``run_m1`` and the
same validation-only selection rule). The test split is never used for any choice;
test AUROCs of non-selected grid entries are stored for transparency only.

The original arm reproduces the campaign preprocessing bit for bit (checked against
the stored campaign checkpoints by scripts/controle_orcamento.py); the trained weights
differ slightly from the cluster's (different torch build/CPU), so the preprocessing
effect is measured as isolado - original on this machine, and both arms are also
compared with the campaign.

Inputs (read-only): the cohort CSV and, through the environment variable M1_RAW_DIR,
the root of the M1 campaign (contains runs_m1/ and m1_state/; never written to the
repository). Per-seed results go to ``<out>/por_semente/`` and are reused on re-runs.

    M1_RAW_DIR=... python3 scripts/sensibilidade_preproc.py [--threads 3] [--seeds 42 ...]
"""
import argparse
import copy
import csv
import glob
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
# src.he_inference imports TenSEAL at module level; only its numpy helpers
# (fit_chebyshev_relu, RELU_DOMAIN) are used here, so an empty stand-in suffices.
sys.modules.setdefault("tenseal", types.ModuleType("tenseal"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.experimental import enable_iterative_imputer  # noqa: E402,F401
from sklearn.impute import IterativeImputer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from robustez_h3 import sign_flip  # noqa: E402
from src.datagen import preprocessing as pp  # noqa: E402
from src.experiments import run_m1  # noqa: E402
from src.experiments import run_replications as rr  # noqa: E402
from src.train_plaintext import train_one_run  # noqa: E402

DATA = ROOT / "data/processed/physionet2012.csv"
OUT = ROOT / "data/results/m1_jbhi/pos_revisao"
SEEDS = tuple(range(42, 52))
DEGREE = 7
DEVICE = torch.device("cpu")
CAMPAIGN_METHODS = ("plaintext", "relu_swap_poly7_cleartext", "aat7_cleartext", "he_aat7")


# ----------------------------------------------------------------------------
# Shared helpers (also imported by scripts/controle_orcamento.py)
# ----------------------------------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def poly_auroc(model, X, y, coeffs):
    logits, max_abs = run_m1.cleartext_polynomial_logits(model, X, coeffs)
    return float(roc_auc_score(y, sigmoid(logits))), float(max_abs)


def relu_auroc(model, X, y):
    probs = np.concatenate([rr._predict_probabilities(model, X[i:i + rr.BATCH_SIZE], DEVICE)
                            for i in range(0, len(X), rr.BATCH_SIZE)])
    return float(roc_auc_score(y, probs))


def contrast(per_seed):
    """Mean, paired t 95% CI and exact two-sided sign-flip p over per-seed differences."""
    d = np.asarray(per_seed, dtype=float)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    p, _ = sign_flip(d)
    loo = [float(np.delete(d, i).mean()) for i in range(n)]
    return {"n": n, "mean": mean, "sd": sd, "ci95_t": [mean - half, mean + half],
            "p_signflip": float(p), "n_positive": int((d > 0).sum()),
            "n_negative": int((d < 0).sum()), "per_seed": [float(v) for v in d],
            "leave_one_seed_out_means": loo}


def lambda_inactive(grid):
    """Per init: True when the lambda=1e-2 run is identical to lambda=0 (the penalty never
    acted because no pre-activation left the domain), compared on every stored field."""
    keys = ("val_auroc", "best_epoch", "epochs_run", "val_max_abs_preactivation",
            "test_auroc_not_used_for_selection")
    by = {(g["init"], g["lambda"]): g for g in grid}
    return {init: all(by[(init, run_m1.LAMBDAS[0])].get(k) == by[(init, lam)].get(k) for k in keys
                      for lam in run_m1.LAMBDAS[1:]) for init in run_m1.INITS}


def campaign_raw_dir():
    raw = os.environ.get("M1_RAW_DIR")
    if not raw:
        raise SystemExit("set M1_RAW_DIR to the M1 campaign root (contains runs_m1/ and m1_state/)")
    return Path(raw)


def load_campaign(raw):
    """Per train seed: campaign test AUROC per method, plaintext checkpoint path and the
    stored grid/selection of the degree-7 approximation-aware training."""
    out = {}
    for path in sorted(glob.glob(str(raw / "runs_m1/*/metrics.json"))):
        m = json.loads(Path(path).read_text())
        if m["method"] not in CAMPAIGN_METHODS:
            continue
        entry = out.setdefault(int(m["train_seed"]), {"replica_id": m["replica_id"], "auroc": {}})
        entry["auroc"][m["method"]] = float(m["auroc"])
        if m["method"] == "plaintext":
            entry["reference_checkpoint"] = str(Path(path).parent / "checkpoint.pt")
    for seed, entry in out.items():
        manifest = json.loads((raw / "m1_state" / entry["replica_id"] / "manifest.json").read_text())
        entry["grid7"] = [{k: g[k] for k in ("init", "lambda", "val_auroc", "best_epoch", "epochs_run")}
                          for g in manifest["aat_grid"]["7"]]
        sel = manifest["aat_selection"]["7"]
        entry["selection7"] = {k: sel[k] for k in ("init", "lambda", "val_auroc")}
    return out


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_contrast_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["grupo", "contraste", "n", "media", "dp", "ic95_t_inf", "ic95_t_sup",
                    "p_permutacao_sinais", "n_pos", "n_neg", "media_sem_1_semente_min",
                    "media_sem_1_semente_max"])
        for r in rows:
            c = r["stats"]
            w.writerow([r["group"], r["contrast"], c["n"], f"{c['mean']:.6f}", f"{c['sd']:.6f}",
                        f"{c['ci95_t'][0]:.6f}", f"{c['ci95_t'][1]:.6f}", f"{c['p_signflip']:.4f}",
                        c["n_positive"], c["n_negative"], f"{min(c['leave_one_seed_out_means']):.6f}",
                        f"{max(c['leave_one_seed_out_means']):.6f}"])


def m1_grid(X_train, y_train, X_test, y_test, seed, coeffs, reference_state):
    """The run_m1 2x2 grid (init x lambda) for one degree, validation-only selection."""
    candidates, grid = [], []
    for init in run_m1.INITS:
        for lam in run_m1.LAMBDAS:
            model, info = run_m1.train_aat(X_train, y_train, seed, coeffs, init, lam,
                                           reference_state, DEVICE)
            info = {k: v for k, v in info.items() if k != "train_wall_s"}
            if model is not None:
                info["test_auroc_not_used_for_selection"] = poly_auroc(model, X_test, y_test, coeffs)[0]
            candidates.append((model, info))
            grid.append(info)
            print(f"  seed {seed} M1 g{DEGREE} {init:8s} lambda={lam:<5g} val={info['val_auroc']}",
                  flush=True)
    _, chosen, rule = run_m1.select_configuration(candidates)
    return candidates, grid, {"init": chosen["init"], "lambda": chosen["lambda"],
                              "val_auroc": chosen["val_auroc"], "rule": rule,
                              "test_auroc": chosen["test_auroc_not_used_for_selection"]}


def select_subset(candidates, init):
    """Validation-only selection restricted to one initialization (lambda chosen on validation)."""
    _, info, rule = run_m1.select_configuration([c for c in candidates if c[1]["init"] == init])
    return {"init": info["init"], "lambda": info["lambda"], "val_auroc": info["val_auroc"],
            "rule": rule, "test_auroc": info["test_auroc_not_used_for_selection"]}


# ----------------------------------------------------------------------------
# Preprocessing fitted on a chosen subset of rows
# ----------------------------------------------------------------------------

def outer_split(df):
    y = df["mortality"].values.astype(np.float32)
    X_df = df.drop(columns=["mortality"])
    X_tr_df, X_te_df, y_tr, y_te = train_test_split(
        X_df, y, test_size=0.2, random_state=rr.SPLIT_SEED, stratify=y)
    return X_df, X_tr_df, X_te_df, y_tr, y_te


def high_missing_columns(X_rows):
    rate = X_rows.isna().mean()
    return rate[rate > pp.MAX_MISSING_RATE].index.tolist(), rate


def preprocess_fit(fit_df, apply_dfs, high_missing):
    """Same steps and order as preprocessing.load_and_preprocess, with every statistic
    taken from ``fit_df`` only (fit_transform on it) and applied unchanged
    (transform) to each frame of ``apply_dfs``."""
    fit_df = fit_df.copy()
    apply_dfs = [d.copy() for d in apply_dfs]
    for col in high_missing:
        med = fit_df[col].median()
        fit_df[col] = fit_df[col].fillna(med)
        for d in apply_dfs:
            d[col] = d[col].fillna(med)
    remaining = [c for c in fit_df.columns if c not in high_missing]
    imputer = IterativeImputer(random_state=rr.SPLIT_SEED, max_iter=10, sample_posterior=False)
    fit_df[remaining] = imputer.fit_transform(fit_df[remaining])
    for d in apply_dfs:
        d[remaining] = imputer.transform(d[remaining])
    mu = fit_df.mean()
    sigma = fit_df.std().replace(0, 1.0)

    def scale(d):
        return ((d - mu) / sigma).clip(-1, 1).values.astype(np.float32)

    return scale(fit_df), [scale(d) for d in apply_dfs]


def isolated_arrays(X_tr_df, X_te_df, y_tr, seed):
    """Outer-train array in its original row order, with the preprocessing fitted only on
    the inner training rows of this seed; validation rows and test transformed only."""
    inner_idx, val_idx = train_test_split(np.arange(len(y_tr)), test_size=rr.VALIDATION_FRACTION,
                                          random_state=seed, stratify=y_tr)
    inner_df = X_tr_df.iloc[inner_idx]
    high, rate_inner = high_missing_columns(inner_df)
    X_inner, (X_val, X_test) = preprocess_fit(inner_df, [X_tr_df.iloc[val_idx], X_te_df], high)
    X_train = np.empty((len(y_tr), X_inner.shape[1]), dtype=np.float32)
    X_train[inner_idx] = X_inner
    X_train[val_idx] = X_val
    return X_train, X_test, high, rate_inner, val_idx


# ----------------------------------------------------------------------------
# One arm, one seed
# ----------------------------------------------------------------------------

def run_arm(X_train, y_train, X_test, y_test, seed, coeffs):
    started = time.perf_counter()
    reference, ref_metrics = train_one_run(X_train, y_train, X_test, y_test, DEVICE, seed)
    reference_state = copy.deepcopy(reference.state_dict())
    _, X_val, _, y_val = run_m1._split(X_train, y_train, seed)
    swap_test, swap_max = poly_auroc(reference, X_test, y_test, coeffs)
    candidates, grid, selected = m1_grid(X_train, y_train, X_test, y_test, seed, coeffs,
                                         reference_state)
    return {
        "relu_reference": {"test_auroc": relu_auroc(reference, X_test, y_test),
                           "val_auroc": relu_auroc(reference, X_val, y_val),
                           "best_epoch": ref_metrics["best_epoch"]},
        "swap7": {"test_auroc": swap_test, "val_auroc": poly_auroc(reference, X_val, y_val, coeffs)[0],
                  "test_max_abs_preactivation": swap_max},
        "m1_7": {"grid": grid, "selected": selected},
        "wall_s": time.perf_counter() - started,
    }


def run_seed(df, seed, coeffs, data_path):
    X_df, X_tr_df, X_te_df, y_tr, y_te = outer_split(df)
    # Original arm: the campaign preprocessing, unchanged.
    Xo_tr, Xo_te, yo_tr, yo_te, st = pp.load_and_preprocess(str(data_path), seed=rr.SPLIT_SEED)
    assert np.array_equal(yo_tr, y_tr) and np.array_equal(yo_te, y_te)
    # Sanity check of the re-implementation: fitted like the campaign, it is bit-identical.
    high_all, rate_all = high_missing_columns(X_df)
    assert high_all == st["high_missing_cols"]
    X_chk, (X_chk_te,) = preprocess_fit(X_tr_df, [X_te_df], high_all)
    assert np.array_equal(X_chk, Xo_tr) and np.array_equal(X_chk_te, Xo_te), "reimplementation differs"

    Xi_tr, Xi_te, high_inner, rate_inner, val_idx = isolated_arrays(X_tr_df, X_te_df, y_tr, seed)
    _, X_val_ref, _, _ = run_m1._split(Xi_tr, y_tr, seed)
    assert np.array_equal(X_val_ref, Xi_tr[val_idx]), "validation rows differ from train_one_run"
    high_outer, rate_outer = high_missing_columns(X_tr_df)

    torch_threads = torch.get_num_threads()
    print(f"seed {seed}: original arm", flush=True)
    original = run_arm(Xo_tr, yo_tr, Xo_te, yo_te, seed, coeffs)
    print(f"seed {seed}: isolated arm", flush=True)
    isolated = run_arm(Xi_tr, y_tr, Xi_te, y_te, seed, coeffs)
    changed = sorted(set(high_all) ^ set(high_inner))
    return {
        "seed": seed, "torch_threads": torch_threads,
        "n_inner_train": int(len(y_tr) - len(val_idx)), "n_validation": int(len(val_idx)),
        "n_test": int(len(y_te)),
        "high_missing": {
            "original_all_rows": high_all,
            "outer_train": high_outer,
            "inner_train": high_inner,
            "added_in_inner": sorted(set(high_inner) - set(high_all)),
            "removed_in_inner": sorted(set(high_all) - set(high_inner)),
            "rates_of_changed_columns": {c: {"all_rows": float(rate_all[c]), "outer_train": float(rate_outer[c]),
                                             "inner_train": float(rate_inner[c])} for c in changed},
        },
        "arms": {"original": original, "isolado": isolated},
    }


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------

def aggregate(results, campaign, out, data_path):
    seeds = sorted(results)
    get = {
        "ReLU": lambda a: a["relu_reference"]["test_auroc"],
        "troca g7": lambda a: a["swap7"]["test_auroc"],
        "M1 g7": lambda a: a["m1_7"]["selected"]["test_auroc"],
    }
    camp_key = {"ReLU": "plaintext", "troca g7": "relu_swap_poly7_cleartext", "M1 g7": "aat7_cleartext"}
    auroc = {arm: {m: np.array([f(results[s]["arms"][arm]) for s in seeds]) for m, f in get.items()}
             for arm in ("original", "isolado")}
    auroc["campanha"] = {m: np.array([campaign[s]["auroc"][camp_key[m]] for s in seeds]) for m in get}
    pairs = (("M1 g7", "ReLU"), ("troca g7", "ReLU"), ("M1 g7", "troca g7"))

    rows = []
    means = {arm: {m: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))} for m, v in d.items()}
             for arm, d in auroc.items()}
    for arm in ("campanha", "original", "isolado"):
        for a, b in pairs:
            rows.append({"group": f"dentro do braco {arm}", "contrast": f"{a} - {b}",
                         "stats": contrast(auroc[arm][a] - auroc[arm][b])})
    for new, base in (("isolado", "original"), ("isolado", "campanha"), ("original", "campanha")):
        for m in get:
            rows.append({"group": f"{new} - {base} (AUROC do metodo)", "contrast": m,
                         "stats": contrast(auroc[new][m] - auroc[base][m])})
        for a, b in pairs:
            dd = (auroc[new][a] - auroc[new][b]) - (auroc[base][a] - auroc[base][b])
            rows.append({"group": f"{new} - {base} (diferenca das diferencas)", "contrast": f"{a} - {b}",
                         "stats": contrast(dd)})
    hm = {s: results[s]["high_missing"] for s in seeds}
    selections = {arm: {s: {k: results[s]["arms"][arm]["m1_7"]["selected"][k] for k in ("init", "lambda")}
                        for s in seeds} for arm in ("original", "isolado")}
    same_selection = {str(s): (selections["original"][s]["init"], selections["original"][s]["lambda"])
                      == (campaign[s]["selection7"]["init"], campaign[s]["selection7"]["lambda"])
                      for s in seeds}
    inactive = {arm: {str(s): lambda_inactive(results[s]["arms"][arm]["m1_7"]["grid"]) for s in seeds}
                for arm in ("original", "isolado")}
    summary = {
        "analysis": "W2 pos-revisao, exploratoria: pre-processamento ajustado so no treino interno",
        "label": "medido (laptop, em claro; sem CKKS)", "seeds": seeds,
        "data_sha256": rr._file_sha256(str(data_path)),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": __import__("sklearn").__version__},
        "mean_auroc": means, "contrasts": rows, "m1_selection": selections,
        "original_arm_same_m1_selection_as_campaign": same_selection,
        "lambda_penalty_inactive": inactive,
        "max_abs_auroc_diff_original_vs_campaign": {
            m: float(np.max(np.abs(auroc["original"][m] - auroc["campanha"][m]))) for m in get},
        "high_missing_changes": {str(s): {"added": hm[s]["added_in_inner"], "removed": hm[s]["removed_in_inner"]}
                                 for s in seeds},
        "high_missing_original": hm[seeds[0]]["original_all_rows"],
        "outer_train_list_equals_original": all(hm[s]["outer_train"] == hm[s]["original_all_rows"] for s in seeds),
        "per_seed_auroc": {arm: {m: [float(x) for x in v] for m, v in d.items()} for arm, d in auroc.items()},
    }
    write_json(out / "sensibilidade_preproc.json", summary)
    write_contrast_csv(out / "sensibilidade_preproc.csv", rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=3, help="torch threads (task limit: 6 in total)")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    campaign = load_campaign(campaign_raw_dir())
    coeffs, _, _ = run_m1._coefficients(DEGREE)
    df = pd.read_csv(args.data)
    per_seed_dir = args.out / "por_semente"
    results = {}
    for seed in args.seeds:
        path = per_seed_dir / f"sensibilidade_preproc_seed{seed}.json"
        if path.is_file():
            results[seed] = json.loads(path.read_text())
            continue
        if args.aggregate_only:
            continue
        results[seed] = run_seed(df, seed, coeffs, args.data)
        write_json(path, results[seed])
        print(f"seed {seed} done", flush=True)
    for seed in SEEDS:
        path = per_seed_dir / f"sensibilidade_preproc_seed{seed}.json"
        if seed not in results and path.is_file():
            results[seed] = json.loads(path.read_text())
    if len(results) == len(SEEDS):
        summary = aggregate(results, campaign, args.out, args.data)
        for r in summary["contrasts"]:
            c = r["stats"]
            print(f"{r['group']:45s} {r['contrast']:20s} {c['mean']:+.4f} "
                  f"[{c['ci95_t'][0]:+.4f}; {c['ci95_t'][1]:+.4f}] p={c['p_signflip']:.3f}")


if __name__ == "__main__":
    main()
