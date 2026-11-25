"""Clinical-utility evaluation of the Article 14 campaign (no new HE runs).

Inputs, all already on disk:
  - cluster_results/apollo_2026-10-22_campaign/runs/*/predictions.csv
    (test-set probabilities of every replica x method: plaintext, HE degree 7,
    HE degree 3) plus metrics.json and the replica checkpoint.pt;
  - data/cohort.csv, to rebuild each replica's validation split.

Analyses (per replica, then mean and 95% t-CI over the 10 replicas):
  1. Calibration: Brier score, ECE, calibration-in-the-large, calibration
     slope, observed:expected ratio; raw and after logistic recalibration.
  2. Decision-curve analysis (net benefit vs. threshold probability).
  3. Sensitivity / specificity / PPV / NPV at fixed risk thresholds and at
     operating points chosen on the validation split.

Recalibration and validation thresholds never look at the test labels. They
are fitted on each replica's validation split: the plaintext model's own
validation probabilities, and for HE the same network evaluated in cleartext
with the same Chebyshev activation (the function the CKKS circuit computes).
That substitution is checked, not assumed: the script recomputes the cleartext
polynomial AUROC stored by the campaign and compares HE and cleartext
probabilities on the test set before using it.

Run from the repository root:
    python scripts/clinical_utility.py                      # synthetic campaign
    python scripts/clinical_utility.py --physionet2012      # real-data campaign,
        # adding the SAPS-I / SOFA comparison on the same test patients
"""
import argparse
import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datagen.preprocessing import load_and_preprocess  # noqa: E402
from src.models import ClinicalMLP  # noqa: E402
from src.train_plaintext import expected_calibration_error  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CAMPAIGN = Path("cluster_results/apollo_2026-10-22_campaign")
OUT = Path("resultados_finais/avaliacao_clinica")
DATA = Path("data/cohort.csv")
PHYSIONET = {
    "campaign": Path("cluster_results/apollo_physionet2012"),
    "out": Path("resultados_finais/avaliacao_clinica_physionet2012"),
    "data": Path("data/physionet2012.csv"),
    "record_ids": Path("data/physionet2012_record_ids.csv"),
    "outcomes": Path("data/raw/physionet2012/download"),
}
SCORES = ("SAPS-I", "SOFA")
SCORE_COLOR = {"SAPS-I": "#0b0b0b", "SOFA": "#52514e"}
SCORE_STYLE = {"SAPS-I": ":", "SOFA": "-."}
N_BOOT = 2000
SPLIT_SEED = 42
VALIDATION_FRACTION = 0.10  # same as train_one_run / run_replications
RELU_DOMAIN = (-5.0, 5.0)  # same as he_inference.py
METHODS = ("plaintext", "he_medinfer", "he_degree3")
DEGREE = {"he_medinfer": 7, "he_degree3": 3}
LABEL = {"plaintext": "Plaintext MLP", "he_medinfer": "HE-MedInfer (degree 7)",
         "he_degree3": "Degree-3 ablation"}
# Same validated palette as scripts/build_final_results.py.
COLOR = {"plaintext": "#2a78d6", "he_medinfer": "#eb6834", "he_degree3": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

DCA_GRID = np.round(np.arange(0.01, 0.61, 0.01), 2)
DCA_REPORT = (0.05, 0.10, 0.15, 0.20, 0.30)
RISK_THRESHOLDS = (0.10, 0.20, 0.30)
TARGETS = (("sensitivity", 0.80), ("sensitivity", 0.90),
           ("specificity", 0.90), ("specificity", 0.95))
EPS = 1e-7


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def load_runs(campaign):
    runs = {}
    for path in glob.glob(str(campaign / "runs/*/metrics.json")):
        run_dir = Path(path).parent
        metrics = json.loads(Path(path).read_text())
        rows = np.genfromtxt(run_dir / "predictions.csv", delimiter=",", names=True)
        runs.setdefault(metrics["replica_id"], {})[metrics["method"]] = {
            "dir": run_dir, "metrics": metrics,
            "index": rows["test_index"].astype(int),
            "label": rows["label"].astype(int),
            "prob": rows["probability"].astype(float),
        }
    for replica, methods in runs.items():
        if set(methods) != set(METHODS):
            raise SystemExit(f"{replica} is missing methods: {set(METHODS) - set(methods)}")
    if len(runs) != 10:
        raise SystemExit(f"expected 10 replicas, found {len(runs)}")
    return dict(sorted(runs.items()))


def chebyshev_relu(degree):
    """Identical to he_inference.fit_chebyshev_relu (TenSEAL not needed here)."""
    x = np.linspace(*RELU_DOMAIN, 4001)
    cheb = np.polynomial.chebyshev.Chebyshev.fit(x, np.maximum(0, x), degree,
                                                 domain=list(RELU_DOMAIN))
    return cheb.convert(kind=np.polynomial.Polynomial).coef


def polynomial_probs(model, X, degree):
    coeffs = chebyshev_relu(degree)
    layers = model.layer_weights()
    h = np.asarray(X, dtype=np.float64)
    for i, (W, b) in enumerate(layers):
        h = h @ W.T.astype(np.float64) + b.astype(np.float64)
        if i < len(layers) - 1:
            h = np.polynomial.polynomial.polyval(h, coeffs)
    return 1 / (1 + np.exp(-h[:, 0]))


def plaintext_probs(model, X):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy().astype(np.float64)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_recalibration(p_val, y_val):
    """Logistic (Platt) recalibration on the logit of the validation scores."""
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(logit(p_val).reshape(-1, 1), y_val)
    a, b = float(model.intercept_[0]), float(model.coef_[0, 0])
    return a, b


def apply_recalibration(p, a, b):
    return 1 / (1 + np.exp(-(a + b * logit(p))))


def calibration(y, p):
    lp = logit(p)
    slope_fit = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    # Calibration-in-the-large: intercept with logit(p) as a fixed offset.
    citl = optimize.brentq(lambda a: np.sum(y - 1 / (1 + np.exp(-(a + lp)))), -20, 20)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(y, p),
        "calibration_in_the_large": float(citl),
        "calibration_slope": float(slope_fit.coef_[0, 0]),
        "observed_expected": float(y.mean() / p.mean()),
        "mean_predicted_risk": float(p.mean()),
    }


def net_benefit(y, p, pt):
    n = len(y)
    flagged = p >= pt
    tp = np.sum(flagged & (y == 1))
    fp = np.sum(flagged & (y == 0))
    return tp / n - fp / n * pt / (1 - pt)


def treat_all(prevalence, pt):
    return prevalence - (1 - prevalence) * pt / (1 - pt)


def confusion(y, p, threshold):
    flagged = p >= threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "threshold": float(threshold),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "ppv": ppv,
        "npv": tn / (tn + fn) if tn + fn else float("nan"),
        "alerts_per_100": 100 * (tp + fp) / len(y),
        "number_needed_to_evaluate": 1 / ppv if ppv and not math.isnan(ppv) else float("nan"),
    }


def threshold_for_target(y_val, p_val, kind, target):
    """Validation threshold that reaches the target with the best trade-off.

    Sensitivity target: the highest threshold still reaching it (best specificity).
    Specificity target: the lowest threshold still reaching it (best sensitivity).
    Test labels are never used.
    """
    candidates = np.unique(p_val)
    if kind == "sensitivity":
        candidates = candidates[::-1]
    for t in candidates:
        c = confusion(y_val, p_val, t)
        if c[kind] >= target:
            return float(t)
    return float(candidates[-1])


def mean_ci(values):
    values = np.asarray([v for v in values if not math.isnan(v)], dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))
    return mean, mean - half, mean + half


# --------------------------------------------------------------------------
# Per-replica evaluation
# --------------------------------------------------------------------------

def evaluate(runs, data_path):
    X_train, X_test, y_train, y_test, _ = load_and_preprocess(str(data_path), seed=SPLIT_SEED)
    y_test = np.asarray(y_test).astype(int)
    checks, calib_rows, dca_rows, op_rows, curves, reliability = [], [], [], [], {}, {}
    calibrated = {}  # (replica, method) -> recalibrated test probabilities

    for replica, methods in runs.items():
        seed = methods["plaintext"]["metrics"]["train_seed"]
        _, X_val, _, y_val = train_test_split(
            X_train, y_train, test_size=VALIDATION_FRACTION, random_state=seed, stratify=y_train)
        y_val = np.asarray(y_val).astype(int)
        model = ClinicalMLP(in_dim=X_train.shape[1])
        model.load_state_dict(torch.load(methods["plaintext"]["dir"] / "checkpoint.pt",
                                         map_location="cpu"))
        model.eval()

        # --- consistency checks before trusting the validation substitutes ---
        local_plain = plaintext_probs(model, X_test)
        stored_plain = methods["plaintext"]["prob"]
        check = {"replica": replica, "train_seed": seed,
                 "labels_match_cohort": bool(all(np.array_equal(m["label"], y_test)
                                                 for m in methods.values())),
                 "plaintext_max_abs_diff_vs_checkpoint": float(np.max(np.abs(local_plain - stored_plain)))}
        val_probs = {"plaintext": plaintext_probs(model, X_val)}
        for method, degree in DEGREE.items():
            surrogate_test = polynomial_probs(model, X_test, degree)
            check[f"{method}_cleartext_auroc_recomputed"] = float(roc_auc_score(y_test, surrogate_test))
            check[f"{method}_cleartext_auroc_stored"] = methods[method]["metrics"]["cleartext_polynomial_auroc"]
            check[f"{method}_he_vs_cleartext_max_abs_diff"] = float(
                np.max(np.abs(methods[method]["prob"] - surrogate_test)))
            val_probs[method] = polynomial_probs(model, X_val, degree)
        checks.append(check)

        for method in METHODS:
            p_raw = methods[method]["prob"]
            a, b = fit_recalibration(val_probs[method], y_val)
            p_cal = apply_recalibration(p_raw, a, b)
            p_val_cal = apply_recalibration(val_probs[method], a, b)
            calibrated[(replica, method)] = p_cal
            for version, p in (("raw", p_raw), ("recalibrated", p_cal)):
                calib_rows.append({"replica": replica, "method": method, "version": version,
                                   "recal_intercept": a, "recal_slope": b, **calibration(y_test, p)})
                nb = [net_benefit(y_test, p, pt) for pt in DCA_GRID]
                curves.setdefault((method, version), []).append(nb)
                for pt, value in zip(DCA_GRID, nb):
                    if pt in DCA_REPORT:
                        dca_rows.append({"replica": replica, "method": method, "version": version,
                                         "threshold_probability": pt, "net_benefit": value,
                                         "treat_all": treat_all(y_test.mean(), pt)})
                # Reliability by deciles of predicted risk.
                order = np.argsort(p)
                bins = np.array_split(order, 10)
                reliability.setdefault((method, version), []).append(
                    ([float(p[i].mean()) for i in bins], [float(y_test[i].mean()) for i in bins]))

            for pt in RISK_THRESHOLDS:
                op_rows.append({"replica": replica, "method": method,
                                "rule": f"risco recalibrado >= {pt:.2f}", **confusion(y_test, p_cal, pt)})
            for kind, target in TARGETS:
                t = threshold_for_target(y_val, p_val_cal, kind, target)
                op_rows.append({"replica": replica, "method": method,
                                "rule": f"{kind} >= {target:.2f} na validacao",
                                **confusion(y_test, p_cal, t)})
        print(f"{replica}: done")
    return checks, calib_rows, dca_rows, op_rows, curves, reliability, y_test.mean(), calibrated


# --------------------------------------------------------------------------
# Summaries, figures, outputs
# --------------------------------------------------------------------------

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, group in groups.items():
        entry = dict(zip(keys, key), n_replicas=len(group))
        for metric in metrics:
            m, lo, hi = mean_ci([r[metric] for r in group])
            entry.update({f"{metric}_mean": m, f"{metric}_ci95_low": lo, f"{metric}_ci95_high": hi})
        out.append(entry)
    return out


def paired_differences(rows, keys, metric, version_key=None):
    """HE minus plaintext, per replica, for every non-plaintext method."""
    index = {}
    for row in rows:
        index[(row["replica"], row["method"]) + tuple(row[k] for k in keys)] = row[metric]
    out = []
    contexts = sorted({tuple(r[k] for k in keys) for r in rows})
    for method in ("he_medinfer", "he_degree3"):
        for ctx in contexts:
            diffs = [index[(rep, method) + ctx] - index[(rep, "plaintext") + ctx]
                     for rep in sorted({r["replica"] for r in rows})]
            m, lo, hi = mean_ci(diffs)
            out.append({"comparison": f"{method} - plaintext", **dict(zip(keys, ctx)),
                        "metric": metric, "diff_mean": m, "diff_ci95_low": lo, "diff_ci95_high": hi})
    return out


def style(ax):
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def figure_dca(curves, prevalence, out_dir, data_dir):
    fig, (ax, ax_diff) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rows = []
    for method in METHODS:
        arr = np.array(curves[(method, "recalibrated")])
        mean = arr.mean(axis=0)
        ax.plot(DCA_GRID, mean, color=COLOR[method], linewidth=2, label=LABEL[method])
        for pt, value, sd in zip(DCA_GRID, mean, arr.std(axis=0, ddof=1)):
            rows.append({"method": method, "threshold_probability": pt,
                         "net_benefit_mean": value, "net_benefit_sd": sd})
    all_nb = [treat_all(prevalence, pt) for pt in DCA_GRID]
    ax.plot(DCA_GRID, all_nb, color=INK2, linewidth=1.2, linestyle="--", label="Treat all")
    ax.axhline(0, color=INK, linewidth=1.0, label="Treat none")
    ax.set_ylim(-0.02, prevalence + 0.01)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Threshold probability", fontsize=9, color=INK)
    ax.set_ylabel("Net benefit", fontsize=9, color=INK)
    ax.set_title("(a) Decision curve, recalibrated", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    style(ax)

    plain = np.array(curves[("plaintext", "recalibrated")])
    for method in ("he_medinfer", "he_degree3"):
        diff = np.array(curves[(method, "recalibrated")]) - plain
        mean = diff.mean(axis=0)
        half = stats.t.ppf(0.975, diff.shape[0] - 1) * diff.std(axis=0, ddof=1) / math.sqrt(diff.shape[0])
        ax_diff.plot(DCA_GRID, mean, color=COLOR[method], linewidth=2, label=LABEL[method])
        ax_diff.fill_between(DCA_GRID, mean - half, mean + half, color=COLOR[method], alpha=0.18,
                             linewidth=0)
        for pt, m, h in zip(DCA_GRID, mean, half):
            rows.append({"method": f"{method} - plaintext", "threshold_probability": pt,
                         "net_benefit_mean": m, "net_benefit_sd": float("nan"),
                         "diff_ci95_half_width": h})
    ax_diff.axhline(0, color=INK, linewidth=1.0)
    ax_diff.set_xlim(0, 0.6)
    ax_diff.set_xlabel("Threshold probability", fontsize=9, color=INK)
    ax_diff.set_ylabel("Net benefit difference", fontsize=9, color=INK)
    ax_diff.set_title("(b) HE minus plaintext, 95% CI", fontsize=9, color=INK)
    ax_diff.legend(fontsize=7, frameon=False)
    style(ax_diff)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig7_decision_curve.{ext}", dpi=300)
    plt.close(fig)
    fieldnames = ["method", "threshold_probability", "net_benefit_mean", "net_benefit_sd",
                  "diff_ci95_half_width"]
    with (data_dir / "fig7_decision_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def figure_calibration(reliability, out_dir, data_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    rows = []
    for ax, version, title in ((axes[0], "raw", "(a) As trained"),
                               (axes[1], "recalibrated", "(b) After recalibration")):
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--", label="Perfect calibration")
        for method in METHODS:
            pred = np.mean([r[0] for r in reliability[(method, version)]], axis=0)
            obs = np.mean([r[1] for r in reliability[(method, version)]], axis=0)
            ax.plot(pred, obs, color=COLOR[method], linewidth=2, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=1, label=LABEL[method])
            for decile, (pv, ov) in enumerate(zip(pred, obs), start=1):
                rows.append({"version": version, "method": method, "decile": decile,
                             "mean_predicted": pv, "observed_rate": ov})
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted risk (decile mean)", fontsize=9, color=INK)
        ax.set_title(title, fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("Observed mortality", fontsize=9, color=INK)
    axes[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig8_calibration.{ext}", dpi=300)
    plt.close(fig)
    write_csv(data_dir / "fig8_calibration.csv", rows)


# --------------------------------------------------------------------------
# Comparison with ICU severity scores (PhysioNet 2012 only)
# --------------------------------------------------------------------------

def split_indices(data_path):
    """Row indices of the 80/20 split, identical to load_and_preprocess."""
    import pandas as pd
    y = pd.read_csv(data_path)["mortality"].to_numpy()
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2,
                                      random_state=SPLIT_SEED, stratify=y)
    return idx_tr, idx_te, y


def severity_scores(record_ids, outcomes_dir):
    """SAPS-I and SOFA per cohort row (NaN where the challenge records -1)."""
    import pandas as pd
    ids = pd.read_csv(record_ids)
    outcomes = pd.concat([pd.read_csv(outcomes_dir / f"Outcomes-{s}.txt") for s in "abc"])
    merged = ids.merge(outcomes, on="RecordID", how="left", validate="one_to_one")
    if len(merged) != len(ids) or merged["RecordID"].tolist() != ids["RecordID"].tolist():
        raise SystemExit("record ids and outcomes do not align")
    scores = {name: merged[name].to_numpy(dtype=float) for name in SCORES}
    for name in SCORES:
        scores[name][scores[name] < 0] = np.nan
    return scores, merged["In-hospital_death"].to_numpy()


def score_risk(score, y, idx_tr, idx_eval):
    """Logistic model of death on the score, fitted on training rows only."""
    train = idx_tr[~np.isnan(score[idx_tr])]
    model = LogisticRegression(C=1e6, max_iter=1000).fit(score[train].reshape(-1, 1), y[train])
    return model.predict_proba(score[idx_eval].reshape(-1, 1))[:, 1], {
        "intercept": float(model.intercept_[0]), "coef": float(model.coef_[0, 0]),
        "n_train": int(len(train))}


def clinical_profile(y, p):
    row = {"auroc": float(roc_auc_score(y, p)), **calibration(y, p)}
    for pt in DCA_REPORT:
        row[f"net_benefit_{int(pt * 100)}"] = net_benefit(y, p, pt)
    for pt in RISK_THRESHOLDS:
        c = confusion(y, p, pt)
        for key in ("sensitivity", "specificity", "ppv", "npv", "alerts_per_100"):
            row[f"{key}_{int(pt * 100)}"] = c[key]
    return row


def severity_comparison(runs, calibrated, data_path, y_test, record_ids, outcomes_dir,
                        tables, figures, data_dir):
    idx_tr, idx_te, y_all = split_indices(data_path)
    if not np.array_equal(y_all[idx_te].astype(int), y_test):
        raise SystemExit("split indices do not reproduce the test labels")
    scores, death = severity_scores(record_ids, outcomes_dir)
    if not np.array_equal(death, y_all.astype(int)):
        raise SystemExit("outcome file labels differ from the cohort labels")

    test_scores = {name: scores[name][idx_te] for name in SCORES}
    keep = ~np.isnan(test_scores["SAPS-I"]) & ~np.isnan(test_scores["SOFA"])
    y = y_test[keep]
    probs, fits = {}, {}
    for name in SCORES:
        probs[name], fits[name] = score_risk(scores[name], y_all, idx_tr, idx_te[keep])
    replicas = sorted(runs)
    model_probs = {m: [calibrated[(r, m)][keep] for r in replicas] for m in METHODS}

    rows = []
    for method in METHODS:
        per_rep = [clinical_profile(y, p) for p in model_probs[method]]
        entry = {"method": method, "n_patients": int(keep.sum()), "ci_source": "10 replicas"}
        for key in per_rep[0]:
            m, lo, hi = mean_ci([r[key] for r in per_rep])
            entry.update({f"{key}_mean": m, f"{key}_ci95_low": lo, f"{key}_ci95_high": hi})
        rows.append(entry)
    rng = np.random.default_rng(0)
    boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    for name in SCORES:
        prof = clinical_profile(y, probs[name])
        boot = [roc_auc_score(y[b], probs[name][b]) for b in boot_idx]
        entry = {"method": name, "n_patients": int(keep.sum()),
                 "ci_source": f"AUROC: {N_BOOT} bootstrap resamples; others: single fit"}
        for key, value in prof.items():
            entry.update({f"{key}_mean": value, f"{key}_ci95_low": float("nan"),
                          f"{key}_ci95_high": float("nan")})
        entry["auroc_ci95_low"], entry["auroc_ci95_high"] = map(float, np.percentile(boot, [2.5, 97.5]))
        rows.append(entry)
    write_csv(tables / "comparacao_escores_clinicos.csv", rows)

    # Paired bootstrap over test patients: replica-mean model AUROC minus score AUROC.
    diffs = []
    for method in ("plaintext", "he_medinfer"):
        for name in SCORES:
            values = []
            for b in boot_idx:
                model_auc = np.mean([roc_auc_score(y[b], p[b]) for p in model_probs[method]])
                values.append(model_auc - roc_auc_score(y[b], probs[name][b]))
            point = np.mean([roc_auc_score(y, p) for p in model_probs[method]]) - roc_auc_score(y, probs[name])
            lo, hi = np.percentile(values, [2.5, 97.5])
            diffs.append({"comparison": f"{method} - {name}", "auroc_diff": float(point),
                          "ci95_low": float(lo), "ci95_high": float(hi),
                          "bootstrap_share_le_0": float(np.mean(np.array(values) <= 0)),
                          "n_patients": int(keep.sum()), "n_bootstrap": N_BOOT})
        print(f"bootstrap {method}: done")
    write_csv(tables / "comparacao_escores_auroc_bootstrap.csv", diffs)
    (tables / "escores_modelo_logistico.json").write_text(json.dumps(
        {"fits": fits, "test_patients_total": int(len(y_test)), "test_patients_with_both_scores": int(keep.sum()),
         "excluded_missing_score": int((~keep).sum())}, indent=2))

    # Decision curves on the same patients.
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    data_rows = []
    for method in ("plaintext", "he_medinfer"):
        curve = np.mean([[net_benefit(y, p, pt) for pt in DCA_GRID] for p in model_probs[method]], axis=0)
        ax.plot(DCA_GRID, curve, color=COLOR[method], linewidth=2, label=LABEL[method])
        data_rows += [{"method": method, "threshold_probability": pt, "net_benefit": v}
                      for pt, v in zip(DCA_GRID, curve)]
    for name in SCORES:
        curve = [net_benefit(y, probs[name], pt) for pt in DCA_GRID]
        ax.plot(DCA_GRID, curve, color=SCORE_COLOR[name], linestyle=SCORE_STYLE[name],
                linewidth=1.8, label=f"{name} (logistic)")
        data_rows += [{"method": name, "threshold_probability": pt, "net_benefit": v}
                      for pt, v in zip(DCA_GRID, curve)]
    prevalence = y.mean()
    ax.plot(DCA_GRID, [treat_all(prevalence, pt) for pt in DCA_GRID], color=INK2, linewidth=1.0,
            linestyle="--", label="Treat all")
    ax.axhline(0, color=INK, linewidth=1.0, label="Treat none")
    ax.set_ylim(-0.02, prevalence + 0.01)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Threshold probability", fontsize=9, color=INK)
    ax.set_ylabel("Net benefit", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"fig9_decision_curve_vs_scores.{ext}", dpi=300)
    plt.close(fig)
    write_csv(data_dir / "fig9_decision_curve_vs_scores.csv", data_rows)
    return rows, diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--physionet2012", action="store_true",
                        help="analyse the PhysioNet 2012 campaign and compare with SAPS-I/SOFA")
    args = parser.parse_args()
    campaign, out, data_path = CAMPAIGN, OUT, DATA
    if args.physionet2012:
        campaign, out, data_path = PHYSIONET["campaign"], PHYSIONET["out"], PHYSIONET["data"]

    runs = load_runs(campaign)
    checks, calib, dca, ops, curves, reliability, prevalence, calibrated = evaluate(runs, data_path)

    tables = out / "tabelas"
    figures = out / "figuras"
    data = out / "dados_dos_graficos"
    for d in (tables, figures, data):
        d.mkdir(parents=True, exist_ok=True)

    write_csv(tables / "verificacoes_consistencia.csv", checks)
    write_csv(tables / "calibracao_por_replica.csv", calib)
    write_csv(tables / "calibracao_resumo.csv", summarize(
        calib, ("method", "version"),
        ("brier", "ece", "calibration_in_the_large", "calibration_slope", "observed_expected")))
    write_csv(tables / "net_benefit_por_replica.csv", dca)
    write_csv(tables / "net_benefit_resumo.csv", summarize(
        dca, ("method", "version", "threshold_probability"), ("net_benefit", "treat_all")))
    write_csv(tables / "net_benefit_diferenca_pareada.csv", paired_differences(
        [r for r in dca if r["version"] == "recalibrated"], ("threshold_probability",), "net_benefit"))
    write_csv(tables / "pontos_de_operacao_por_replica.csv", ops)
    write_csv(tables / "pontos_de_operacao_resumo.csv", summarize(
        ops, ("method", "rule"),
        ("threshold", "sensitivity", "specificity", "ppv", "npv", "alerts_per_100",
         "number_needed_to_evaluate")))
    write_csv(tables / "pontos_de_operacao_diferenca_pareada.csv",
              paired_differences(ops, ("rule",), "sensitivity")
              + paired_differences(ops, ("rule",), "specificity"))

    figure_dca(curves, prevalence, figures, data)
    figure_calibration(reliability, figures, data)
    if args.physionet2012:
        severity_comparison(runs, calibrated, data_path,
                            next(iter(runs.values()))["plaintext"]["label"],
                            PHYSIONET["record_ids"], PHYSIONET["outcomes"], tables, figures, data)

    worst = {
        "campaign": str(campaign),
        "data": str(data_path),
        "plaintext_vs_checkpoint": max(c["plaintext_max_abs_diff_vs_checkpoint"] for c in checks),
        "he_medinfer_vs_cleartext": max(c["he_medinfer_he_vs_cleartext_max_abs_diff"] for c in checks),
        "he_degree3_vs_cleartext": max(c["he_degree3_he_vs_cleartext_max_abs_diff"] for c in checks),
        "auroc_recompute_gap": max(abs(c[f"{m}_cleartext_auroc_recomputed"] - c[f"{m}_cleartext_auroc_stored"])
                                   for c in checks for m in DEGREE),
        "labels_match": all(c["labels_match_cohort"] for c in checks),
    }
    (tables / "verificacoes_resumo.json").write_text(json.dumps(worst, indent=2))
    print(json.dumps(worst, indent=2))


if __name__ == "__main__":
    main()
