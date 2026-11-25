"""M1d: clinical-utility evaluation of the JBHI campaign (approximation-aware networks).

Same analyses and rules as scripts/clinical_utility.py (calibration raw and after
Platt recalibration fitted on each replica's validation split, decision curves,
operating points, comparison with SAPS-I/SOFA on the same test patients), applied
to the M1 campaign (runs_m1/):

  plaintext                    ReLU reference network
  relu_swap_poly7_cleartext    the same weights with the degree-7 polynomial swapped in
                               after training (= what the 2026-11-17 campaign encrypted)
  he_aat7, he_aat3             approximation-aware networks under CKKS

Validation substitutes: plaintext -> reference checkpoint; swap -> reference
checkpoint with the polynomial; he_aat{d} -> its own checkpoint (stored with the
aat{d}_cleartext run) with the polynomial, i.e. the function the circuit computes.
The script checks that substitution against the stored HE probabilities first.

    python scripts/clinical_utility_m1.py [--runs-dir ...] [--out ...]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clinical_utility as cu  # noqa: E402
from src.datagen.preprocessing import load_and_preprocess  # noqa: E402
from src.models import ClinicalMLP  # noqa: E402

RUNS = Path("data/results/cluster_raw/jbhi_m1_2026-11/runs_m1")
OUT = Path("data/results/m1_jbhi/avaliacao_clinica")
DATA = Path("data/processed/physionet2012.csv")
RECORD_IDS = Path("data/processed/physionet2012_record_ids.csv")
OUTCOMES = Path("data/raw/physionet2012")

METHODS = ("plaintext", "relu_swap_poly7_cleartext", "he_aat7", "he_aat3")
COMPARED = METHODS[1:]
LABEL = {"plaintext": "Plaintext MLP (ReLU)",
         "relu_swap_poly7_cleartext": "Post-training swap, degree 7",
         "he_aat7": "M1 under CKKS, degree 7", "he_aat3": "M1 under CKKS, degree 3"}
COLOR = {"plaintext": "#2a78d6", "relu_swap_poly7_cleartext": "#9a9893",
         "he_aat7": "#eb6834", "he_aat3": "#1baf7a"}


def load_runs(runs_dir):
    runs = {}
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        metrics = json.loads(path.read_text())
        rows = np.genfromtxt(path.parent / "predictions.csv", delimiter=",", names=True)
        runs.setdefault(metrics["replica_id"], {})[metrics["method"]] = {
            "dir": path.parent, "metrics": metrics,
            "label": rows["label"].astype(int), "prob": rows["probability"].astype(float)}
    for replica, methods in runs.items():
        missing = (set(METHODS) | {"aat7_cleartext", "aat3_cleartext"}) - set(methods)
        if missing:
            raise SystemExit(f"{replica} lacks {missing}")
    if len(runs) != 10:
        raise SystemExit(f"expected 10 replicas, found {len(runs)}")
    return dict(sorted(runs.items()))


def _model(path, in_dim):
    model = ClinicalMLP(in_dim=in_dim)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def evaluate(runs, data_path):
    X_train, X_test, y_train, y_test, _ = load_and_preprocess(str(data_path), seed=cu.SPLIT_SEED)
    y_test = np.asarray(y_test).astype(int)
    checks, calib_rows, dca_rows, op_rows, curves, reliability, calibrated = [], [], [], [], {}, {}, {}
    for replica, m in runs.items():
        seed = m["plaintext"]["metrics"]["train_seed"]
        _, X_val, _, y_val = train_test_split(X_train, y_train, test_size=cu.VALIDATION_FRACTION,
                                              random_state=seed, stratify=y_train)
        y_val = np.asarray(y_val).astype(int)
        ref = _model(m["plaintext"]["dir"] / "checkpoint.pt", X_train.shape[1])
        aat = {d: _model(m[f"aat{d}_cleartext"]["dir"] / "checkpoint.pt", X_train.shape[1])
               for d in (7, 3)}
        test_sub = {"plaintext": cu.plaintext_probs(ref, X_test),
                    "relu_swap_poly7_cleartext": cu.polynomial_probs(ref, X_test, 7),
                    "he_aat7": cu.polynomial_probs(aat[7], X_test, 7),
                    "he_aat3": cu.polynomial_probs(aat[3], X_test, 3)}
        val = {"plaintext": cu.plaintext_probs(ref, X_val),
               "relu_swap_poly7_cleartext": cu.polynomial_probs(ref, X_val, 7),
               "he_aat7": cu.polynomial_probs(aat[7], X_val, 7),
               "he_aat3": cu.polynomial_probs(aat[3], X_val, 3)}
        check = {"replica": replica, "train_seed": seed,
                 "labels_match_cohort": all(np.array_equal(m[k]["label"], y_test) for k in METHODS)}
        for k in METHODS:
            check[f"{k}_max_abs_diff_vs_substitute"] = float(np.max(np.abs(m[k]["prob"] - test_sub[k])))
        checks.append(check)

        for k in METHODS:
            a, b = cu.fit_recalibration(val[k], y_val)
            p_raw = m[k]["prob"]
            p_cal = cu.apply_recalibration(p_raw, a, b)
            p_val_cal = cu.apply_recalibration(val[k], a, b)
            calibrated[(replica, k)] = p_cal
            for version, p in (("raw", p_raw), ("recalibrated", p_cal)):
                calib_rows.append({"replica": replica, "method": k, "version": version,
                                   "recal_intercept": a, "recal_slope": b, **cu.calibration(y_test, p)})
                nb = [cu.net_benefit(y_test, p, pt) for pt in cu.DCA_GRID]
                curves.setdefault((k, version), []).append(nb)
                for pt, value in zip(cu.DCA_GRID, nb):
                    if pt in cu.DCA_REPORT:
                        dca_rows.append({"replica": replica, "method": k, "version": version,
                                         "threshold_probability": pt, "net_benefit": value,
                                         "treat_all": cu.treat_all(y_test.mean(), pt)})
                order = np.argsort(p)
                bins = np.array_split(order, 10)
                reliability.setdefault((k, version), []).append(
                    ([float(p[i].mean()) for i in bins], [float(y_test[i].mean()) for i in bins]))
            for pt in cu.RISK_THRESHOLDS:
                op_rows.append({"replica": replica, "method": k,
                                "rule": f"risco recalibrado >= {pt:.2f}",
                                **cu.confusion(y_test, p_cal, pt)})
            for kind, target in cu.TARGETS:
                t = cu.threshold_for_target(y_val, p_val_cal, kind, target)
                op_rows.append({"replica": replica, "method": k,
                                "rule": f"{kind} >= {target:.2f} na validacao",
                                **cu.confusion(y_test, p_cal, t)})
        print(f"{replica}: done", flush=True)
    return checks, calib_rows, dca_rows, op_rows, curves, reliability, y_test, calibrated


def paired_differences(rows, keys, metric):
    index = {(r["replica"], r["method"]) + tuple(r[k] for k in keys): r[metric] for r in rows}
    replicas = sorted({r["replica"] for r in rows})
    out = []
    for method in COMPARED:
        for ctx in sorted({tuple(r[k] for k in keys) for r in rows}):
            diffs = [index[(rep, method) + ctx] - index[(rep, "plaintext") + ctx] for rep in replicas]
            mean, lo, hi = cu.mean_ci(diffs)
            out.append({"comparison": f"{method} - plaintext", **dict(zip(keys, ctx)),
                        "metric": metric, "diff_mean": mean, "diff_ci95_low": lo, "diff_ci95_high": hi})
    return out


def figure_dca(curves, prevalence, figures, data_dir):
    plt = cu.plt
    fig, (ax, ax_diff) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rows = []
    for k in METHODS:
        mean = np.array(curves[(k, "recalibrated")]).mean(axis=0)
        ax.plot(cu.DCA_GRID, mean, color=COLOR[k], linewidth=2, label=LABEL[k])
        rows += [{"method": k, "threshold_probability": pt, "net_benefit_mean": v}
                 for pt, v in zip(cu.DCA_GRID, mean)]
    ax.plot(cu.DCA_GRID, [cu.treat_all(prevalence, pt) for pt in cu.DCA_GRID], color=cu.INK2,
            linewidth=1.2, linestyle="--", label="Treat all")
    ax.axhline(0, color=cu.INK, linewidth=1.0, label="Treat none")
    ax.set_ylim(-0.02, prevalence + 0.01)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Threshold probability", fontsize=9, color=cu.INK)
    ax.set_ylabel("Net benefit", fontsize=9, color=cu.INK)
    ax.set_title("(a) Decision curve, recalibrated", fontsize=9, color=cu.INK)
    ax.legend(fontsize=6.5, frameon=False)
    cu.style(ax)
    plain = np.array(curves[("plaintext", "recalibrated")])
    for k in COMPARED:
        diff = np.array(curves[(k, "recalibrated")]) - plain
        mean = diff.mean(axis=0)
        half = stats.t.ppf(0.975, diff.shape[0] - 1) * diff.std(axis=0, ddof=1) / math.sqrt(diff.shape[0])
        ax_diff.plot(cu.DCA_GRID, mean, color=COLOR[k], linewidth=2, label=LABEL[k])
        ax_diff.fill_between(cu.DCA_GRID, mean - half, mean + half, color=COLOR[k], alpha=0.18,
                             linewidth=0)
        rows += [{"method": f"{k} - plaintext", "threshold_probability": pt, "net_benefit_mean": v,
                  "diff_ci95_half_width": h} for pt, v, h in zip(cu.DCA_GRID, mean, half)]
    ax_diff.axhline(0, color=cu.INK, linewidth=1.0)
    ax_diff.set_xlim(0, 0.6)
    ax_diff.set_xlabel("Threshold probability", fontsize=9, color=cu.INK)
    ax_diff.set_ylabel("Net benefit difference", fontsize=9, color=cu.INK)
    ax_diff.set_title("(b) Minus plaintext, 95% CI", fontsize=9, color=cu.INK)
    ax_diff.legend(fontsize=6.5, frameon=False)
    cu.style(ax_diff)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"fig_m1_decision_curve.{ext}", dpi=300)
    plt.close(fig)
    cu.write_csv(data_dir / "fig_m1_decision_curve.csv",
                 [dict({"diff_ci95_half_width": ""}, **r) for r in rows])


def figure_calibration(reliability, figures, data_dir):
    plt = cu.plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    rows = []
    for ax, version, title in ((axes[0], "raw", "(a) As trained"),
                               (axes[1], "recalibrated", "(b) After recalibration")):
        ax.plot([0, 1], [0, 1], color=cu.INK2, linewidth=1, linestyle="--", label="Perfect calibration")
        for k in METHODS:
            pred = np.mean([r[0] for r in reliability[(k, version)]], axis=0)
            obs = np.mean([r[1] for r in reliability[(k, version)]], axis=0)
            ax.plot(pred, obs, color=COLOR[k], linewidth=2, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=1, label=LABEL[k])
            rows += [{"version": version, "method": k, "decile": i + 1, "mean_predicted": pv,
                      "observed_rate": ov} for i, (pv, ov) in enumerate(zip(pred, obs))]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted risk (decile mean)", fontsize=9, color=cu.INK)
        ax.set_title(title, fontsize=9, color=cu.INK)
        cu.style(ax)
    axes[0].set_ylabel("Observed mortality", fontsize=9, color=cu.INK)
    axes[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"fig_m1_calibration.{ext}", dpi=300)
    plt.close(fig)
    cu.write_csv(data_dir / "fig_m1_calibration.csv", rows)


def scores_comparison(runs, calibrated, data_path, y_test, tables):
    idx_tr, idx_te, y_all = cu.split_indices(data_path)
    if not np.array_equal(y_all[idx_te].astype(int), y_test):
        raise SystemExit("split indices do not reproduce the test labels")
    scores, death = cu.severity_scores(RECORD_IDS, OUTCOMES)
    if not np.array_equal(death, y_all.astype(int)):
        raise SystemExit("outcome labels differ from the cohort labels")
    keep = ~np.isnan(scores["SAPS-I"][idx_te]) & ~np.isnan(scores["SOFA"][idx_te])
    y = y_test[keep]
    probs = {name: cu.score_risk(scores[name], y_all, idx_tr, idx_te[keep])[0] for name in cu.SCORES}
    replicas = sorted(runs)
    model_probs = {k: [calibrated[(r, k)][keep] for r in replicas] for k in METHODS}
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(cu.N_BOOT)]
    rows = []
    for k in ("plaintext", "he_aat7"):
        for name in cu.SCORES:
            values = [np.mean([roc_auc_score(y[b], p[b]) for p in model_probs[k]])
                      - roc_auc_score(y[b], probs[name][b]) for b in boot]
            point = np.mean([roc_auc_score(y, p) for p in model_probs[k]]) - roc_auc_score(y, probs[name])
            lo, hi = np.percentile(values, [2.5, 97.5])
            rows.append({"comparison": f"{k} - {name}", "auroc_diff": float(point),
                         "ci95_low": float(lo), "ci95_high": float(hi),
                         "n_patients": int(keep.sum()), "n_bootstrap": cu.N_BOOT})
    for name in cu.SCORES:
        rows.append({"comparison": f"{name} AUROC", "auroc_diff": float(roc_auc_score(y, probs[name])),
                     "ci95_low": float("nan"), "ci95_high": float("nan"),
                     "n_patients": int(keep.sum()), "n_bootstrap": 0})
    cu.write_csv(tables / "comparacao_escores_auroc_bootstrap.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    runs = load_runs(args.runs_dir)
    checks, calib, dca, ops, curves, reliability, y_test, calibrated = evaluate(runs, args.data)
    tables, figures, data_dir = (args.out / d for d in ("tabelas", "figuras", "dados_dos_graficos"))
    for d in (tables, figures, data_dir):
        d.mkdir(parents=True, exist_ok=True)
    cu.write_csv(tables / "verificacoes_consistencia.csv", checks)
    cu.write_csv(tables / "calibracao_por_replica.csv", calib)
    cu.write_csv(tables / "calibracao_resumo.csv", cu.summarize(
        calib, ("method", "version"),
        ("brier", "ece", "calibration_in_the_large", "calibration_slope", "observed_expected")))
    cu.write_csv(tables / "net_benefit_resumo.csv", cu.summarize(
        dca, ("method", "version", "threshold_probability"), ("net_benefit", "treat_all")))
    cu.write_csv(tables / "net_benefit_diferenca_pareada.csv", paired_differences(
        [r for r in dca if r["version"] == "recalibrated"], ("threshold_probability",), "net_benefit"))
    cu.write_csv(tables / "pontos_de_operacao_resumo.csv", cu.summarize(
        ops, ("method", "rule"),
        ("threshold", "sensitivity", "specificity", "ppv", "npv", "alerts_per_100")))
    cu.write_csv(tables / "pontos_de_operacao_diferenca_pareada.csv",
                 paired_differences(ops, ("rule",), "sensitivity")
                 + paired_differences(ops, ("rule",), "specificity"))
    figure_dca(curves, y_test.mean(), figures, data_dir)
    figure_calibration(reliability, figures, data_dir)
    scores_comparison(runs, calibrated, args.data, y_test, tables)
    worst = {k: max(c[f"{k}_max_abs_diff_vs_substitute"] for c in checks) for k in METHODS}
    worst["labels_match"] = all(c["labels_match_cohort"] for c in checks)
    (tables / "verificacoes_resumo.json").write_text(json.dumps(worst, indent=2))
    print(json.dumps(worst, indent=2))


if __name__ == "__main__":
    main()
