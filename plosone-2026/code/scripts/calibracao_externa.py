"""W5 (revisão 06): calibração e benefício líquido na validação externa (eICU-CRD Demo).

Lê as predições externas já salvas (data/results/m2_externa/<coorte>/predicoes_externas.npz):
probabilidades das 10 réplicas com a recalibração de Platt transportada do PhysioNet (cal_*).
Nada é reajustado no eICU. Para cada método: razão observado/esperado, calibração-no-geral
(intercepto com logit como offset), inclinação, ECE, Brier e benefício líquido a 10/20/30%,
média das 10 réplicas com IC 95% por bootstrap de pacientes (estratificado, 2.000 reamostras,
predições de todas as réplicas mantidas juntas); diferença pareada de benefício líquido em
relação à ReLU. Exploratório, pós-revisão.

    python3 scripts/calibracao_externa.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clinical_utility as cu  # noqa: E402

COHORTS = {"eicu_demo": "≥ 48 h", "eicu_demo_min24h": "≥ 24 h"}
METHODS = ("plaintext", "relu_swap_poly7_cleartext", "aat7", "aat3")
THRESHOLDS = (0.10, 0.20, 0.30)
N_BOOT = 2000
SEED = 20261125
BASE = Path("data/results/m2_externa")


def metrics(y, p):
    c = cu.calibration(y, p)
    row = {"observed_expected": c["observed_expected"], "calibration_in_the_large": c["calibration_in_the_large"],
           "calibration_slope": c["calibration_slope"], "ece": c["ece"], "brier": c["brier"],
           "mean_predicted_risk": c["mean_predicted_risk"]}
    for t in THRESHOLDS:
        row[f"nb_{int(t * 100)}"] = cu.net_benefit(y, p, t)
    return row


def seed_mean(y, P, idx):
    rows = [metrics(y[idx], p[idx]) for p in P]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    out = {}
    csv_rows = []
    for cohort, label in COHORTS.items():
        d = np.load(BASE / cohort / "predicoes_externas.npz")
        y = d["y"].astype(int)
        probs = {m: d[f"cal_{m}"] for m in METHODS}
        rng = np.random.default_rng(SEED)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(N_BOOT)]
        full = np.arange(len(y))
        res = {"n": int(len(y)), "deaths": int(y.sum()), "prevalence": float(y.mean()),
               "treat_all_nb": {str(t): cu.treat_all(y.mean(), t) for t in THRESHOLDS}, "methods": {}, "paired_nb": {}}
        boot_cache = {m: [seed_mean(y, probs[m], b) for b in boots] for m in METHODS}
        for m in METHODS:
            point = seed_mean(y, probs[m], full)
            ci = {k: [float(np.percentile([b[k] for b in boot_cache[m]], 2.5)),
                      float(np.percentile([b[k] for b in boot_cache[m]], 97.5))] for k in point}
            res["methods"][m] = {"point": point, "ci95": ci}
            csv_rows.append({"coorte": label, "metodo": m, **{k: f"{v:.4f}" for k, v in point.items()}})
        for m in METHODS[1:]:
            res["paired_nb"][f"{m} - plaintext"] = {}
            for t in THRESHOLDS:
                k = f"nb_{int(t * 100)}"
                diffs = [a[k] - b[k] for a, b in zip(boot_cache[m], boot_cache["plaintext"])]
                pt = res["methods"][m]["point"][k] - res["methods"]["plaintext"]["point"][k]
                res["paired_nb"][f"{m} - plaintext"][k] = {
                    "diff": float(pt), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        out[cohort] = res
        print(f"{label}: n={res['n']} óbitos={res['deaths']}")
        for m in METHODS:
            p = res["methods"][m]["point"]
            print(f"  {m:28s} O/E {p['observed_expected']:.3f} CITL {p['calibration_in_the_large']:+.3f} "
                  f"slope {p['calibration_slope']:.3f} ECE {p['ece']:.3f} NB10 {p['nb_10']:.4f} NB20 {p['nb_20']:.4f}")
    dest = BASE / "calibracao_externa"
    dest.mkdir(exist_ok=True)
    (dest / "calibracao_externa.json").write_text(json.dumps(
        {"n_boot": N_BOOT, "rng_seed": SEED, "recalibration": "Platt transported from PhysioNet validation",
         "cohorts": out}, indent=1) + "\n")
    with open(dest / "calibracao_externa.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows)


if __name__ == "__main__":
    main()
