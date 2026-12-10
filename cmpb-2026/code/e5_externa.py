"""E5 (PROTOCOLO.md): recalibração local no eICU e fluxo de exclusão da coorte, sem treino novo.

1. Fluxo: conta, passo a passo, os critérios de scripts/build_eicu_demo_cohort.py (Artigo 14) sobre
   data/raw/eicu_demo/patient.csv.gz, na mesma ordem lógica, sem gerar coorte.
2. Recalibração: com as probabilidades de E1 (resultados/e1_e2/seed*.npz) no eICU, para cada braço, método e
   semente: (a) Platt transportado do PhysioNet (ajustado na validação da semente); (b) Platt reajustado no eICU por
   validação cruzada estratificada de 10 dobras (fora da dobra); (c) só intercepto reajustado (inclinação 1) por
   10 dobras. Métricas: O/E, calibração-no-geral, inclinação, ECE, NB a 10%. Médias sobre as sementes; IC 95% por
   bootstrap estratificado de pacientes (2.000; semente 20261209) com as predições das 10 sementes juntas.

    python3 experimentos_cmpb/e5_externa.py
"""
import glob

import comum as C

np = C.np
pd = C.pd
cu = C.cu
OUT = C.RES / "e5"
N_BOOT, BOOT_SEED = 2000, 20261209
METHODS = ("relu", "swap7", "m1_7", "gbdt", "gbdt_nativo")
ARMS = ("original", "isolado")


def fluxo():
    p = pd.read_csv(C.EICU_PATIENT)
    age = pd.to_numeric(p["age"].replace("> 89", "90"), errors="coerce")
    steps = [("estadas no demo", np.ones(len(p), bool)),
             ("idade >= 16 anos", (age >= 16).values),
             ("primeira estada na UTI (unitvisitnumber == 1)", (p["unitvisitnumber"] == 1).values),
             ("estada na UTI >= 48 h", (p["unitdischargeoffset"] >= 48 * 60).values),
             ("status de alta hospitalar conhecido", p["hospitaldischargestatus"].isin(["Alive", "Expired"]).values)]
    keep = np.ones(len(p), bool)
    rows = []
    for name, mask in steps:
        before = int(keep.sum())
        keep &= mask
        rows.append({"passo": name, "restam": int(keep.sum()), "excluidas": before - int(keep.sum())})
    final = p[keep]
    rows.append({"passo": "hospitais na coorte final", "restam": int(final["hospitalid"].nunique()), "excluidas": None})
    rows.append({"passo": "óbitos na coorte final",
                 "restam": int((final["hospitaldischargestatus"] == "Expired").sum()), "excluidas": None})
    return rows


def cv_recal(y, p, intercept_only, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    out = np.empty_like(p)
    lp = cu.logit(p)
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(lp, y):
        if intercept_only:
            from scipy import optimize
            a = optimize.brentq(lambda a: np.sum(y[tr] - 1 / (1 + np.exp(-(a + lp[tr])))), -20, 20)
            out[te] = 1 / (1 + np.exp(-(a + lp[te])))
        else:
            m = LogisticRegression(C=1e6, max_iter=1000).fit(lp[tr].reshape(-1, 1), y[tr])
            out[te] = m.predict_proba(lp[te].reshape(-1, 1))[:, 1]
    return out


def fast_auc(y, p):
    """AUROC pela estatística de Mann-Whitney com postos médios (igual a roc_auc_score)."""
    from scipy.stats import rankdata
    r = rankdata(p)
    npos = int(y.sum())
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


def metrics(y, p):
    c = cu.calibration(y, p)
    return {"auroc": float(C.roc_auc_score(y, p)), "oe": c["observed_expected"],
            "citl": c["calibration_in_the_large"], "slope": c["calibration_slope"], "ece": c["ece"],
            "nb10": float(cu.net_benefit(y, p, 0.10)), "mean_risk": c["mean_predicted_risk"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    flow = fluxo()
    files = sorted(glob.glob(str(C.RES / "e1_e2/seed*.npz")))
    assert len(files) == 10, f"E1 incompleto: {len(files)} sementes"
    data = [np.load(f) for f in files]
    y = data[0]["y_ext"].astype(int)
    preds = {}  # (arm, method, versao) -> lista de 10 vetores
    for k, z in enumerate(data):
        seed = int(files[k].split("seed")[-1].split(".")[0])
        for arm in ARMS:
            yv = z[f"{arm}__y_val"].astype(int)
            for m in METHODS:
                a, b = cu.fit_recalibration(z[f"{arm}__{m}__val"], yv)
                pe = z[f"{arm}__{m}__ext"]
                preds.setdefault((arm, m, "transportada"), []).append(cu.apply_recalibration(pe, a, b))
                preds.setdefault((arm, m, "local_platt_cv10"), []).append(cv_recal(y, pe, False, seed))
                preds.setdefault((arm, m, "local_intercepto_cv10"), []).append(cv_recal(y, pe, True, seed))
    rng = np.random.default_rng(BOOT_SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(N_BOOT)]
    rows = []
    for (arm, m, v), P in preds.items():
        with_ci = arm == "isolado"
        point = {k: float(np.mean([metrics(y, p)[k] for p in P])) for k in ("auroc", "oe", "citl", "slope", "ece", "nb10", "mean_risk")}
        bs = {k: [] for k in ("oe", "nb10", "auroc")}
        for idx in (boots if with_ci else []):
            yy = y[idx]
            bs["oe"].append(np.mean([yy.mean() / p[idx].mean() for p in P]))
            bs["nb10"].append(np.mean([cu.net_benefit(yy, p[idx], 0.10) for p in P]))
            bs["auroc"].append(np.mean([fast_auc(yy, p[idx]) for p in P]))
        row = {"braco": arm, "metodo": m, "recalibracao": v, **point}
        for k, vals in bs.items():
            row[f"{k}_ic95"] = ([float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
                                if vals else None)
        rows.append(row)
        print(f"{arm:8s} {m:12s} {v:22s} AUROC {point['auroc']:.3f} O/E {point['oe']:.2f} "
              f"slope {point['slope']:.2f} NB10 {point['nb10']:.3f}", flush=True)
    # diferenças pareadas de AUROC no eICU (bootstrap de pacientes, sementes juntas)
    diffs = []
    for arm in ARMS:
        for a, b in (("m1_7", "relu"), ("m1_7", "swap7"), ("gbdt_nativo", "relu"), ("gbdt_nativo", "m1_7"),
                     ("gbdt", "relu")):
            Pa, Pb = preds[(arm, a, "transportada")], preds[(arm, b, "transportada")]
            point = float(np.mean([C.roc_auc_score(y, pa) - C.roc_auc_score(y, pb) for pa, pb in zip(Pa, Pb)]))
            vals = [np.mean([fast_auc(y[i], pa[i]) - fast_auc(y[i], pb[i]) for pa, pb in zip(Pa, Pb)])
                    for i in boots]
            diffs.append({"braco": arm, "contraste": f"{a} - {b}", "media": point,
                          "ic95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]})
    C.write_json(OUT / "e5_externa.json", {"fluxo_eicu_demo": flow, "n": int(len(y)), "obitos": int(y.sum()),
                                           "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "metricas": rows,
                                           "diferencas_auroc": diffs, "versions": C.versions()})


if __name__ == "__main__":
    main()
