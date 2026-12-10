"""Agrega E1-E5 (PROTOCOLO.md) em resultados/resumo.json e resultados/RESUMO.md. Só lê resultados/.

    python3 experimentos_cmpb/analise.py
"""
import glob
import json

import comum as C

np = C.np
cu = C.cu
sp = C.sp
R = C.RES
LABEL = {"relu": "ReLU (claro)", "swap7": "troca pós-treino g7", "m1_7": "M1 g7", "gbdt": "GBDT, mesmas entradas",
         "gbdt_nativo": "GBDT nativo (brutas)"}


def tci(v):
    v = np.asarray(v, float)
    h = float(C.sp.stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - h), float(v.mean() + h)], "sd": float(v.std(ddof=1)),
            "n": int(len(v))}


def contrast(d):
    c = sp.contrast(d)
    return {k: c[k] for k in ("n", "mean", "sd", "ci95_t", "p_signflip", "n_positive", "n_negative")} | {
        "loo_min": min(c["leave_one_seed_out_means"]), "loo_max": max(c["leave_one_seed_out_means"])}


def clin(y_val, p_val, y, p):
    a, b = cu.fit_recalibration(p_val, y_val)
    pc = cu.apply_recalibration(p, a, b)
    cal = cu.calibration(y, pc)
    op = cu.confusion(y, pc, 0.10)
    return {"ece": cal["ece"], "slope": cal["calibration_slope"], "nb10": float(cu.net_benefit(y, pc, 0.10)),
            "sens10": op["sensitivity"], "spec10": op["specificity"]}


def e1e2():
    js = {int(f.split("seed")[-1][:-5]): json.loads(open(f).read()) for f in glob.glob(str(R / "e1_e2/seed*.json"))}
    zs = {s: np.load(R / f"e1_e2/seed{s}.npz") for s in js}
    seeds = sorted(js)
    out = {"seeds": seeds, "arms": {}}
    for arm in ("original", "isolado"):
        A = {m: {sp_: np.array([js[s]["arms"][arm]["auroc"][m][sp_] for s in seeds]) for sp_ in ("test", "ext")}
             for m in LABEL}
        clinical = {m: [clin(zs[s][f"{arm}__y_val"], zs[s][f"{arm}__{m}__val"], zs[s]["y_test"],
                             zs[s][f"{arm}__{m}__test"]) for s in seeds] for m in LABEL}
        res = {"auroc_test": {m: tci(A[m]["test"]) for m in LABEL},
               "auroc_ext_media": {m: float(A[m]["ext"].mean()) for m in LABEL},
               "clinico_test": {m: {k: float(np.mean([c[k] for c in clinical[m]])) for k in clinical[m][0]}
                                for m in LABEL},
               "contrastes_test": {}, "contrastes_nb10": {}}
        for a, b in (("m1_7", "relu"), ("swap7", "relu"), ("m1_7", "swap7"), ("gbdt", "relu"),
                     ("gbdt_nativo", "relu"), ("gbdt_nativo", "m1_7"), ("gbdt", "m1_7"), ("gbdt_nativo", "gbdt")):
            res["contrastes_test"][f"{a} - {b}"] = contrast(A[a]["test"] - A[b]["test"])
            res["contrastes_nb10"][f"{a} - {b}"] = contrast(
                np.array([c["nb10"] for c in clinical[a]]) - np.array([c["nb10"] for c in clinical[b]]))
        res["gbdt_nativo_config"] = [js[s]["arms"][arm]["meta"]["gbdt_nativo"]["selected"] for s in seeds]
        res["m1_selecao"] = [js[s]["arms"][arm]["meta"]["m1_7"]["selected"] for s in seeds]
        out["arms"][arm] = res
    ctrl = {s: js[s].get("controle_sensibilidade_preproc") for s in seeds}
    difs = [abs(v["dif"]) for c in ctrl.values() if c for arm in c.values() for v in arm.values()]
    out["controle_reproducao"] = {"max_abs_dif_auroc_teste": float(max(difs)) if difs else None,
                                  "n_comparacoes": len(difs), "por_semente": ctrl}
    # subgrupos (braço isolado), teste do PhysioNet
    df, _, _ = C.load_frames()
    _, _, X_te_df, _, y_te = C.outer_split(df, C.CAMPAIGN_SPLIT)
    groups = {"feminino": X_te_df["sex_male"].values == 0, "masculino": X_te_df["sex_male"].values == 1,
              "idade < 65": X_te_df["age"].values < 65, "idade >= 65": X_te_df["age"].values >= 65}
    sub = {}
    for g, mask in groups.items():
        yy = y_te[mask]
        sub[g] = {"n": int(mask.sum()), "obitos": int(yy.sum())}
        for m in ("relu", "m1_7", "gbdt_nativo"):
            sub[g][m] = float(np.mean([C.roc_auc_score(yy, zs[s][f"isolado__{m}__test"][mask]) for s in seeds]))
    out["subgrupos_isolado"] = sub
    return out


def e3():
    js = [json.loads(open(f).read()) for f in sorted(glob.glob(str(R / "e3/split*.json")))]
    if not js:
        return None
    M = ("relu", "swap7", "m1_7", "gbdt_nativo")
    A = {m: np.array([j["auroc"][m]["test"] for j in js]) for m in M}
    out = {"n_particoes": len(js), "auroc_test": {m: tci(A[m]) for m in M}, "contrastes": {}}
    for a, b in (("m1_7", "relu"), ("swap7", "relu"), ("m1_7", "swap7"), ("gbdt_nativo", "relu"),
                 ("gbdt_nativo", "m1_7")):
        out["contrastes"][f"{a} - {b}"] = contrast(A[a] - A[b])
    return out


def e4():
    js = {int(f.split("seed")[-1][:-5]): json.loads(open(f).read()) for f in glob.glob(str(R / "e4/seed*.json"))}
    if not js:
        return None
    seeds = sorted(js)
    relu = np.array([js[s]["relu"]["test_auroc"] for s in seeds])
    out = {"seeds": seeds, "relu_test": tci(relu), "variantes": {}}
    names = list(js[seeds[0]]["variants"])
    ref_m1 = np.array([js[s]["variants"]["cheb_a5"]["m1"]["test_auroc"] for s in seeds])
    for n in names:
        V = [js[s]["variants"][n] for s in seeds]
        sw = np.array([v["swap"]["test_auroc"] for v in V])
        m1 = np.array([v["m1"]["test_auroc"] for v in V])
        out["variantes"][n] = {
            "dominio": V[0]["domain"], "erro_aprox": V[0]["approx_error"],
            "erro_aprox_usado_media": {k: float(np.mean([v["m1"]["approx_error_used"][k] for v in V])) for k in ("linf", "rmse")},
            "troca_test": tci(sw), "m1_test": tci(m1),
            "troca_menos_relu": contrast(sw - relu), "m1_menos_relu": contrast(m1 - relu),
            "m1_menos_m1_cheb_a5": contrast(m1 - ref_m1) if n != "cheb_a5" else None,
            "m1_dentro_do_dominio": [v["m1"]["selected"]["rule"] for v in V],
            "max_preativacao_teste_m1": float(max(v["m1"]["test_max_abs_preactivation"] for v in V)),
            "max_preativacao_teste_troca": float(max(v["swap"]["test_max_abs_preactivation"] for v in V))}
    return out


def fmt_c(c):
    lo, hi = c["ci95_t"]
    return f"{c['mean']:+.4f} [{lo:+.4f}; {hi:+.4f}], p_perm = {c['p_signflip']:.3f}"


def main():
    res = {"e1_e2": e1e2(), "e3": e3(), "e4": e4()}
    e5p = R / "e5/e5_externa.json"
    res["e5"] = json.loads(e5p.read_text()) if e5p.is_file() else None
    C.write_json(R / "resumo.json", res)
    L = ["# Resumo dos experimentos locais (gerado por analise.py; não editar à mão)", "",
         "Todos post hoc e exploratórios, em texto claro (ver PROTOCOLO.md). Rótulo: medido (esta máquina).", ""]
    e = res["e1_e2"]
    L.append(f"Controle de reprodução (braços retreinados × `sensibilidade_preproc.py` guardado): "
             f"máx. |Δ AUROC de teste| = {e['controle_reproducao']['max_abs_dif_auroc_teste']} "
             f"em {e['controle_reproducao']['n_comparacoes']} comparações.")
    for arm in ("original", "isolado"):
        a = e["arms"][arm]
        L += ["", f"## E1/E2 — braço {arm} (partição 42, {len(e['seeds'])} sementes)", "",
              "| Método | AUROC teste [IC 95% t] | AUROC eICU (média) | ECE | NB 10% | Sens/Esp 10% |", "|---|---|---|---|---|---|"]
        for m, lab in LABEL.items():
            t, c = a["auroc_test"][m], a["clinico_test"][m]
            L.append(f"| {lab} | {t['mean']:.4f} [{t['ci95'][0]:.4f}; {t['ci95'][1]:.4f}] | "
                     f"{a['auroc_ext_media'][m]:.3f} | {c['ece']:.3f} | {c['nb10']:.4f} | "
                     f"{100 * c['sens10']:.1f}/{100 * c['spec10']:.1f} |")
        L += ["", "| Contraste (teste) | ΔAUROC | ΔNB 10% |", "|---|---|---|"]
        for k, c in a["contrastes_test"].items():
            L.append(f"| {k} | {fmt_c(c)} | {fmt_c(a['contrastes_nb10'][k])} |")
    if res["e3"]:
        x = res["e3"]
        L += ["", f"## E3 — {x['n_particoes']} partições independentes (braço isolado)", "",
              "| Método | AUROC teste [IC 95% t] | DP entre partições |", "|---|---|---|"]
        for m, t in x["auroc_test"].items():
            L.append(f"| {LABEL[m]} | {t['mean']:.4f} [{t['ci95'][0]:.4f}; {t['ci95'][1]:.4f}] | {t['sd']:.4f} |")
        L += ["", "| Contraste | Δ (IC 95% t sobre partições) | n+/n− | média sem 1 partição |", "|---|---|---|---|"]
        for k, c in x["contrastes"].items():
            L.append(f"| {k} | {fmt_c(c)} | {c['n_positive']}/{c['n_negative']} | {c['loo_min']:+.4f} a {c['loo_max']:+.4f} |")
    if res["e4"]:
        x = res["e4"]
        L += ["", f"## E4 — aproximações da ativação (grau 7, braço isolado, {len(x['seeds'])} sementes; sem CKKS)", "",
              f"ReLU: {x['relu_test']['mean']:.4f}", "",
              "| Variante | erro máx / RMS | troca − ReLU | M1 − ReLU | M1 − M1 Chebyshev [−5,5] |", "|---|---|---|---|---|"]
        for n, v in x["variantes"].items():
            ea = v["erro_aprox"]
            L.append(f"| {n} | {ea['linf']:.3f} / {ea['rmse']:.3f} | {fmt_c(v['troca_menos_relu'])} | "
                     f"{fmt_c(v['m1_menos_relu'])} | {fmt_c(v['m1_menos_m1_cheb_a5']) if v['m1_menos_m1_cheb_a5'] else 'ref.'} |")
    if res["e5"]:
        x = res["e5"]
        L += ["", "## E5 — eICU demo (783 estadas, 92 óbitos)", "", "Fluxo de exclusão:", ""]
        L += [f"- {r['passo']}: {r['restam']}" + (f" (−{r['excluidas']})" if r["excluidas"] else "") for r in x["fluxo_eicu_demo"]]
        L += ["", "| Braço | Método | Recalibração | AUROC | O/E [IC] | Inclinação | NB 10% [IC] |", "|---|---|---|---|---|---|---|"]
        for r in x["metricas"]:
            if r["oe_ic95"] is None:
                r = dict(r, oe_ic95=[float("nan")] * 2, nb10_ic95=[float("nan")] * 2)
            L.append(f"| {r['braco']} | {LABEL[r['metodo']]} | {r['recalibracao']} | {r['auroc']:.3f} | "
                     f"{r['oe']:.2f} [{r['oe_ic95'][0]:.2f}; {r['oe_ic95'][1]:.2f}] | {r['slope']:.2f} | "
                     f"{r['nb10']:.3f} [{r['nb10_ic95'][0]:.3f}; {r['nb10_ic95'][1]:.3f}] |")
        L += ["", "| Braço | Contraste AUROC no eICU | Δ [IC 95% bootstrap] |", "|---|---|---|"]
        for r in x["diferencas_auroc"]:
            L.append(f"| {r['braco']} | {r['contraste']} | {r['media']:+.3f} [{r['ic95'][0]:+.3f}; {r['ic95'][1]:+.3f}] |")
    sub = e["subgrupos_isolado"]
    L += ["", f"## Subgrupos no teste do PhysioNet (braço isolado, média de {len(e['seeds'])} sementes)", "",
          "| Subgrupo | n (óbitos) | ReLU | M1 g7 | GBDT nativo |", "|---|---|---|---|---|"]
    for g, v in sub.items():
        L.append(f"| {g} | {v['n']} ({v['obitos']}) | {v['relu']:.4f} | {v['m1_7']:.4f} | {v['gbdt_nativo']:.4f} |")
    (R / "RESUMO.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
