#!/usr/bin/env python3
"""Etapa 04: deriva dos dados brutos (fora do git) os poucos valores que as tabelas e figuras
precisam e que não estão nos resumos versionados, e grava caches versionados:

  paper/tables/dados/derivados_brutos.csv            chave,valor,fonte,rotulo (lido por gerar_numeros.py)
  paper/figures/dados/fig2a_decision_curves.csv      curvas de decisão recalibradas, pacientes com SAPS-I e SOFA
  paper/figures/dados/fig2b_auroc_decomposition.csv  diferenças pareadas de AUROC por réplica (inclui a rede
                                                     rasa estilo C030 do job M2, etapa 04b)

Entradas (só leitura; caminhos por variável de ambiente, nunca gravados no repositório):
  M1_RAW_DIR        raiz da campanha M1/P1/P2 (contém runs_m1/ e extras/)            alias BRUTO
  M1_PREVIOUS_DIR   raiz da campanha de 2026-11-17 (contém runs/ e results_table.csv)  alias ANTERIOR

    M1_RAW_DIR=... M1_PREVIOUS_DIR=... OPENBLAS_NUM_THREADS=1 python3 scripts/gerar_derivados_brutos.py

Não roda CKKS e não treina redes. Reproduz em claro a regressão logística de src/he_logreg.py (determinística;
AUROC idêntica à do cluster) para obter as métricas clínicas de P1, e reavalia em claro os checkpoints M1
(scripts/clinical_utility_m1.py) para recalibrar na validação. Saídas com fim de linha LF e ordem fixa.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
os.chdir(RAIZ)  # clinical_utility_m1 usa caminhos relativos à raiz

CACHE = RAIZ / "paper/tables/dados/derivados_brutos.csv"
FIG2A = RAIZ / "paper/figures/dados/fig2a_decision_curves.csv"
FIG2B = RAIZ / "paper/figures/dados/fig2b_auroc_decomposition.csv"
DATA = Path("data/processed/physionet2012.csv")
SUMMARY = RAIZ / "data/results/m1_jbhi/m1_summary.json"
FIG9 = RAIZ / ("data/results/resultados_finais/avaliacao_clinica_physionet2012/dados_dos_graficos/"
               "fig9_decision_curve_vs_scores.csv")


def t_ci(values):
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h


def runs_by_seed(pattern):
    out = {}
    for path in sorted(glob.glob(pattern)):
        d = Path(path).parent
        met = json.loads((d / "metrics.json").read_text())
        man = json.loads((d / "manifest.json").read_text())
        out.setdefault(met["train_seed"], {})[met["method"]] = {"dir": d, "metrics": met, "manifest": man}
    return dict(sorted(out.items()))


def batch_latencies_ms(run_dir):
    rows = [json.loads(l) for l in (run_dir / "latency.jsonl").read_text().splitlines() if l.strip()]
    return [r["latency_ms"] for r in rows]


def escrever(path, campos, linhas):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)


def main():
    bruto = Path(os.environ["M1_RAW_DIR"])
    anterior = Path(os.environ["M1_PREVIOUS_DIR"])
    if anterior.name == "runs":
        anterior = anterior.parent
    linhas = []

    def put(chave, valor, fonte, rotulo="medido"):
        linhas.append({"chave": chave, "valor": repr(float(valor)), "fonte": fonte, "rotulo": rotulo})

    def put_ci(prefixo, trio, fonte):
        for suf, v in zip(("mean", "lo", "hi"), trio):
            put(f"{prefixo}_{suf}", v, fonte)

    def get(chave):
        return next(float(l["valor"]) for l in linhas if l["chave"] == chave)

    # ---------------- campanha de 2026-11-17 (troca pós-treino sob CKKS) ----------------
    prev = runs_by_seed(str(anterior / "runs/*/metrics.json"))
    assert len(prev) == 10, len(prev)
    src_prev = "ANTERIOR/runs/*/metrics.json"
    relu_prev = {s: m["plaintext"]["metrics"]["auroc"] for s, m in prev.items()}
    for metodo, chave in (("he_medinfer", "swap7ckks"), ("he_degree3", "swap3ckks")):
        put_ci(f"{chave}_auroc", t_ci([m[metodo]["metrics"]["auroc"] for m in prev.values()]), src_prev)
        put_ci(f"{chave}_dauroc", t_ci([m[metodo]["metrics"]["auroc"] - relu_prev[s] for s, m in prev.items()]),
               src_prev)
        err = [abs(m[metodo]["metrics"]["auroc"] - m[metodo]["metrics"]["cleartext_polynomial_auroc"])
               for m in prev.values()]
        put(f"{chave}_ckks_auroc_err_max", max(err), src_prev)
        lat = [np.mean(batch_latencies_ms(m[metodo]["dir"])) for m in prev.values()]
        put(f"{chave}_latency_s", np.mean(lat) / 1000, "ANTERIOR/runs/*/latency.jsonl")
        mem = [m[metodo]["manifest"]["memory"]["cgroup_memory_peak_bytes"] for m in prev.values()]
        put(f"{chave}_mem_gb", np.mean(mem) / 1e9, "ANTERIOR/runs/*/manifest.json (cgroup_memory_peak_bytes)")
    with open(anterior / "results_table.csv", newline="") as f:   # tabela agregada do cluster
        agg = {r["method"]: r for r in csv.DictReader(f)}
    for metodo, chave in (("he_medinfer", "swap7ckks"), ("he_degree3", "swap3ckks")):
        assert abs(float(agg[metodo]["latency_ms_mean"]) / 1000 - get(f"{chave}_latency_s")) < 1e-6
        assert abs(float(agg[metodo]["auroc_mean"]) - get(f"{chave}_auroc_mean")) < 1e-12

    # ---------------- campanha M1 (BRUTO) ----------------
    m1 = runs_by_seed(str(bruto / "runs_m1/*/metrics.json"))
    assert len(m1) == 10
    src_m1 = "BRUTO/runs_m1/*/metrics.json"
    relu = {s: m["plaintext"]["metrics"]["auroc"] for s, m in m1.items()}
    put("check_relu_campaigns_max_diff", max(abs(relu[s] - relu_prev[s]) for s in relu), src_m1 + " x " + src_prev)
    assert get("check_relu_campaigns_max_diff") == 0.0, "ReLU difere entre campanhas"
    put("check_swap7_vs_17nov_max_diff",
        max(abs(m1[s]["relu_swap_poly7_cleartext"]["metrics"]["auroc"] - prev[s]["he_medinfer"]["metrics"]["auroc"])
            for s in m1), src_m1 + " x " + src_prev)
    put("check_swap3_vs_17nov_max_diff",
        max(abs(m1[s]["relu_swap_poly3_cleartext"]["metrics"]["auroc"] - prev[s]["he_degree3"]["metrics"]["auroc"])
            for s in m1), src_m1 + " x " + src_prev)
    summ = json.loads(SUMMARY.read_text())
    for metodo, chave in (("he_aat7", "m1g7"), ("he_aat3", "m1g3")):
        rr = [m[metodo]["metrics"] for m in m1.values()]
        man = [m[metodo]["manifest"] for m in m1.values()]
        lat = [np.mean(batch_latencies_ms(m[metodo]["dir"])) for m in m1.values()]
        put(f"{chave}_latency_s", np.mean(lat) / 1000, "BRUTO/runs_m1/*/latency.jsonl")
        assert abs(np.mean(lat) - summ["per_method"][metodo]["latency_ms_per_batch_mean"]) < 1e-3
        put(f"{chave}_ms_per_real_record", np.mean([x["latency_ms_per_real_record"] for x in rr]), src_m1)
        put(f"{chave}_mem_gb", np.mean([x["memory"]["cgroup_memory_peak_bytes"] for x in man]) / 1e9,
            "BRUTO/runs_m1/*/manifest.json (cgroup_memory_peak_bytes)")
    # o pico de memória é a marca máxima do job (grau 7 roda antes do grau 3 no mesmo job):
    # conta em quantas réplicas a marca subiu durante o grau 3 (então é o pico dele)
    put("m1g3_mem_rose_replicas",
        sum(m1[s]["he_aat3"]["manifest"]["memory"]["cgroup_memory_peak_bytes"]
            > m1[s]["he_aat7"]["manifest"]["memory"]["cgroup_memory_peak_bytes"] for s in m1),
        "BRUTO/runs_m1/*/manifest.json")
    put("ckks15_input_ciphertext_mb", prev[42]["he_medinfer"]["metrics"]["input_ciphertext_bytes"] / 1e6,
        "ANTERIOR/runs/*/metrics.json (input_ciphertext_bytes)")
    put("ckks15_input_batch_mb", np.mean([np.mean(m["he_medinfer"]["metrics"]["input_bytes_per_batch"])
                                          for m in prev.values()]) / 1e6,
        "ANTERIOR/runs/*/metrics.json (input_bytes_per_batch)")

    # ---------------- P2 DP-SGD ----------------
    dp = json.loads((bruto / "extras/dpsgd.json").read_text())
    dp_seed = {r["seed"]: r for r in dp["runs"]}
    y_dp = np.asarray(dp["test_labels"], dtype=int)
    for r in dp["runs"]:
        assert abs(roc_auc_score(y_dp, r["test_probabilities"]) - r["auroc"]) < 1e-12
    assert set(dp_seed) == set(relu)
    src_dp = "BRUTO/extras/dpsgd.json"
    put_ci("dpsgd_auroc", t_ci([dp_seed[s]["auroc"] for s in sorted(relu)]), src_dp)
    put_ci("dpsgd_dauroc", t_ci([dp_seed[s]["auroc"] - relu[s] for s in sorted(relu)]), src_dp + " x " + src_m1)
    put("dpsgd_latency_s", np.mean([r["infer_time_ms_per_512"] for r in dp["runs"]]) / 1000,
        src_dp + " (infer_time_ms_per_512)")

    # ---------------- P1 regressão logística CKKS ----------------
    lr = json.loads((bruto / "extras/he_logreg.json").read_text())
    src_lr_raw = "BRUTO/extras/he_logreg.json"
    put("lr_mem_gb", lr["memory"]["cgroup_memory_peak_bytes"] / 1e9, src_lr_raw + " (memory)")
    put("lr_input_batch_mb", lr["input_bytes_per_batch"] / 1e6, src_lr_raw)
    put("lr_cpus", lr["host"]["cpus_usable"], src_lr_raw + " (host.cpus_usable)")
    put("m1_workers", m1[42]["he_aat7"]["manifest"]["workers"], "BRUTO/runs_m1/*/manifest.json (workers)")
    assert all(m["he_aat7"]["manifest"]["workers"] == m1[42]["he_aat7"]["manifest"]["workers"] for m in m1.values())
    put("lr_ms_per_real_record", lr["latency_ms_per_real_record_mean"], src_lr_raw)
    put_ci("lr_dauroc", t_ci([lr["auroc_he"] - relu[s] for s in sorted(relu)]), src_lr_raw + " x " + src_m1)

    import clinical_utility as cu
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from src.datagen.preprocessing import load_and_preprocess
    from src.train_plaintext import expected_calibration_error
    X_tr, X_te, y_tr, y_te, _ = load_and_preprocess(str(DATA), seed=42)
    y_te = np.asarray(y_te).astype(int)
    # float64 reproduz a AUROC do cluster bit a bit (float32 local diverge na 6a casa; ver entrega)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr.astype(float), y_tr, test_size=0.10, random_state=42,
                                                  stratify=y_tr)
    clf = LogisticRegression(max_iter=5000).fit(X_fit, y_fit)
    p_te = clf.predict_proba(X_te.astype(float))[:, 1]
    p_val = clf.predict_proba(X_val)[:, 1]
    put("check_lr_reproduction_auroc_diff", abs(roc_auc_score(y_te, p_te) - lr["auroc_he"]),
        "reprodução local x " + src_lr_raw)
    assert get("check_lr_reproduction_auroc_diff") < 1e-12
    a, b = cu.fit_recalibration(p_val, np.asarray(y_val).astype(int))
    p_cal = cu.apply_recalibration(p_te, a, b)
    src_lr = "reprodução em claro de src/he_logreg.py + Platt na validação (gerar_derivados_brutos.py)"
    put("lr_ece_recal", expected_calibration_error(y_te, p_cal), src_lr)
    put("lr_nb10", cu.net_benefit(y_te, p_cal, 0.10), src_lr)
    c = cu.confusion(y_te, p_cal, 0.10)
    put("lr_sens10", c["sensitivity"], src_lr)
    put("lr_spec10", c["specificity"], src_lr)

    # ---------------- Fig. 2(b): decomposição pareada da AUROC (grau 7) ----------------
    fig2b = []
    etapas = (("swap", "polynomial", lambda s: m1[s]["relu_swap_poly7_cleartext"]["metrics"]["auroc"], src_m1),
              ("swap", "ckks", lambda s: prev[s]["he_medinfer"]["metrics"]["auroc"], src_prev),
              ("m1", "polynomial", lambda s: m1[s]["aat7_cleartext"]["metrics"]["auroc"], src_m1),
              ("m1", "ckks", lambda s: m1[s]["he_aat7"]["metrics"]["auroc"], src_m1))
    for caminho, etapa, f, fonte in etapas:
        d = [f(s) - relu[s] for s in sorted(relu)]
        mm, lo, hi = t_ci(d)
        put_ci(f"fig2b_{caminho}_{etapa}", (mm, lo, hi), fonte)
        for s, v in zip(sorted(relu), d):
            fig2b.append({"path": caminho, "stage": etapa, "train_seed": s, "delta_auroc": repr(float(v)),
                          "mean": repr(mm), "ci95_low": repr(lo), "ci95_high": repr(hi), "source": fonte})
    pa = summ["paired_auroc"]
    h3 = next(p for p in pa if p["a"] == "he_aat7" and p["b"] == "plaintext")
    sw7 = next(p for p in pa if p["a"] == "relu_swap_poly7_cleartext" and p["b"] == "plaintext")
    for cam, et, ref in (("m1", "ckks", h3), ("swap", "polynomial", sw7)):
        mine = [float(r["delta_auroc"]) for r in fig2b if r["path"] == cam and r["stage"] == et]
        assert np.allclose(mine, ref["per_replica"], rtol=0, atol=1e-15)

    # ---------------- Etapa 04b: rede rasa estilo C030 (job M2) pareada por semente ----------------
    # c030.json é versionado (data/results/m2_apollo/); a AUROC da ReLU e do M1 g7 por semente só existe nos brutos.
    c030 = json.loads((RAIZ / "data/results/m2_apollo/c030.json").read_text())
    rasa = {r["seed"]: r["auroc_he"] for r in c030["runs"]}
    assert set(rasa) == set(relu), sorted(rasa)
    src_c030 = "data/results/m2_apollo/c030.json x " + src_m1
    d_rasa = [rasa[s] - relu[s] for s in sorted(relu)]
    d_m1_rasa = [m1[s]["he_aat7"]["metrics"]["auroc"] - rasa[s] for s in sorted(relu)]
    put_ci("c030_dauroc", t_ci(d_rasa), src_c030)
    put_ci("m1g7_minus_c030", t_ci(d_m1_rasa), src_c030)
    put("m1g7_minus_c030_t_p", stats.ttest_1samp(d_m1_rasa, 0.0).pvalue, src_c030)
    sinais = np.array([[1 if (k >> i) & 1 else -1 for i in range(10)] for k in range(2 ** 10)])
    obs = abs(np.mean(d_m1_rasa))
    put("m1g7_minus_c030_signflip_p", float(np.mean(np.abs(sinais @ np.asarray(d_m1_rasa) / 10) >= obs - 1e-15)),
        src_c030 + " (permutação exata de sinais, bilateral)")
    mm, lo, hi = t_ci(d_rasa)
    for s, v in zip(sorted(relu), d_rasa):
        fig2b.append({"path": "shallow", "stage": "ckks", "train_seed": s, "delta_auroc": repr(float(v)),
                      "mean": repr(mm), "ci95_low": repr(lo), "ci95_high": repr(hi), "source": src_c030})

    # ---------------- Fig. 2(a): curvas de decisão no subconjunto com escores ----------------
    import clinical_utility_m1 as cm
    runs = cm.load_runs(bruto / "runs_m1")
    _, _, _, _, _, _, y_test, calibrated = cm.evaluate(runs, DATA)
    idx_tr, idx_te, y_all = cu.split_indices(DATA)
    assert np.array_equal(y_all[idx_te].astype(int), y_test)
    scores, death = cu.severity_scores(cm.RECORD_IDS, cm.OUTCOMES)
    assert np.array_equal(death, y_all.astype(int))
    keep = ~np.isnan(scores["SAPS-I"][idx_te]) & ~np.isnan(scores["SOFA"][idx_te])
    y = y_test[keep]
    put("fig2a_n_patients", int(keep.sum()), "data/raw/physionet2012/Outcomes-*.txt x divisão do teste")
    put("fig2a_prevalence", float(y.mean()), "idem")
    grid = cu.DCA_GRID
    fig2a = []
    for k in ("plaintext", "relu_swap_poly7_cleartext", "he_aat7"):
        curves = np.array([[cu.net_benefit(y, calibrated[(r, k)][keep], pt) for pt in grid] for r in sorted(runs)])
        for j, pt in enumerate(grid):
            mm, lo, hi = t_ci(curves[:, j])
            fig2a.append({"series": k, "threshold": f"{pt:.2f}", "net_benefit": repr(mm),
                          "ci95_low": repr(lo), "ci95_high": repr(hi), "ci_type": "t over 10 seeds"})
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(cu.N_BOOT)]
    for name in cu.SCORES:
        p = cu.score_risk(scores[name], y_all, idx_tr, idx_te[keep])[0]
        for pt in grid:
            bs = [cu.net_benefit(y[bb], p[bb], pt) for bb in boot]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            fig2a.append({"series": name, "threshold": f"{pt:.2f}", "net_benefit": repr(float(cu.net_benefit(y, p, pt))),
                          "ci95_low": repr(float(lo)), "ci95_high": repr(float(hi)),
                          "ci_type": "patient bootstrap (2000)"})
    for pt in grid:
        v = float(cu.treat_all(y.mean(), pt))
        fig2a.append({"series": "treat_all", "threshold": f"{pt:.2f}", "net_benefit": repr(v),
                      "ci95_low": repr(v), "ci95_high": repr(v), "ci_type": "none"})
    with open(FIG9, newline="") as f:   # figura 9 versionada: mesmos pacientes
        f9 = {(r["method"], f"{float(r['threshold_probability']):.2f}"): float(r["net_benefit"])
              for r in csv.DictReader(f)}
    mine = {(r["series"], r["threshold"]): float(r["net_benefit"]) for r in fig2a}
    ts = [f"{x:.2f}" for x in grid]
    put("check_fig2a_relu_vs_fig9", max(abs(mine[("plaintext", t)] - f9[("plaintext", t)]) for t in ts), str(FIG9.name))
    put("check_fig2a_scores_vs_fig9", max(abs(mine[(n, t)] - f9[(n, t)]) for n in cu.SCORES for t in ts),
        str(FIG9.name))
    put("check_fig2a_swap_vs_fig9_ckks",
        max(abs(mine[("relu_swap_poly7_cleartext", t)] - f9[("he_medinfer", t)]) for t in ts), str(FIG9.name))
    assert get("check_fig2a_relu_vs_fig9") < 1e-12 and get("check_fig2a_scores_vs_fig9") < 1e-12

    escrever(CACHE, ["chave", "valor", "fonte", "rotulo"], linhas)
    escrever(FIG2A, list(fig2a[0]), fig2a)
    escrever(FIG2B, list(fig2b[0]), fig2b)
    print(f"{len(linhas)} valores -> {CACHE.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
