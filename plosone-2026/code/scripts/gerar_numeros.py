#!/usr/bin/env python3
"""Etapa 04: gera paper/numeros.tex (macros \\hm...) e paper/numeros.csv (macro, valor, fonte, rótulo).

Todo número que aparece nas tabelas, nas figuras e (na etapa 05) no texto sai daqui. Fontes:
  - resumos versionados em data/results/ (m1_summary.json, tabelas clínicas, param_feasibility.json);
  - paper/tables/dados/derivados_brutos.csv (valores que só existem nos dados brutos fora do git,
    gerado por scripts/gerar_derivados_brutos.py);
  - literatura: docs/artigo/referencias/tabela1_latencia.md e citacoes.md (aprovados no G2). Cada valor de
    literatura é conferido como texto literal na linha do trabalho em tabela1_latencia.md; se não estiver lá,
    o script falha.

    python3 scripts/gerar_numeros.py
Só biblioteca padrão. Saída determinística (ordem fixa, LF).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
R = RAIZ / "data/results"
M1 = R / "m1_jbhi"
M1C = M1 / "avaliacao_clinica/tabelas"
P12 = R / "resultados_finais/avaliacao_clinica_physionet2012/tabelas"
CACHE = RAIZ / "paper/tables/dados/derivados_brutos.csv"
TAB1 = RAIZ / "docs/artigo/referencias/tabela1_latencia.md"
OUT_TEX = RAIZ / "paper/numeros.tex"
OUT_CSV = RAIZ / "paper/numeros.csv"
NOTA_D1 = "dado bruto fora do git: declarado para o leitor até publicar o pacote (auditoria D1)"

DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))


def nome_macro(chave: str) -> str:
    partes = re.split(r"[_\s]+", chave)
    out = "".join(p[:1].upper() + p[1:] for p in partes if p)
    out = "".join(DIG.get(c, c) for c in out)
    if not re.fullmatch(r"[A-Za-z]+", out):
        raise ValueError(chave)
    return "hm" + out


def dec(v, casas):
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-casas), rounding=ROUND_HALF_UP)
    return q


def fnum(v, casas, sinal=False, milhar=True):
    """Número formatado para LaTeX: mesmo número de casas, $-$ para negativo, $+$ opcional, {,} no milhar."""
    q = dec(v, casas)
    if q == 0:
        q = abs(q)
    s = f"{abs(q):,}" if milhar else f"{abs(q)}"
    s = s.replace(",", "{,}")
    if q < 0:
        return "$-$" + s
    return ("$+$" + s) if sinal else s


def sci(v, casas=1):
    """Notação científica para modo matemático: 2.5\\times10^{-5}."""
    m, e = f"{float(v):.{casas}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def ler_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def linha(rows, **filtro):
    achados = [r for r in rows if all(str(r[k]) == str(v) for k, v in filtro.items())]
    if len(achados) != 1:
        raise SystemExit(f"esperava 1 linha com {filtro}, achei {len(achados)}")
    return achados[0]


class Registro:
    def __init__(self):
        self.itens = []
        self.nomes = set()

    def add(self, chave, bruto, texto, fonte, rotulo, obs=""):
        m = nome_macro(chave)
        if m in self.nomes:
            raise SystemExit(f"macro duplicada {m}")
        self.nomes.add(m)
        self.itens.append({"macro": "\\" + m, "valor": texto, "valor_bruto": bruto, "fonte": fonte,
                           "rotulo": rotulo, "observacao": obs})

    def num(self, chave, v, casas, fonte, rotulo="medido", sinal=False, escala=1.0, obs=""):
        self.add(chave, repr(float(v)), fnum(float(v) * escala, casas, sinal), fonte, rotulo, obs)

    def txt(self, chave, texto, fonte, rotulo, obs=""):
        self.add(chave, texto, texto, fonte, rotulo, obs)

    def escrever(self):
        tex = ["% Gerado por scripts/gerar_numeros.py -- não editar à mão.",
               "% Cada macro está em paper/numeros.csv com fonte e rótulo de evidência."]
        for it in self.itens:
            tex.append(f"\\newcommand{{{it['macro']}}}{{{it['valor']}}}")
        OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["macro", "valor", "valor_bruto", "fonte", "rotulo", "observacao"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows(self.itens)


def main():
    reg = Registro()
    cache = {r["chave"]: r for r in ler_csv(CACHE)}

    def bruto(chave, casas, nome=None, sinal=False, escala=1.0, rotulo=None):
        r = cache[chave]
        reg.num(nome or chave, float(r["valor"]), casas, "derivados_brutos.csv <- " + r["fonte"],
                rotulo or r["rotulo"], sinal=sinal, escala=escala, obs=NOTA_D1)

    summ = json.loads((M1 / "m1_summary.json").read_text())
    pm = summ["per_method"]
    pa = {(p["a"], p["b"]): p for p in summ["paired_auroc"]}
    S = "data/results/m1_jbhi/m1_summary.json"

    # ---------------- AUROC e diferenças pareadas (campanha M1, n = 10) ----------------
    for metodo, chave in (("plaintext", "relu"), ("relu_swap_poly7_cleartext", "swapSevenClear"),
                          ("relu_swap_poly3_cleartext", "swapThreeClear"), ("he_aat7", "mOneGSeven"),
                          ("he_aat3", "mOneGThree"), ("aat7_cleartext", "mOneGSevenClear")):
        m = pm[metodo]
        reg.num(f"{chave} auroc", m["auroc_mean"], 4, f"{S}:per_method.{metodo}.auroc_mean")
        reg.num(f"{chave} auroc lo", m["auroc_ci95"][0], 4, f"{S}:per_method.{metodo}.auroc_ci95[0]")
        reg.num(f"{chave} auroc hi", m["auroc_ci95"][1], 4, f"{S}:per_method.{metodo}.auroc_ci95[1]")
    for (a, b), chave in ((("he_aat7", "plaintext"), "hThree"), (("he_aat3", "plaintext"), "mOneGThree"),
                          (("he_aat7", "relu_swap_poly7_cleartext"), "recoveredSeven"),
                          (("he_aat3", "relu_swap_poly3_cleartext"), "recoveredThree"),
                          (("relu_swap_poly7_cleartext", "plaintext"), "swapSevenClear"),
                          (("he_aat7", "aat7_cleartext"), "ckksErrSeven")):
        p = pa[(a, b)]
        reg.num(f"{chave} dauroc", p["diff_mean"], 4, f"{S}:paired_auroc[{a} - {b}].diff_mean", sinal=True)
        reg.num(f"{chave} dauroc lo", p["diff_ci95"][0], 4, f"{S}:paired_auroc[{a} - {b}].diff_ci95[0]", sinal=True)
        reg.num(f"{chave} dauroc hi", p["diff_ci95"][1], 4, f"{S}:paired_auroc[{a} - {b}].diff_ci95[1]", sinal=True)
    h3 = pa[("he_aat7", "plaintext")]
    reg.num("hThree p", h3["paired_t_p"], 2, f"{S}:paired_auroc[H3].paired_t_p")
    reg.num("hThree margin", h3["h3"]["threshold"], 3, f"{S}:paired_auroc[H3].h3.threshold", rotulo="assumido",
            obs="margem fixada pelo humano em 2026-11-20 (ESTADO.md)")
    v = json.loads((M1C / "verificacoes_resumo.json").read_text())
    reg.add("ckks prob err seven", repr(v["he_aat7"]), sci(v['he_aat7']),
            "data/results/m1_jbhi/avaliacao_clinica/tabelas/verificacoes_resumo.json:he_aat7", "medido",
            "usar em modo matemático: $\\hmCkksProbErrSeven$")
    rob = json.loads((M1 / "robustez/robustez_h3.json").read_text())
    c0 = next(c for c in rob["contrasts"] if c["contrast"] == "he_aat7 - plaintext")
    RB = "data/results/m1_jbhi/robustez/robustez_h3.json:contrasts[he_aat7 - plaintext]"
    reg.num("hThree signflip p", c0["signflip_p_two_sided_vs_0"], 3, RB + ".signflip_p_two_sided_vs_0")
    reg.num("hThree patient lo", c0["patient_boot_ci95"][0], 4, RB + ".patient_boot_ci95[0]", sinal=True)
    reg.num("hThree patient hi", c0["patient_boot_ci95"][1], 4, RB + ".patient_boot_ci95[1]", sinal=True)
    reg.num("hThree twolevel lo", c0["twolevel_boot_ci95"][0], 4, RB + ".twolevel_boot_ci95[0]", sinal=True)
    reg.num("hThree twolevel hi", c0["twolevel_boot_ci95"][1], 4, RB + ".twolevel_boot_ci95[1]", sinal=True)

    # ---------------- Table II: troca pós-treino sob CKKS (17/11) ----------------
    for k in ("swap7ckks", "swap3ckks"):
        nome = "swapSeven" if k == "swap7ckks" else "swapThree"
        bruto(f"{k}_auroc_mean", 4, f"{nome} auroc")
        bruto(f"{k}_auroc_lo", 4, f"{nome} auroc lo")
        bruto(f"{k}_auroc_hi", 4, f"{nome} auroc hi")
        bruto(f"{k}_dauroc_mean", 4, f"{nome} dauroc", sinal=True)
        bruto(f"{k}_dauroc_lo", 4, f"{nome} dauroc lo", sinal=True)
        bruto(f"{k}_dauroc_hi", 4, f"{nome} dauroc hi", sinal=True)
        bruto(f"{k}_latency_s", 3, f"{nome} latency")
    for k in ("check_swap7_vs_17nov_max_diff",):
        r = cache[k]
        reg.add("swapSeven ckks vs clear max", r["valor"], sci(r['valor']),
                "derivados_brutos.csv <- " + r["fonte"], "medido", "modo matemático; " + NOTA_D1)

    # ---------------- Table II: calibração, benefício líquido, pontos de operação ----------------
    cal_m1, nb_m1, op_m1 = (ler_csv(M1C / f) for f in ("calibracao_resumo.csv", "net_benefit_resumo.csv",
                                                       "pontos_de_operacao_resumo.csv"))
    cal_p, nb_p, op_p = (ler_csv(P12 / f) for f in ("calibracao_resumo.csv", "net_benefit_resumo.csv",
                                                    "pontos_de_operacao_resumo.csv"))
    fontes = [("relu", "plaintext", cal_m1, nb_m1, op_m1, "data/results/m1_jbhi/avaliacao_clinica/tabelas/"),
              ("mOneGSeven", "he_aat7", cal_m1, nb_m1, op_m1, "data/results/m1_jbhi/avaliacao_clinica/tabelas/"),
              ("mOneGThree", "he_aat3", cal_m1, nb_m1, op_m1, "data/results/m1_jbhi/avaliacao_clinica/tabelas/"),
              ("swapSeven", "he_medinfer", cal_p, nb_p, op_p,
               "data/results/resultados_finais/avaliacao_clinica_physionet2012/tabelas/"),
              ("swapThree", "he_degree3", cal_p, nb_p, op_p,
               "data/results/resultados_finais/avaliacao_clinica_physionet2012/tabelas/")]
    for chave, metodo, cal, nb, op, base in fontes:
        c = linha(cal, method=metodo, version="recalibrated")
        reg.num(f"{chave} ece", c["ece_mean"], 3, base + f"calibracao_resumo.csv[{metodo},recalibrated].ece_mean")
        n = linha(nb, method=metodo, version="recalibrated", threshold_probability="0.1")
        reg.num(f"{chave} nb ten", n["net_benefit_mean"], 3,
                base + f"net_benefit_resumo.csv[{metodo},recalibrated,0.1].net_benefit_mean")
        o = linha(op, method=metodo, rule="risco recalibrado >= 0.10")
        reg.num(f"{chave} sens ten", o["sensitivity_mean"], 1,
                base + f"pontos_de_operacao_resumo.csv[{metodo},risco>=0.10].sensitivity_mean", escala=100)
        reg.num(f"{chave} spec ten", o["specificity_mean"], 1,
                base + f"pontos_de_operacao_resumo.csv[{metodo},risco>=0.10].specificity_mean", escala=100)
    # conferência: a troca g7 em claro (M1) e a CKKS de 17/11 dão o mesmo benefício líquido
    a = float(linha(nb_m1, method="relu_swap_poly7_cleartext", version="recalibrated", threshold_probability="0.1")
              ["net_benefit_mean"])
    b = float(linha(nb_p, method="he_medinfer", version="recalibrated", threshold_probability="0.1")["net_benefit_mean"])
    assert abs(a - b) < 1e-3, (a, b)

    for metodo, chave in (("plaintext", "relu"), ("he_aat7", "mOneGSeven"), ("he_aat3", "mOneGThree")):
        reg.num(f"{chave} latency", pm[metodo]["latency_ms_per_batch_mean"] / 1000, 3,
                f"{S}:per_method.{metodo}.latency_ms_per_batch_mean (ms -> s)")

    # ---------------- P1 regressão logística CKKS e P2 DP-SGD ----------------
    ex = summ["extras"]
    reg.num("lr auroc", ex["he_logreg.json"]["auroc_he"], 4, f"{S}:extras.he_logreg.json.auroc_he")
    reg.add("lr logit err", repr(ex["he_logreg.json"]["max_abs_logit_error"]),
            sci(ex["he_logreg.json"]["max_abs_logit_error"]), f"{S}:extras.he_logreg.json.max_abs_logit_error",
            "medido", "modo matemático; declarado para o leitor (auditoria D7: sem logits HE publicados)")
    p = pa[("he_aat7", "aat7_cleartext")]
    reg.add("ckks err seven auroc", repr(p["diff_mean"]), sci(p["diff_mean"]),
            f"{S}:paired_auroc[he_aat7 - aat7_cleartext].diff_mean", "medido", "modo matemático")
    reg.num("lr latency", ex["he_logreg.json"]["latency_ms_per_batch_mean"] / 1000, 3,
            f"{S}:extras.he_logreg.json.latency_ms_per_batch_mean (ms -> s)")
    for k, n, casas, sinal, esc in (("lr_dauroc_mean", "lr dauroc", 4, True, 1), ("lr_dauroc_lo", "lr dauroc lo", 4, True, 1),
                                    ("lr_dauroc_hi", "lr dauroc hi", 4, True, 1), ("lr_ece_recal", "lr ece", 3, False, 1),
                                    ("lr_nb10", "lr nb ten", 3, False, 1), ("lr_sens10", "lr sens ten", 1, False, 100),
                                    ("lr_spec10", "lr spec ten", 1, False, 100),
                                    ("dpsgd_auroc_mean", "dp auroc", 4, False, 1), ("dpsgd_auroc_lo", "dp auroc lo", 4, False, 1),
                                    ("dpsgd_auroc_hi", "dp auroc hi", 4, False, 1),
                                    ("dpsgd_dauroc_mean", "dp dauroc", 4, True, 1), ("dpsgd_dauroc_lo", "dp dauroc lo", 4, True, 1),
                                    ("dpsgd_dauroc_hi", "dp dauroc hi", 4, True, 1), ("dpsgd_latency_s", "dp latency", 3, False, 1)):
        bruto(k, casas, n, sinal=sinal, escala=esc)
    assert abs(float(cache["dpsgd_auroc_mean"]["valor"]) - ex["dpsgd.json"]["auroc_mean"]) < 1e-12
    reg.num("dp epsilon", ex["dpsgd.json"]["epsilon_actual_mean"], 3, f"{S}:extras.dpsgd.json.epsilon_actual_mean")

    # ---------------- SAPS-I e SOFA (2.268 pacientes com os dois escores) ----------------
    esc = ler_csv(P12 / "comparacao_escores_clinicos.csv")
    boot = ler_csv(M1C / "comparacao_escores_auroc_bootstrap.csv")
    E = "data/results/resultados_finais/avaliacao_clinica_physionet2012/tabelas/comparacao_escores_clinicos.csv"
    B = "data/results/m1_jbhi/avaliacao_clinica/tabelas/comparacao_escores_auroc_bootstrap.csv"
    for nome, chave in (("SAPS-I", "saps"), ("SOFA", "sofa")):
        r = linha(esc, method=nome)
        assert r["n_patients"] == "2268"
        reg.num(f"{chave} auroc", r["auroc_mean"], 4, f"{E}[{nome}].auroc_mean")
        reg.num(f"{chave} auroc lo", r["auroc_ci95_low"], 4, f"{E}[{nome}].auroc_ci95_low (bootstrap)")
        reg.num(f"{chave} auroc hi", r["auroc_ci95_high"], 4, f"{E}[{nome}].auroc_ci95_high (bootstrap)")
        reg.num(f"{chave} ece", r["ece_mean"], 3, f"{E}[{nome}].ece_mean")
        reg.num(f"{chave} nb ten", r["net_benefit_10_mean"], 3, f"{E}[{nome}].net_benefit_10_mean")
        reg.num(f"{chave} sens ten", r["sensitivity_10_mean"], 1, f"{E}[{nome}].sensitivity_10_mean", escala=100)
        reg.num(f"{chave} spec ten", r["specificity_10_mean"], 1, f"{E}[{nome}].specificity_10_mean", escala=100)
        d = linha(boot, comparison=f"plaintext - {nome}")
        # Δ AUROC do escore em relação à ReLU = −(ReLU − escore); IC invertido
        reg.num(f"{chave} dauroc", -float(d["auroc_diff"]), 4, f"{B}[plaintext - {nome}].auroc_diff (sinal invertido)", sinal=True)
        reg.num(f"{chave} dauroc lo", -float(d["ci95_high"]), 4, f"{B}[plaintext - {nome}].ci95_high (sinal invertido)", sinal=True)
        reg.num(f"{chave} dauroc hi", -float(d["ci95_low"]), 4, f"{B}[plaintext - {nome}].ci95_low (sinal invertido)", sinal=True)
        d7 = linha(boot, comparison=f"he_aat7 - {nome}")
        reg.num(f"mOneGSeven minus {chave}", d7["auroc_diff"], 3, f"{B}[he_aat7 - {nome}].auroc_diff", sinal=True)
        reg.num(f"mOneGSeven minus {chave} lo", d7["ci95_low"], 3, f"{B}[he_aat7 - {nome}].ci95_low", sinal=True)
        reg.num(f"mOneGSeven minus {chave} hi", d7["ci95_high"], 3, f"{B}[he_aat7 - {nome}].ci95_high", sinal=True)
    js = json.loads((P12 / "escores_modelo_logistico.json").read_text())
    reg.num("n score patients", js["test_patients_with_both_scores"], 0,
            "data/results/resultados_finais/avaliacao_clinica_physionet2012/tabelas/escores_modelo_logistico.json")
    reg.num("n test patients", js["test_patients_total"], 0,
            "data/results/resultados_finais/avaliacao_clinica_physionet2012/tabelas/escores_modelo_logistico.json")
    assert int(float(cache["fig2a_n_patients"]["valor"])) == js["test_patients_with_both_scores"]
    reg.num("n replicas", summ["replicas"], 0, f"{S}:replicas")
    reg.num("nb threshold", 10, 0, "scripts/clinical_utility.py:RISK_THRESHOLDS (0.10, em %)", rotulo="assumido",
            obs="limiar ilustrativo escolhido pelos autores")

    # ---------------- Table I: nossa linha ----------------
    bruto("m1g7_ms_per_real_record", 3, "ours s per record", escala=1 / 1000)
    reg.num("ours batch", 512, 0, "src/he_inference.py:run_he_eval (batch_size = 512)", rotulo="assumido",
            obs="parâmetro de projeto")
    bruto("m1_workers", 0, "ours workers")
    bruto("lr_cpus", 0, "lr cores")
    reg.num("ours latency one", pm["he_aat7"]["latency_ms_per_batch_mean"] / 1000, 1,
            f"{S}:per_method.he_aat7.latency_ms_per_batch_mean (ms -> s)", obs="1 casa, para o texto")

    # ---------------- Table I: literatura ----------------
    tab1 = {}
    for l in TAB1.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(C\d{3})\s*\|", l)
        if m:
            tab1[m.group(1)] = l

    def lit(cid, chave, texto_md, valor, casas, obs="", rotulo="literatura"):
        if texto_md not in tab1[cid]:
            raise SystemExit(f"{cid}: '{texto_md}' não está na linha de tabela1_latencia.md")
        reg.add(chave, repr(float(valor)), fnum(valor, casas), f"docs/artigo/referencias/tabela1_latencia.md [{cid}]",
                rotulo, obs)

    lit("C030", "litHaq latency", "280.22 s", 280.22, 2, "teste WBC inteiro, MLP; p. 17, Table 4")
    lit("C030", "litHaq batch", "114 amostras", 114, 0, "um ciphertext por registro; p. 8")
    reg.add("litHaq per sample", repr(280.22 / 114), fnum(280.22 / 114, 2),
            "derivado: 280.22 s / 114 amostras (tabela1_latencia.md [C030])", "estimado", "não está no PDF")
    lit("C022", "litPulido latency", "39.84 s", 39.84, 2, "uma requisição; p. 24, Table 8")
    lit("C001", "litYe latency", "10.4 s", 10.4, 1, "MNIST, 1 thread; p. 1")
    lit("C001", "litYe batch", "163 imagens", 163, 0, "p. 1")
    reg.add("litYe per sample", repr(10.4 / 163), fnum(10.4 / 163, 3),
            "derivado: 10.4 s / 163 imagens (tabela1_latencia.md [C001])", "estimado", "não está no texto do PDF")
    lit("C005", "litCheon latency", "8,067.90 s", 8067.90, 2, "total do lote; lido em tabela-imagem, p. 10 (img)")
    lit("C005", "litCheon per sample", "15.76 s/imagem", 15.76, 2, "amortizado; p. 2 e p. 10 (exata)")
    lit("C005", "litCheon batch", "lote de 512", 512, 0, "p. 10")
    lit("C087", "litChielle latency", "314 s", 314, 0, "ResNet-20, M = 1; Table 5, p. 13 (img)")
    lit("C103", "litChoi latency", "22.4 ms", 0.0224, 4, "RTX 5090; p. 1; convertido de ms para s")
    lit("C090", "litCai latency", "118.53 s", 118.53, 2, "LAN 3 Gbps, inclui comunicação; Table VI, p. 11")
    lit("C089", "litGarimella latency", "2052 s", 2052, 0, "1809 offline + 243 online; Table 1, p. 6")
    lit("C089", "litGarimella offline", "1809 offline", 1809, 0, "Table 1, p. 6")
    lit("C089", "litGarimella online", "243 online", 243, 0, "Table 1, p. 6")

    for cid, chave, trecho in (("C022", "litPulido batch", "por requisição"), ("C087", "litChielle batch", "M = 1"),
                               ("C090", "litCai batch", "por imagem"), ("C089", "litGarimella batch", "por inferência")):
        lit(cid, chave, trecho, 1, 0, "uma inferência por medição")
    reg.txt("ours arch", "48--256--128--64--1", "src/models.py:ClinicalMLP(in_dim=48, hidden=(256, 128, 64))", "assumido",
            "arquitetura (parâmetro de projeto)")
    reg.num("ours degree", 7, 0, "src/he_inference.py:PARAM_SETS[15].degree", rotulo="assumido")
    reg.num("ours log n", 15, 0, "src/he_inference.py:PARAM_SETS[15] (n = 2^15)", rotulo="assumido")

    # ---------------- profundidade × grau do anel (Table III até a etapa 04; desde a 04b só macros para o texto) ----
    pf = json.loads((R / "param_feasibility.json").read_text())
    PF = "data/results/param_feasibility.json"
    lrj_ckks = None
    for row in pf["context_construction"]:
        grau = 3 if row["chain"].startswith("deg3") else 7
        n = {8192: "Thirteen", 16384: "Fourteen", 32768: "Fifteen"}[row["n"]]
        reg.txt(f"pf deg {grau} n {n} built", "yes" if row["constructed"] else "no",
                f"{PF}:context_construction[n={row['n']},{row['chain']}].constructed", "medido")
    for n, b in sorted({row["n"]: row["budget_128bit"] for row in pf["context_construction"]}.items()):
        nome = {8192: "Thirteen", 16384: "Fourteen", 32768: "Fifteen"}[n]
        reg.num(f"budget {nome}", b, 0, f"{PF}:context_construction[n={n}].budget_128bit", rotulo="literatura",
                obs="tabela de segurança 128 bits do HomomorphicEncryption.org usada pelo SEAL (constante no código)")
    for grau, chain in ((3, "deg3"), (7, "deg7")):
        row = next(r for r in pf["context_construction"] if r["chain"].startswith(chain))
        reg.num(f"chain bits deg {grau}", row["chain_bits"], 0, f"{PF}:{chain}.chain_bits")
        reg.num(f"depth deg {grau}", row["chain_primes"] - 2, 0,
                f"{PF}:{chain}.chain_primes - 2 (primo especial e primo de base)", rotulo="estimado",
                obs="profundidade multiplicativa disponível = nº de primos − 2; o rótulo '13 levels' do json diverge para o grau 3")
    reg.num("chain bits lr", 160, 0, "BRUTO/extras/he_logreg.json:ckks.modulus_bits; src/he_logreg.py:COEFF_MOD_BIT_SIZES",
            rotulo="assumido", obs="parâmetro de projeto [60, 40, 60]")
    reg.num("depth lr", 1, 0, "src/he_logreg.py:COEFF_MOD_BIT_SIZES [60, 40, 60] (3 primos − 2)", rotulo="estimado")
    assert pf["deg7_forward_on_n14"]["error"] == "ValueError: scale out of bounds"
    reg.num("nFourteen fail layer", pf["deg7_forward_on_n14"]["failed_at_hidden_layer"], 0,
            f"{PF}:deg7_forward_on_n14.failed_at_hidden_layer")
    n14 = json.loads((R / "resultados_finais/tabelas/n14_grau3_replica000_local.json").read_text())
    reg.num("nFourteen auroc", n14["auroc"], 3, "data/results/resultados_finais/tabelas/n14_grau3_replica000_local.json:auroc",
            obs="coorte sintética, uma medição (réplica 0), fora do cluster")
    pc = (R / "resultados_finais/tabelas/parametros_ckks.csv").read_text()
    mclear = re.search(r"AUROC=0\.7119 vs (0\.\d+)", pc)
    reg.num("nFourteen auroc clear", float(mclear.group(1)), 3,
            "data/results/resultados_finais/tabelas/parametros_ckks.csv (texto 'vs 0.8618')",
            obs="mesma rede polinomial em claro, coorte sintética")
    for k, n, casas in (("m1g7_mem_gb", "mOneGSeven mem", 1), ("m1g3_mem_gb", "mOneGThree mem", 1),
                        ("lr_mem_gb", "lr mem", 2), ("ckks15_input_batch_mb", "ckks fifteen input batch", 1),
                        ("lr_input_batch_mb", "lr input batch", 1), ("ckks15_input_ciphertext_mb", "ckks fifteen ct", 2),
                        ("m1g3_mem_rose_replicas", "mOneGThree mem rose", 0),
                        ("m1g7_latency_s", "mOneGSeven latency one", 1), ("m1g3_latency_s", "mOneGThree latency one", 1)):
        bruto(k, casas, n)
    reg.num("lr latency one", ex["he_logreg.json"]["latency_ms_per_batch_mean"] / 1000, 2,
            f"{S}:extras.he_logreg.json.latency_ms_per_batch_mean (ms -> s)")

    # ---------------- Coorte e Fig. 1 ----------------
    bj = json.loads((RAIZ / "data/processed/physionet2012_build.json").read_text())
    BJ = "data/processed/physionet2012_build.json"
    reg.num("n features", bj["n_features"], 0, BJ + ":n_features")
    reg.num("n stays", bj["n_stays"], 0, BJ + ":n_stays")
    reg.num("n deaths", bj["deaths"], 0, BJ + ":deaths")
    reg.num("prevalence", bj["prevalence"], 1, BJ + ":prevalence", escala=100)
    reg.num("relu domain", 5, 0, "src/he_inference.py:RELU_DOMAIN = (-5.0, 5.0)", rotulo="assumido",
            obs="domínio de ajuste de Chebyshev")

    # ---------------- Fig. 2 ----------------
    bruto("fig2a_prevalence", 1, "fig two prevalence", escala=100)

    # ---------------- Etapa 04b: M2 (validação externa, tipo de UTI, medições no job M2) ----------------
    m2_secao(reg, bruto, cache)

    # ---------------- Etapa 05: números usados só no texto do artigo ----------------
    texto_secao(reg, summ, pa, rob)

    # ---------------- Etapa 05c: análises pós-revisão (W2, W3, W5), exploratórias ----------------
    pos_revisao_secao(reg)

    reg.escrever()
    print(f"{len(reg.itens)} macros -> {OUT_TEX.relative_to(RAIZ)}, {OUT_CSV.relative_to(RAIZ)}")


def t_ci(vals):
    """Média e IC 95% t (mesma regra das campanhas), só biblioteca padrão + tabela t para n = 10."""
    import statistics
    n = len(vals)
    assert n == 10, n
    t975 = 2.2621571627409915  # scipy.stats.t.ppf(0.975, 9)
    m = statistics.fmean(vals)
    h = t975 * statistics.stdev(vals) / n ** 0.5
    return m, m - h, m + h


def m2_secao(reg, bruto, cache):
    M2E, M2T, M2A = R / "m2_externa", R / "m2_icu_tipo", R / "m2_apollo"
    OBS = "exploratório (M2)"
    # --- eICU-CRD Demo, sem retreino: coorte principal (>= 48 h) e de sensibilidade (>= 24 h) ---
    for pasta, coorte in (("eicu_demo", "eicuMain"), ("eicu_demo_min24h", "eicuSens")):
        F = f"data/results/m2_externa/{pasta}/validacao_externa.json"
        e = json.loads((M2E / pasta / "validacao_externa.json").read_text())
        reg.num(f"{coorte} n", e["n"], 0, F + ":n")
        reg.num(f"{coorte} deaths", e["deaths"], 0, F + ":deaths")
        reg.num(f"{coorte} hospitals", e["n_hospitals"], 0, F + ":n_hospitals")
        reg.num(f"{coorte} prevalence", e["prevalence"], 1, F + ":prevalence", escala=100)
        for metodo, chave in (("plaintext", "relu"), ("relu_swap_poly7_cleartext", "swapSeven"),
                              ("aat7", "mOneGSeven"), ("aat3", "mOneGThree")):
            mt = e["methods"][metodo]
            reg.num(f"{coorte} {chave} auroc", mt["auroc_mean"], 3, F + f":methods.{metodo}.auroc_mean", obs=OBS)
            reg.num(f"{coorte} {chave} auroc lo", mt["auroc_patient_boot_ci95"][0], 3,
                    F + f":methods.{metodo}.auroc_patient_boot_ci95[0]", obs=OBS)
            reg.num(f"{coorte} {chave} auroc hi", mt["auroc_patient_boot_ci95"][1], 3,
                    F + f":methods.{metodo}.auroc_patient_boot_ci95[1]", obs=OBS)
            reg.num(f"{coorte} {chave} ece", mt["recalibrated"]["ece"][0], 3,
                    F + f":methods.{metodo}.recalibrated.ece[0]", obs=OBS + "; recalibração transportada do PhysioNet")
        for p in e["paired"]:
            nome = {"aat7 - plaintext": "mOneGSeven minus relu",
                    "relu_swap_poly7_cleartext - plaintext": "swapSeven minus relu",
                    "aat7 - relu_swap_poly7_cleartext": "mOneGSeven minus swapSeven",
                    "aat3 - plaintext": "mOneGThree minus relu"}[p["contrast"]]
            reg.num(f"{coorte} {nome}", p["mean"], 3, F + f":paired[{p['contrast']}].mean", sinal=True, obs=OBS)
            reg.num(f"{coorte} {nome} lo", p["patient_boot_ci95"][0], 3,
                    F + f":paired[{p['contrast']}].patient_boot_ci95[0]", sinal=True, obs=OBS)
            reg.num(f"{coorte} {nome} hi", p["patient_boot_ci95"][1], 3,
                    F + f":paired[{p['contrast']}].patient_boot_ci95[1]", sinal=True, obs=OBS)
        a = e["apache"]
        reg.num(f"{coorte} apache n", a["n"], 0, F + ":apache.n")
        reg.num(f"{coorte} apache deaths", a["deaths"], 0, F + ":apache.deaths")
        reg.num(f"{coorte} apache auroc", a["auroc_apache"], 3, F + ":apache.auroc_apache", obs=OBS)
        reg.num(f"{coorte} apache mOneGSeven same", a["auroc_aat7_same_patients"], 3,
                F + ":apache.auroc_aat7_same_patients", obs=OBS)
        reg.num(f"{coorte} apache relu same", a["auroc_plaintext_same_patients"], 3,
                F + ":apache.auroc_plaintext_same_patients", obs=OBS)
        for k, nome in (("aat7_minus_apache", "mOneGSeven minus apache"), ("plaintext_minus_apache", "relu minus apache")):
            reg.num(f"{coorte} {nome}", a[k]["mean"], 3, F + f":apache.{k}.mean", sinal=True, obs=OBS)
            reg.num(f"{coorte} {nome} lo", a[k]["patient_boot_ci95"][0], 3, F + f":apache.{k}.patient_boot_ci95[0]",
                    sinal=True, obs=OBS)
            reg.num(f"{coorte} {nome} hi", a[k]["patient_boot_ci95"][1], 3, F + f":apache.{k}.patient_boot_ci95[1]",
                    sinal=True, obs=OBS)
    import re as _re
    nb = int(_re.search(r"^N_BOOT = (\d+)", (RAIZ / "scripts/external_validation_m1.py").read_text(), _re.M).group(1))
    reg.num("eicu n boot", nb, 0, "scripts/external_validation_m1.py:N_BOOT", rotulo="assumido",
            obs="reamostras estratificadas de pacientes")
    bj = json.loads((RAIZ / "data/processed/eicu_demo_build.json").read_text())
    reg.num("eicuMain micu share", bj["icu_category_counts"]["micu"] / bj["n_stays"], 0,
            "data/processed/eicu_demo_build.json:icu_category_counts.micu / n_stays", escala=100, obs="em %")

    # --- eICU sob CKKS (job M2): 10 redes M1 g7, um lote cada ---
    F = "data/results/m2_apollo/eicu_resumo.json"
    ec = json.loads((M2A / "eicu_resumo.json").read_text())
    au = [r["auroc_he"] for r in ec["runs"]]
    mm, lo, hi = t_ci(au)
    reg.num("eicu ckks auroc", mm, 4, F + ":runs[].auroc_he (média)", obs=OBS)
    reg.num("eicu ckks auroc lo", lo, 4, F + ":runs[].auroc_he (IC 95% t)", obs=OBS)
    reg.num("eicu ckks auroc hi", hi, 4, F + ":runs[].auroc_he (IC 95% t)", obs=OBS)
    reg.num("eicu clear auroc", sum(r["auroc_clear"] for r in ec["runs"]) / len(ec["runs"]), 4,
            F + ":runs[].auroc_clear (média)", obs=OBS)
    reg.add("eicu ckks auroc err max", repr(max(abs(r["auroc_he"] - r["auroc_clear"]) for r in ec["runs"])),
            sci(max(abs(r["auroc_he"] - r["auroc_clear"]) for r in ec["runs"])), F + ":max |auroc_he - auroc_clear|",
            "medido", "modo matemático")
    reg.add("eicu ckks prob err max", repr(max(r["max_abs_prob_diff"] for r in ec["runs"])),
            sci(max(r["max_abs_prob_diff"] for r in ec["runs"])), F + ":max runs[].max_abs_prob_diff", "medido",
            "modo matemático")
    reg.num("eicu ckks pass", sum(r["wall_s"] for r in ec["runs"]) / len(ec["runs"]), 1, F + ":runs[].wall_s (média)",
            obs="job M2: compare só dentro do job")

    # --- lote cheio (job M2), rede M1 g7 da réplica 0 ---
    F = "data/results/m2_apollo/slots.json"
    sl = json.loads((M2A / "slots.json").read_text())
    r24 = next(r for r in sl["runs"] if r["batch_slots"] == 2400)
    r16 = next(r for r in sl["runs"] if r["batch_slots"] == 16384)
    assert r24["real_records"] == r16["real_records"] == 2400
    OBSJ = "job M2 (nó ~1,6x mais lento que na campanha M1): compare só dentro do job"
    reg.num("slots full batch", r24["batch_slots"], 0, F + ":runs[2400].batch_slots")
    reg.num("slots capacity", r16["batch_slots"], 0, F + ":runs[16384].batch_slots", rotulo="assumido",
            obs="capacidade de n = 2^15 (n/2 posições)")
    reg.num("slots full latency", r24["wall_s"], 3, F + ":runs[2400].wall_s", obs=OBSJ)
    reg.num("slots full latency one", r24["wall_s"], 1, F + ":runs[2400].wall_s", obs=OBSJ + "; 1 casa, texto")
    reg.num("slots full s per record", r24["ms_per_real_record"] / 1000, 3, F + ":runs[2400].ms_per_real_record (ms -> s)",
            obs=OBSJ)
    reg.num("slots full ms per record", r24["ms_per_real_record"], 1, F + ":runs[2400].ms_per_real_record", obs=OBSJ)
    reg.num("slots cap latency", r16["wall_s"], 3, F + ":runs[16384].wall_s", obs=OBSJ)
    reg.num("slots cap latency one", r16["wall_s"], 1, F + ":runs[16384].wall_s", obs=OBSJ + "; 1 casa, texto")
    reg.num("slots cap s per slot", r16["ms_per_slot_at_capacity"] / 1000, 3,
            F + ":runs[16384].ms_per_slot_at_capacity (ms -> s)", obs=OBSJ)
    reg.num("slots cap ms per slot", r16["ms_per_slot_at_capacity"], 1, F + ":runs[16384].ms_per_slot_at_capacity",
            obs=OBSJ)
    assert r24["auroc_he"] == r24["auroc_clear"] == r16["auroc_he"]
    reg.num("slots auroc", r24["auroc_he"], 4, F + ":runs[].auroc_he (réplica 0, CKKS = claro)")

    # --- rede rasa estilo C030 (48-16-1, x^2, n = 2^13), job M2 ---
    F = "data/results/m2_apollo/c030.json"
    c = json.loads((M2A / "c030.json").read_text())
    assert c["architecture"].startswith("48-16-1") and c["ckks"]["poly_modulus_degree"] == 8192
    au = [r["auroc_he"] for r in c["runs"]]
    mm, lo, hi = t_ci(au)
    reg.num("shallow auroc", mm, 4, F + ":runs[].auroc_he (média)", obs=OBS)
    reg.num("shallow auroc lo", lo, 4, F + ":runs[].auroc_he (IC 95% t)", obs=OBS)
    reg.num("shallow auroc hi", hi, 4, F + ":runs[].auroc_he (IC 95% t)", obs=OBS)
    reg.add("shallow ckks auroc err max", repr(max(abs(r["auroc_he"] - r["auroc_clear"]) for r in c["runs"])),
            sci(max(abs(r["auroc_he"] - r["auroc_clear"]) for r in c["runs"])), F + ":max |auroc_he - auroc_clear|",
            "medido", "modo matemático")
    reg.add("shallow ckks prob err max", repr(max(r["max_abs_prob_diff"] for r in c["runs"])),
            sci(max(r["max_abs_prob_diff"] for r in c["runs"])), F + ":max runs[].max_abs_prob_diff", "medido",
            "modo matemático")
    lat = sum(r["wall_s"] for r in c["runs"]) / len(c["runs"])
    reg.num("shallow latency", lat, 3, F + ":runs[].wall_s (média; lote de 2.400 registros)", obs=OBSJ)
    reg.num("shallow latency two", lat, 2, F + ":runs[].wall_s (média)", obs=OBSJ + "; 2 casas, texto")
    per = sum(r["ms_per_real_record"] for r in c["runs"]) / len(c["runs"])
    reg.num("shallow s per record", per / 1000, 5, F + ":runs[].ms_per_real_record (média; ms -> s)", obs=OBSJ)
    reg.num("shallow ms per record", per, 2, F + ":runs[].ms_per_real_record (média)", obs=OBSJ)
    reg.num("shallow batch", c["n_test"], 0, F + ":n_test (um lote)")
    reg.num("shallow slots", c["batch_slots"], 0, F + ":batch_slots", rotulo="assumido")
    reg.num("shallow chain bits", sum(c["ckks"]["coeff_mod_bit_sizes"]), 0, F + ":ckks.coeff_mod_bit_sizes (soma)",
            rotulo="assumido")
    reg.num("shallow depth", len(c["ckks"]["coeff_mod_bit_sizes"]) - 2, 0, F + ":ckks.coeff_mod_bit_sizes (primos - 2)",
            rotulo="estimado")
    reg.num("shallow mem", c["memory"]["cgroup_memory_peak_bytes"] / 1e9, 2,
            F + ":memory.cgroup_memory_peak_bytes (GB)", obs="pico do job na parte C030")
    reg.num("deep over shallow latency", r24["wall_s"] / lat, 0,
            f"{F}:runs[].wall_s x data/results/m2_apollo/slots.json:runs[2400].wall_s (razão, mesmo job, lote de 2.400)",
            rotulo="estimado", obs=OBSJ)
    for k, nome, casas, sinal in (("c030_dauroc_mean", "shallow dauroc", 4, True), ("c030_dauroc_lo", "shallow dauroc lo", 4, True),
                                  ("c030_dauroc_hi", "shallow dauroc hi", 4, True),
                                  ("m1g7_minus_c030_mean", "mOneGSeven minus shallow", 4, True),
                                  ("m1g7_minus_c030_lo", "mOneGSeven minus shallow lo", 4, True),
                                  ("m1g7_minus_c030_hi", "mOneGSeven minus shallow hi", 4, True),
                                  ("m1g7_minus_c030_t_p", "mOneGSeven minus shallow p", 3, False),
                                  ("m1g7_minus_c030_signflip_p", "mOneGSeven minus shallow signflip p", 3, False)):
        bruto(k, casas, nome, sinal=sinal)

    # --- tipo de UTI (PhysioNet): subgrupos e deixa um tipo fora ---
    F = "data/results/m2_icu_tipo/subgrupos_tipo_uti.json"
    sg = json.loads((M2T / "subgrupos_tipo_uti.json").read_text())
    dif = [sg[t]["he_aat7_minus_plaintext"][0] for t in sorted(sg)]
    reg.num("subgroup mOneGSeven minus relu min", min(dif), 3, F + ":min he_aat7_minus_plaintext[0]", sinal=True, obs=OBS)
    reg.num("subgroup mOneGSeven minus relu max", max(dif), 3, F + ":max he_aat7_minus_plaintext[0]", sinal=True, obs=OBS)
    F = "data/results/m2_icu_tipo/deixa_um_tipo_fora.json"
    lo_ = json.loads((M2T / "deixa_um_tipo_fora.json").read_text())
    tipos = sorted(lo_)
    reg.num("loio n types", len(tipos), 0, F + " (tipos de UTI)")
    for k, nome in (("relu", "relu"), ("swap7", "swapSeven"), ("aat7", "mOneGSeven")):
        v = sum(lo_[t][k][0] for t in tipos) / len(tipos)
        reg.num(f"loio {nome} auroc", v, 3, F + f":média simples de {k}[0] nos {len(tipos)} tipos", obs=OBS)
    for k, nome in (("aat7_minus_relu", "mOneGSeven minus relu"), ("aat7_minus_swap7", "mOneGSeven minus swapSeven")):
        v = sum(lo_[t][k][0] for t in tipos) / len(tipos)
        reg.num(f"loio {nome}", v, 3, F + f":média simples de {k}[0] nos {len(tipos)} tipos", sinal=True, obs=OBS)
        reg.num(f"loio {nome} count pos", sum(lo_[t][k][0] >= 0 for t in tipos), 0,
                F + f":nº de tipos com {k}[0] >= 0", obs=OBS)
    for t in tipos:
        nome = {"CCU": "ccu", "CSRU": "csru", "MICU": "micu", "SICU": "sicu"}[t]
        for k, kk in (("relu", "relu"), ("aat7", "mOneGSeven")):
            reg.num(f"loio {nome} {kk} auroc", lo_[t][k][0], 3, F + f":{t}.{k}[0]", obs=OBS)


def texto_secao(reg, summ, pa, rob):
    """Etapa 05: números citados no texto que ainda não tinham macro. Mesmo padrão (fonte + rótulo)."""
    S = "data/results/m1_jbhi/m1_summary.json"
    OBS = "exploratório"
    # --- recuperação relativa e robustez do H3 ---
    rec = pa[("he_aat7", "relu_swap_poly7_cleartext")]["diff_mean"]
    loss = -pa[("relu_swap_poly7_cleartext", "plaintext")]["diff_mean"]
    reg.num("recovered seven share", 100 * rec / loss, 0,
            f"{S}:paired_auroc[he_aat7 - swap7].diff_mean / -paired_auroc[swap7 - plaintext].diff_mean (em %)",
            rotulo="estimado", obs="razão de duas médias medidas")
    RB = "data/results/m1_jbhi/robustez/robustez_h3.json"
    reg.num("rob n boot", rob["n_boot"], 0, RB + ":n_boot", rotulo="assumido")
    cs = {c["contrast"]: c for c in rob["contrasts"]}
    c0 = cs["he_aat7 - plaintext"]
    reg.num("hThree margin signflip p", c0["signflip_p_one_sided_vs_margin"], 2,
            RB + ":contrasts[he_aat7 - plaintext].signflip_p_one_sided_vs_margin")
    reg.num("hThree patient share below", c0["patient_boot_share_below_margin"], 0,
            RB + ":contrasts[he_aat7 - plaintext].patient_boot_share_below_margin (em %)", escala=100)
    reg.num("hThree twolevel share below", c0["twolevel_boot_share_below_margin"], 0,
            RB + ":contrasts[he_aat7 - plaintext].twolevel_boot_share_below_margin (em %)", escala=100)
    for nome, chave in (("he_aat7 - relu_swap_poly7_cleartext", "recoveredSeven"),
                        ("relu_swap_poly7_cleartext - plaintext", "swapSevenClear")):
        c = cs[nome]
        reg.num(f"{chave} signflip p", c["signflip_p_two_sided_vs_0"], 3, RB + f":contrasts[{nome}].signflip_p_two_sided_vs_0")
        reg.num(f"{chave} patient lo", c["patient_boot_ci95"][0], 4, RB + f":contrasts[{nome}].patient_boot_ci95[0]", sinal=True)
        reg.num(f"{chave} patient hi", c["patient_boot_ci95"][1], 4, RB + f":contrasts[{nome}].patient_boot_ci95[1]", sinal=True)
    # --- benefício líquido e pontos de operação: diferenças pareadas com a ReLU (exploratório) ---
    T = "data/results/m1_jbhi/avaliacao_clinica/tabelas/"
    nbd = ler_csv(M1C / "net_benefit_diferenca_pareada.csv")
    for comp, chave in (("relu_swap_poly7_cleartext - plaintext", "swapSeven"), ("he_aat7 - plaintext", "mOneGSeven")):
        for pt, nome in (("0.1", "ten"), ("0.2", "twenty"), ("0.3", "thirty")):
            r = linha(nbd, comparison=comp, threshold_probability=pt)
            base = T + f"net_benefit_diferenca_pareada.csv[{comp},{pt}]"
            reg.num(f"nbDiff {chave} {nome}", r["diff_mean"], 4, base + ".diff_mean", sinal=True, obs=OBS)
            reg.num(f"nbDiff {chave} {nome} lo", r["diff_ci95_low"], 4, base + ".diff_ci95_low", sinal=True, obs=OBS)
            reg.num(f"nbDiff {chave} {nome} hi", r["diff_ci95_high"], 4, base + ".diff_ci95_high", sinal=True, obs=OBS)
    opd = ler_csv(M1C / "pontos_de_operacao_diferenca_pareada.csv")
    for comp, chave, metrica in (("relu_swap_poly7_cleartext - plaintext", "swapSeven", "specificity"),
                                 ("he_aat7 - plaintext", "mOneGSeven", "specificity"),
                                 ("he_aat7 - plaintext", "mOneGSeven", "sensitivity")):
        r = linha(opd, comparison=comp, rule="risco recalibrado >= 0.10", metric=metrica)
        base = T + f"pontos_de_operacao_diferenca_pareada.csv[{comp},risco>=0.10,{metrica}]"
        curto = "spec" if metrica == "specificity" else "sens"
        for col, suf in (("diff_mean", ""), ("diff_ci95_low", " lo"), ("diff_ci95_high", " hi")):
            reg.num(f"{curto}Diff {chave} ten{suf}", r[col], 1, base + f".{col} (pontos percentuais)", sinal=True,
                    escala=100, obs=OBS)
    cal = linha(ler_csv(M1C / "calibracao_resumo.csv"), method="he_aat7", version="recalibrated")
    reg.num("mOneGSeven slope", cal["calibration_slope_mean"], 2,
            T + "calibracao_resumo.csv[he_aat7,recalibrated].calibration_slope_mean")
    reg.num("nb threshold mid", 20, 0, "scripts/clinical_utility.py:RISK_THRESHOLDS (0.20, em %)", rotulo="assumido")
    reg.num("nb threshold hi", 30, 0, "scripts/clinical_utility.py:RISK_THRESHOLDS (0.30, em %)", rotulo="assumido")
    # --- desenho: sementes, divisão, pré-processamento ---
    reg.num("seed first", 42, 0, "src/experiments/run_m1.py:273 (train_seed = 42 + index)", rotulo="assumido")
    reg.num("seed last", 42 + summ["replicas"] - 1, 0, "src/experiments/run_m1.py:273 (42 + 9)", rotulo="assumido")
    reg.num("split seed", 42, 0, "src/experiments/run_replications.py:45 (SPLIT_SEED)", rotulo="assumido")
    bj = json.loads((RAIZ / "data/processed/physionet2012_build.json").read_text())
    BJ = "data/processed/physionet2012_build.json"
    reg.num("test fraction", 20, 0, "src/datagen/preprocessing.py:19 (test_size=0.2, em %)", rotulo="assumido")
    n_test = round(bj["n_stays"] * 0.2)
    reg.num("n train", bj["n_stays"] - n_test, 0, BJ + ":n_stays x (1 - 0,2)", rotulo="estimado",
            obs="divisão estratificada; confere com n_test = 2.400 das execuções")
    reg.num("val fraction", 10, 0, "src/experiments/run_replications.py:51 (VALIDATION_FRACTION, em %)",
            rotulo="assumido")
    reg.num("n val", round((bj["n_stays"] - n_test) * 0.1), 0, "9.600 x 0,10", rotulo="estimado")
    reg.num("missing threshold", 40, 0, "src/datagen/preprocessing.py:16 (MAX_MISSING_RATE, em %)", rotulo="assumido")
    reg.num("n high missing", sum(v > 0.40 for v in bj["missing_rate"].values()), 0,
            BJ + ":missing_rate (> 0,40, coorte inteira, como preprocessing.py:25-26)")
    reg.num("clip bound", 1, 0, "src/datagen/preprocessing.py:48 (clip(-1, 1))", rotulo="assumido")
    # --- CKKS e treino ciente (parâmetros de projeto) ---
    reg.num("scale bits", 40, 0, "src/he_inference.py:90 (global_scale = 2^40 para n = 2^15)", rotulo="assumido")
    reg.num("security bits", 128, 0, "src/experiments/run_replications.py:46 (LAMBDA_BITS)", rotulo="assumido")
    pf = json.loads((R / "param_feasibility.json").read_text())
    row = next(r for r in pf["context_construction"] if r["chain"].startswith("deg7"))
    reg.num("chain primes deg seven", row["chain_primes"], 0, "data/results/param_feasibility.json:deg7.chain_primes",
            rotulo="assumido")
    for chave, texto, fonte in (("lambda grid", "10^{-2}", "src/experiments/run_m1.py:51 (LAMBDAS = (0, 1e-2))"),
                                ("aat lr scratch", "5\\times10^{-4}", "src/experiments/run_m1.py:55"),
                                ("aat lr finetune", "10^{-4}", "src/experiments/run_m1.py:56"),
                                ("aat weight decay", "3\\times10^{-3}", "src/experiments/run_m1.py:58"),
                                ("dp delta", "10^{-5}", "src/train_dpsgd.py:24 (delta=1e-5)")):
        reg.txt(chave, texto, fonte, "assumido", "modo matemático")
    for chave, v, fonte in (("aat epochs scratch", 60, "src/experiments/run_m1.py:55"),
                            ("aat epochs finetune", 40, "src/experiments/run_m1.py:56"),
                            ("aat batch", 256, "src/experiments/run_m1.py:59"),
                            ("aat patience", 8, "src/experiments/run_m1.py:60"),
                            ("aat grad clip", 5, "src/experiments/run_m1.py:61"),
                            ("dp epsilon target", 1, "src/train_dpsgd.py:24 (epsilon=1.0)")):
        reg.num(chave, v, 0, fonte, rotulo="assumido")
    sel = summ["aat_selected_configurations"]["7"]
    reg.num("sel seven scratch", sel["scratch/lambda=0.0"], 0, f"{S}:aat_selected_configurations.7.scratch/lambda=0.0")
    reg.num("sel seven finetune", sel["finetune/lambda=0.0"], 0, f"{S}:aat_selected_configurations.7.finetune/lambda=0.0")
    c = json.loads((R / "m2_apollo/c030.json").read_text())
    reg.txt("shallow arch", "48--16--1", "data/results/m2_apollo/c030.json:architecture", "assumido")
    reg.num("small log n", 13, 0, "data/results/m2_apollo/c030.json:ckks.poly_modulus_degree = 8192; src/he_logreg.py",
            rotulo="assumido", obs="n = 2^13 da rede rasa e da regressão logística")
    reg.txt("cpu model", "AMD EPYC 7713", "data/results/m2_apollo/c030.json:host.cpu_model; manifestos M1", "declarado",
            "manifestos fora do git (D1)")
    for k, nome in (("tenseal", "tenseal version"), ("torch", "torch version"), ("python", "python version")):
        reg.txt(nome, c["host"]["versions"][k].split("+")[0], f"data/results/m2_apollo/c030.json:host.versions.{k}",
                "declarado")
    # --- latência entre jobs (só para dizer que não se comparam) ---
    sl = json.loads((R / "m2_apollo/slots.json").read_text())
    r24 = next(r for r in sl["runs"] if r["batch_slots"] == 2400)
    m1 = summ["per_method"]["he_aat7"]["latency_ms_per_batch_mean"] / 1000
    reg.num("job slowdown", r24["wall_s"] / m1, 1,
            "data/results/m2_apollo/slots.json:runs[2400].wall_s / m1_summary.json:per_method.he_aat7.latency_ms_per_batch_mean",
            rotulo="estimado", obs="razão de passagens em jobs diferentes; só para justificar a regra de não comparar")
    # --- eICU: deslocamento de dados ---
    eb = json.loads((RAIZ / "data/processed/eicu_demo_build.json").read_text())
    EB = "data/processed/eicu_demo_build.json"
    reg.num("eicu stays per hospital", eb["n_stays"] / eb["n_hospitals"], 0, EB + ":n_stays / n_hospitals",
            rotulo="estimado")
    for k, nome in (("sysabp_mean", "eicu miss invasive bp"), ("lactate_mean", "eicu miss lactate"),
                    ("tropt_mean", "eicu miss troponin t")):
        reg.num(nome, eb["missing_rate"][k], 0, EB + f":missing_rate.{k} (em %)", escala=100)
    reg.num("physio miss invasive bp", bj["missing_rate"]["sysabp_mean"], 0, BJ + ":missing_rate.sysabp_mean (em %)",
            escala=100)
    # --- constantes de desenho citadas no texto ---
    reg.num("ablation degree", 3, 0, "src/experiments/run_m1.py:47 (DEGREES = (7, 3))", rotulo="assumido")
    reg.num("window hours", 48, 0, "scripts/build_physionet2012_cohort.py:5 (first 48 h); scripts/build_eicu_demo_cohort.py:54",
            rotulo="assumido")
    reg.num("eicu sens hours", 24, 0, "scripts/build_eicu_demo_cohort.py:12 (--min-hours 24)", rotulo="assumido")
    reg.num("ece bins", 10, 0, "src/train_plaintext.py:24 (n_bins=10)", rotulo="assumido")
    # --- campanha sintética (estudo de sistema anterior), uma frase ---
    tp = ler_csv(R / "resultados_finais/tabelas/testes_estatisticos_pareados.csv")
    r = linha(tp, comparacao="AUROC: cleartext poly-7 - Plaintext (approximation effect)")
    F = "data/results/resultados_finais/tabelas/testes_estatisticos_pareados.csv[cleartext poly-7 - Plaintext]"
    reg.num("synth swap seven dauroc", r["diferenca_media"], 4, F + ".diferenca_media", sinal=True)
    reg.num("synth swap seven dauroc lo", r["ic95_inf"], 4, F + ".ic95_inf", sinal=True)
    reg.num("synth swap seven dauroc hi", r["ic95_sup"], 4, F + ".ic95_sup", sinal=True)


def pos_revisao_secao(reg):
    """Etapa 05c: W2 (pré-processamento isolado), W3 (orçamento de treino) e W5 (calibração externa). Exploratório."""
    OBS = "pós-revisão, exploratório"
    PR = R / "m1_jbhi/pos_revisao"
    # --- W2 ---
    F = "data/results/m1_jbhi/pos_revisao/sensibilidade_preproc.json"
    s = json.loads((PR / "sensibilidade_preproc.json").read_text())
    cs = {(c["group"], c["contrast"]): c["stats"] for c in s["contrasts"]}

    def st(chave, grupo, contraste, p=False, loo=False):
        x = cs[(grupo, contraste)]
        base = F + f":contrasts[{grupo} | {contraste}].stats"
        reg.num(chave, x["mean"], 4, base + ".mean", sinal=True, obs=OBS)
        reg.num(chave + " lo", x["ci95_t"][0], 4, base + ".ci95_t[0]", sinal=True, obs=OBS)
        reg.num(chave + " hi", x["ci95_t"][1], 4, base + ".ci95_t[1]", sinal=True, obs=OBS)
        if p:
            reg.num(chave + " p", x["p_signflip"], 3, base + ".p_signflip", obs=OBS)
        return x

    st("wTwo iso mOne minus relu", "dentro do braco isolado", "M1 g7 - ReLU", p=True)
    st("wTwo iso mOne minus swap", "dentro do braco isolado", "M1 g7 - troca g7")
    dd = st("wTwo dd mOne minus relu", "isolado - original (diferenca das diferencas)", "M1 g7 - ReLU", p=True)
    shifts = [abs(cs[("isolado - original (AUROC do metodo)", k)]["mean"]) for k in ("ReLU", "troca g7", "M1 g7")]
    reg.num("wTwo max method shift", max(shifts), 4,
            F + ":contrasts[isolado - original (AUROC do metodo)].stats.mean (máximo em módulo)", obs=OBS)
    camp = cs[("dentro do braco campanha", "M1 g7 - ReLU")]
    i44 = max(range(len(camp["per_seed"])), key=lambda i: camp["per_seed"][i])
    seed = s["seeds"][i44]
    reg.num("wTwo outlier seed", seed, 0, F + ":seeds[argmax per_seed campanha M1 g7 - ReLU]", obs=OBS)
    reg.num("wTwo outlier seed diff", camp["per_seed"][i44], 4, F + ":contrasts[campanha | M1 g7 - ReLU].per_seed", sinal=True,
            obs=OBS)
    reg.num("wTwo dd without outlier", dd["leave_one_seed_out_means"][i44], 4,
            F + ":contrasts[isolado - original | M1 g7 - ReLU].leave_one_seed_out_means[semente 44]", sinal=True, obs=OBS)
    reg.num("hThree loo min", min(camp["leave_one_seed_out_means"]), 4,
            F + ":contrasts[campanha | M1 g7 - ReLU].leave_one_seed_out_means (mínimo)", sinal=True, obs=OBS + " (pós hoc)")
    reg.num("hThree loo max", max(camp["leave_one_seed_out_means"]), 4,
            F + ":contrasts[campanha | M1 g7 - ReLU].leave_one_seed_out_means (máximo)", sinal=True, obs=OBS + " (pós hoc)")
    # --- W3 ---
    F = "data/results/m1_jbhi/pos_revisao/controle_orcamento.json"
    c = json.loads((PR / "controle_orcamento.json").read_text())
    cc = {x["contrast"]: x["stats"] for x in c["contrasts"]}
    for chave, nome in (("wThree relu budget minus ref", "ReLU orcamento (selecionada) - ReLU referencia"),
                        ("wThree mOne minus relu budget", "M1 g7 selecionado - ReLU orcamento (selecionada)"),
                        ("wThree mOne scratch minus relu scratch", "M1 g7 scratch - ReLU scratch (lambda na validacao)"),
                        ("wThree mOne scratch minus finetune", "M1 g7 scratch - M1 g7 finetune")):
        x = cc[nome]
        base = F + f":contrasts[{nome}].stats"
        reg.num(chave, x["mean"], 4, base + ".mean", sinal=True, obs=OBS)
        reg.num(chave + " lo", x["ci95_t"][0], 4, base + ".ci95_t[0]", sinal=True, obs=OBS)
        reg.num(chave + " hi", x["ci95_t"][1], 4, base + ".ci95_t[1]", sinal=True, obs=OBS)
    n_inativas = sum(v for arm in s["lambda_penalty_inactive"].values() for sd in arm.values() for v in sd.values())
    n_inativas += sum(v for arm in c["lambda_penalty_inactive"].values() for sd in arm.values() for v in sd.values())
    reg.num("lambda identical runs", n_inativas, 0,
            "sensibilidade_preproc.json + controle_orcamento.json:lambda_penalty_inactive (contagem de True)", obs=OBS)
    # --- W5 ---
    F = "data/results/m2_externa/calibracao_externa/calibracao_externa.json"
    e = json.loads((R / "m2_externa/calibracao_externa/calibracao_externa.json").read_text())
    for coorte, nome in (("eicu_demo", "eicuMain"), ("eicu_demo_min24h", "eicuSens")):
        co = e["cohorts"][coorte]
        reg.num(f"{nome} treat all nb ten", co["treat_all_nb"]["0.1"], 3, F + f":cohorts.{coorte}.treat_all_nb.0.1", obs=OBS)
        for met, chave in (("plaintext", "relu"), ("relu_swap_poly7_cleartext", "swapSeven"), ("aat7", "mOneGSeven"),
                           ("aat3", "mOneGThree")):
            mt = co["methods"][met]
            base = F + f":cohorts.{coorte}.methods.{met}"
            for k, kk, casas in (("observed_expected", "oe", 2), ("nb_10", "nb ten", 3)):
                reg.num(f"{nome} {chave} {kk}", mt["point"][k], casas, base + f".point.{k}", obs=OBS)
                reg.num(f"{nome} {chave} {kk} lo", mt["ci95"][k][0], casas, base + f".ci95.{k}[0]", obs=OBS)
                reg.num(f"{nome} {chave} {kk} hi", mt["ci95"][k][1], casas, base + f".ci95.{k}[1]", obs=OBS)
        mt = co["methods"]["aat7"]["point"]
        base = F + f":cohorts.{coorte}.methods.aat7.point"
        reg.num(f"{nome} mOneGSeven citl", mt["calibration_in_the_large"], 2, base + ".calibration_in_the_large",
                sinal=True, obs=OBS)
        reg.num(f"{nome} mOneGSeven cal slope", mt["calibration_slope"], 2, base + ".calibration_slope", obs=OBS)
        reg.num(f"{nome} mOneGSeven mean risk", mt["mean_predicted_risk"], 3, base + ".mean_predicted_risk", obs=OBS)
        pn = co["paired_nb"]["aat7 - plaintext"]["nb_10"]
        base = F + f":cohorts.{coorte}.paired_nb[aat7 - plaintext].nb_10"
        reg.num(f"{nome} nb diff mOne relu", pn["diff"], 3, base + ".diff", sinal=True, obs=OBS)
        reg.num(f"{nome} nb diff mOne relu lo", pn["ci95"][0], 3, base + ".ci95[0]", sinal=True, obs=OBS)
        reg.num(f"{nome} nb diff mOne relu hi", pn["ci95"][1], 3, base + ".ci95[1]", sinal=True, obs=OBS)
    reg.num("eicu main prevalence three", e["cohorts"]["eicu_demo"]["prevalence"], 3, F + ":cohorts.eicu_demo.prevalence",
            obs="3 casas, para comparar com o risco médio")
    oes = [e["cohorts"][k]["methods"][m]["point"]["observed_expected"] for k in e["cohorts"] for m in e["cohorts"][k]["methods"]]
    reg.num("eicu oe min", min(oes), 2, F + ":min observed_expected (todos os modelos e coortes)", obs=OBS)
    reg.num("eicu oe max", max(oes), 2, F + ":max observed_expected (todos os modelos e coortes)", obs=OBS)
    bj = json.loads((RAIZ / "data/processed/physionet2012_build.json").read_text())
    n_tr = bj["n_stays"] - round(bj["n_stays"] * 0.2)
    reg.num("n inner train", n_tr - round(n_tr * 0.1), 0, "9.600 - 960 (treino interno de cada semente; README pos_revisao)",
            rotulo="estimado")
    resid = [abs(x["mean"]) for x in (camp, cs[("dentro do braco isolado", "M1 g7 - ReLU")],
                                       cc["M1 g7 scratch - ReLU scratch (lambda na validacao)"])]
    reg.num("residual lo", min(resid), 3, "mín |M1 g7 - ReLU| entre campanha (H3), W2 isolado e W3 scratch pareado",
            rotulo="estimado", obs=OBS)
    reg.num("residual hi", max(resid), 3, "máx |M1 g7 - ReLU| entre campanha (H3), W2 isolado e W3 scratch pareado",
            rotulo="estimado", obs=OBS)
    # --- W4: leitura dos limiares e janela do SAPS ---
    reg.num("nb odds ten", (1 - 0.10) / 0.10, 0, "estimado: (1 - t)/t com t = 0,10 (avaliações desnecessárias aceitas por óbito identificado)",
            rotulo="estimado")
    reg.num("nb odds thirty", (1 - 0.30) / 0.30, 1, "estimado: (1 - t)/t com t = 0,30", rotulo="estimado")
    reg.num("saps hours", 24, 0, "docs/artigo/referencias/citacoes.md [E03, fontes primárias]: 'first 24 h after ICU admission'",
            rotulo="literatura")
    # --- W11: diferença média CKKS - claro no eICU ---
    ec = json.loads((R / "m2_apollo/eicu_resumo.json").read_text())
    d = abs(sum(r["auroc_he"] - r["auroc_clear"] for r in ec["runs"]) / len(ec["runs"]))
    reg.add("eicu ckks mean auroc diff", repr(d), sci(d), "data/results/m2_apollo/eicu_resumo.json:|média(auroc_he - auroc_clear)|",
            "medido", "modo matemático")


if __name__ == "__main__":
    sys.exit(main())
