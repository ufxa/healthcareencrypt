#!/usr/bin/env python3
"""Etapa 04: Table II (largura de página): resultados no PhysioNet 2012, 10 réplicas.

Lê só paper/numeros.csv e escreve paper/tables/tabela2_resultados.tex com scripts/tabela_latex.py.
Métrica inexistente para um método fica "n.a." (molde do grupo, seção 9.1; o conferir_tabelas.py recusa traço),
explicada na nota. Fontes de cada macro: paper/numeros.csv.
Etapa 04b: linha da rede rasa estilo C030 (job M2), com métricas clínicas n.a. (predições não salvas).

    python3 scripts/gerar_tabela2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from gerar_tabela_comum import grupo, macros, posprocessar  # noqa: E402
from tabela_latex import tabela  # noqa: E402

SAIDA = RAIZ / "paper/tables/tabela2_resultados.tex"
NA = "n.a."


def main():
    m = macros()

    def ci(p, delta=False, com_ci=True):
        base = f"{p}Dauroc" if delta else f"{p}Auroc"
        if not com_ci:
            return m(base)
        return f"{m(base)} [{m(base + 'Lo')}, {m(base + 'Hi')}]"

    def linha(rotulo, p, delta=True, clin=True, lat=True, auroc_ci=True, pdelta=None):
        return [rotulo, ci(p, com_ci=auroc_ci), ci(pdelta or p, delta=True) if delta else "ref.",
                m(f"{p}Ece") if clin else NA, m(f"{p}NbTen") if clin else NA,
                f"{m(p + 'SensTen')}/{m(p + 'SpecTen')}" if clin else NA,
                m(f"{p}Latency") if lat else NA]

    linhas = [
        grupo("Cleartext reference", 7),
        linha("ReLU MLP", "Relu", delta=False),
        grupo("Post-training ReLU-to-polynomial swap, CKKS (17 Nov campaign)", 7),
        linha(r"Degree 7", "SwapSeven"),
        linha(r"Degree 3", "SwapThree"),
        grupo("Approximation-aware training (M1), CKKS", 7),
        [rf"\textbf{{Degree 7}}\textsuperscript{{a}}"] + linha("", "MOneGSeven", pdelta="HThree")[1:],
        linha(r"Degree 3", "MOneGThree"),
        grupo("Other privacy-preserving baselines", 7),
        linha(rf"Logistic regression, CKKS ($n=2^{{13}}$)", "Lr", auroc_ci=False),
        linha(rf"DP-SGD, $\varepsilon={m('DpEpsilon')}$ (cleartext)\textsuperscript{{b}}", "Dp", clin=False),
        linha(rf"Shallow MLP, $x^2$, CKKS ($n=2^{{13}}$)\textsuperscript{{c}}", "Shallow", clin=False),
        grupo(rf"Severity scores, univariate logistic ({m('NScorePatients')} patients with both scores)", 7),
        linha("SAPS-I", "Saps", lat=False),
        linha("SOFA", "Sofa", lat=False),
    ]
    nota = (
        rf"Means over {m('NReplicas')} training seeds with 95\% t intervals, on the {m('NTestPatients')} test patients; "
        r"logistic regression is one deterministic model (no seed interval); score intervals are patient bootstraps. "
        r"$\Delta$AUROC is paired with the ReLU network (per seed; per patient bootstrap for scores). "
        r"\textsuperscript{a}Only this contrast (H3) is confirmatory; all other contrasts and all threshold metrics are "
        r"exploratory, with nominal intervals and no multiplicity correction. "
        r"ECE after Platt recalibration fitted on each validation split (scores: logistic fit on training data). "
        rf"NB: net benefit at a {m('NbThreshold')}\% risk threshold; Sens/Spec: flagging recalibrated risk "
        rf"$\geq${m('NbThreshold')}\%. Latency per batch of {m('OursBatch')}; CKKS rows include encryption and "
        rf"decryption (MLP: {m('OursWorkers')} workers; logistic regression: {m('LrCores')} core). Swap rows reuse the reference ReLU weights. \textsuperscript{{b}}Accountant $\varepsilon$ of training only; validation predictions were not "
        r"stored, so recalibrated metrics are n.a. "
        rf"\textsuperscript{{c}}48--16--1 network inspired by \cite{{haq2025privacy}}, from a later job (Job 2 in "
        rf"Table~\ref{{tab:latency}}): latency for all {m('ShallowBatch')} test records in one batch, not comparable "
        r"with the other rows; predictions were not stored, so threshold metrics are n.a. "
        r"n.a.: not applicable or not available.")
    tabela(SAIDA,
           cabecalho=["Method", "AUROC [95\\% CI]", "$\\Delta$AUROC [95\\% CI]", "ECE", "NB",
                      "Sens/Spec (\\%)", "Latency (s)"],
           linhas=linhas, caption="Mortality Prediction Results on PhysioNet 2012",
           label="tab:results", tipos=r"L c c c c c c", larga=True, nota=nota)
    posprocessar(SAIDA)
    print(SAIDA.relative_to(RAIZ))


if __name__ == "__main__":
    main()
