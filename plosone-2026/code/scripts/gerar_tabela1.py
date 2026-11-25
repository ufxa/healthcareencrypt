#!/usr/bin/env python3
"""Etapa 04: Table I (uma coluna): latência publicada de inferência cifrada × a nossa.

Lê só paper/numeros.csv (falha se faltar macro) e escreve paper/tables/tabela1_latencia.tex com
scripts/tabela_latex.py. Valores de terceiros têm rótulo `literatura` (hardware dos autores, não reexecutados);
divisões feitas por nós são `estimado` e levam a marca d. Seleção das linhas (8 de 15 de
docs/artigo/referencias/tabela1_latencia.md): os dois trabalhos com TenSEAL (C030 tabular, C022), os dois com
lote de várias amostras num ciphertext (C001, C005 com lote 512 como o nosso), um CKKS nivelado em EPYC (C087),
o de GPU (C103) e os dois protocolos interativos híbridos (C090, C089), separados em blocos.
Etapa 04b: o bloco "This work" ganhou as medições do job M2 (rótulo `medido`): lote único de 2.400, lote na
capacidade de 16.384 posições e a rede rasa estilo C030; a nota avisa que latências só se comparam dentro do job.

    python3 scripts/gerar_tabela1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from gerar_tabela_comum import grupo, macros, posprocessar  # noqa: E402
from tabela_latex import tabela  # noqa: E402

SAIDA = RAIZ / "paper/tables/tabela1_latencia.tex"


def main():
    m = macros()
    d = r"\textsuperscript{d}"
    linhas = [
        grupo("Non-interactive CKKS, CPU", 6),
        [r"\cite{haq2025privacy}", r"TenSEAL; MLP, $x^2$", r"Colab (A100)\textsuperscript{a}",
         m("LitHaqBatch"), m("LitHaqLatency"), m("LitHaqPerSample") + d],
        [r"\cite{pulidogaytan2024self}", "TenSEAL; CNN, trained poly.", "Xeon E5",
         m("LitPulidoBatch"), m("LitPulidoLatency"), m("LitPulidoLatency")],
        [r"\cite{ye2025htcnn}", r"SEAL; CNN, $x^2$", "Core i5, 1 thread",
         m("LitYeBatch"), m("LitYeLatency"), m("LitYePerSample") + d],
        [r"\cite{cheon2024batch}", "HEaaN; ResNet-20", r"2$\times$Xeon, 40 thr.",
         m("LitCheonBatch"), m("LitCheonLatency"), m("LitCheonPerSample")],
        [r"\cite{chielle2026paper}", "SEAL; ResNet-20", r"2$\times$EPYC",
         m("LitChielleBatch"), m("LitChielleLatency"), m("LitChielleLatency")],
        grupo("Non-interactive CKKS, GPU", 6),
        [r"\cite{choi2026five}", r"Cheddar; CNN, $x^2$", "RTX 5090",
         "n.r.", m("LitChoiLatency"), "n.r."],
        grupo("Interactive hybrid protocols (HE + MPC)", 6),
        [r"\cite{cai2026zero}", "SEAL + SCI; StriaNet", "AMD 3995, LAN",
         m("LitCaiBatch"), m("LitCaiLatency"), m("LitCaiLatency")],
        [r"\cite{garimella2023characterizing}", "SEAL + MPC; ResNet-18", "EPYC 7502",
         m("LitGarimellaBatch"), m("LitGarimellaLatency") + r"\textsuperscript{b}", m("LitGarimellaLatency")],
        grupo(rf"This work (measured; TenSEAL, EPYC 7713, {m('OursWorkers')} workers)", 6),
        [r"\textbf{Ours}", rf"MLP, deg.~{m('OursDegree')}", r"Job 1\textsuperscript{e}",
         m("OursBatch"), m("MOneGSevenLatency"), m("OursSPerRecord") + r"\textsuperscript{c}"],
        [r"\textbf{Ours}", rf"MLP, deg.~{m('OursDegree')}", r"Job 2\textsuperscript{e}",
         m("SlotsFullBatch"), m("SlotsFullLatency"), m("SlotsFullSPerRecord")],
        [r"\textbf{Ours}", rf"MLP, deg.~{m('OursDegree')}", r"Job 2\textsuperscript{e}",
         m("SlotsCapacity") + r"\textsuperscript{f}", m("SlotsCapLatency"), m("SlotsCapSPerSlot") + r"\textsuperscript{f}"],
        [r"\textbf{Ours}", r"MLP, $x^2$\textsuperscript{g}", r"Job 2\textsuperscript{e}",
         m("ShallowBatch"), m("ShallowLatency"), m("ShallowSPerRecord")],
    ]
    nota = (r"Literature rows: published values, measured by the authors on their own hardware and not re-executed by us; "
            r"they give order of magnitude only. $B$: samples per measured run; Sample: latency amortized over $B$. MPC: secret sharing, garbled circuits and oblivious transfer. "
            r"\textsuperscript{a}Host as reported by the authors; core count not reported. "
            rf"\textsuperscript{{b}}{m('LitGarimellaOffline')}~s offline plus {m('LitGarimellaOnline')}~s online, including communication. "
            rf"\textsuperscript{{c}}Per real record over the {m('NTestPatients')} test records (last batch padded); "
            rf"mean of {m('NReplicas')} replicas, encryption to decryption. "
            r"\textsuperscript{d}Derived by us (latency$/B$). "
            rf"\textsuperscript{{e}}Job 1: campaign of the first row (mean of {m('NReplicas')} replicas); Job 2: a later job "
            r"whose passes were slower (node load), one pass of one degree-7 network or mean of "
            rf"{m('NReplicas')} shallow seeds. Compare latencies only within a job. "
            rf"\textsuperscript{{f}}Full slot capacity of $n=2^{{15}}$ holding the {m('NTestPatients')} test records; "
            r"latency per slot. "
            rf"\textsuperscript{{g}}Shallow 48--16--1 network inspired by \cite{{haq2025privacy}} (not a reproduction), "
            rf"$n=2^{{13}}$, all records in one batch of {m('ShallowSlots')} slots. n.r.: not reported.")
    tabela(SAIDA, cabecalho=["Ref.", "Library; model", "Hardware", "$B$", "Run (s)", "Sample (s)"],
           linhas=linhas, caption="Published Encrypted-Inference Latency and Ours",
           label="tab:latency", tipos=r"l >{\raggedright\arraybackslash\hsize=1.15\hsize}X >{\raggedright\arraybackslash\hsize=0.85\hsize}X c c c", larga=False, nota=nota)
    posprocessar(SAIDA)
    print(SAIDA.relative_to(RAIZ))


if __name__ == "__main__":
    main()
