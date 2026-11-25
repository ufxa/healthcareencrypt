#!/usr/bin/env python3
"""Etapa 04: Fig. 1 (uma coluna): visão geral lógica do sistema em TikZ.

Escreve paper/figures/fig1_overview.tex (float completo). Os números entram só por macros de paper/numeros.tex;
o script falha se alguma macro não existir. Semântica conferida no código:
  - Data Owner cifra uma ciphertext por variável, lote de registros nos slots (src/he_inference.py:run_he_eval);
  - servidor recebe só o contexto público e chaves de relinearização, sem chaves de Galois (build_context);
  - avalia as camadas lineares e a ativação de Chebyshev ajustada à ReLU no domínio RELU_DOMAIN;
  - devolve o logit cifrado; sigmoide e recalibração de Platt depois de decifrar (src/models.py, clinical_utility.py);
  - cada lote gera um registro com compromissos SHA-256 dos ciphertexts de entrada e saída e o hash do registro
    anterior (src/agents/audit_agent.py), fora do cronômetro de latência.
É uma arquitetura lógica: nos experimentos os três papéis rodaram no mesmo processo (a legenda diz isso).

    python3 scripts/gerar_fig1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from gerar_tabela_comum import macros  # noqa: E402

SAIDA = RAIZ / "paper/figures/fig1_overview.tex"


def main():
    m = macros()
    feats, batch, arch, deg, logn, dom = (m("NFeatures"), m("OursBatch"), m("OursArch"), m("OursDegree"),
                                          m("OursLogN"), m("ReluDomain"))
    tex = rf"""% Gerado por scripts/gerar_fig1.py -- não editar à mão.
\begin{{figure}}[!t]
\centering
\begin{{tikzpicture}}[
  font=\footnotesize, >={{Stealth[length=2.2mm]}},
  role/.style={{draw=black!70, rounded corners=2pt, align=center, inner sep=3pt, fill=white}},
  stp/.style={{draw=black!40, rounded corners=1pt, align=center, inner sep=2pt, fill=black!3,
               font=\footnotesize, text width=2.75cm}},
  flow/.style={{->, thick, draw=black!75}},
  lab/.style={{font=\footnotesize, align=center, inner sep=1pt}}]
% Data Owner (holds the secret key)
\node[role, text width=2.75cm] (dotitle) {{\textbf{{Data Owner}}\\holds secret key $sk$}};
\node[stp, below=1.5mm of dotitle] (enc) {{Encrypt one CKKS ciphertext per feature ({feats}), {batch} patients each}};
\node[stp, below=1.5mm of enc] (dec) {{Decrypt; sigmoid; Platt recalibration $\to$ risk}};
\begin{{scope}}[on background layer]
\node[draw=black!70, dashed, rounded corners=3pt, fit=(dotitle)(enc)(dec), inner sep=2.5pt, fill=black!1] (do) {{}};
\end{{scope}}
% Inference server (no secret key)
\node[role, text width=2.75cm, right=19mm of dotitle] (srvtitle) {{\textbf{{Inference Server}}\\no $sk$; public keys}};
\node[stp, below=1.5mm of srvtitle] (mlp) {{MLP \mbox{{{arch}}}; degree-{deg} Chebyshev activation on $[-{dom},{dom}]$; $n=2^{{{logn}}}$}};
\node[stp, below=1.5mm of mlp] (out) {{Encrypted logit per patient slot}};
\begin{{scope}}[on background layer]
\node[draw=black!70, rounded corners=3pt, fit=(srvtitle)(mlp)(out), inner sep=2.5pt] (srv) {{}};
\end{{scope}}
% Audit log
\node[role, text width=7.6cm, anchor=north] (audit) at ($(do.west |- srv.south)!0.5!(srv.south east) + (0,-7mm)$)
  {{\textbf{{Audit log}}: per batch, SHA-256 commitments to input and output ciphertexts, chained to the previous record's hash}};
% Flows
\draw[flow] (enc.east -| do.east) -- node[lab, above] {{(1) $\mathrm{{Enc}}(x)$}} (enc.east -| srv.west);
\draw[flow] (dec.east -| srv.west) -- node[lab, above] {{(2) $\mathrm{{Enc}}(z)$}} (dec.east -| do.east);
\draw[flow, densely dashed] (srv.south) -- node[lab, right, xshift=1mm] {{(3) commit}} (srv.south |- audit.north);
\end{{tikzpicture}}
\caption{{Logical roles of HE-MedInfer. Only the Data Owner (dashed box) holds the secret key; the server computes on ciphertexts. In the experiments, all roles ran in one process.}}
\label{{fig:overview}}
\end{{figure}}
"""
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(tex, encoding="utf-8")
    print(SAIDA.relative_to(RAIZ))


if __name__ == "__main__":
    main()
