#!/usr/bin/env python3
"""Gera tabelas LaTeX no molde do grupo (07-padroes-formato.md, seção 9.1): \\centering, caption curta acima,
\\label logo depois, \\footnotesize, tabularx em \\linewidth, booktabs sem linhas verticais, colunas L (texto) e
C (números) e nota em \\tablenota. Assim todas as tabelas do artigo saem uniformes.

Uso num script de números/tabelas:
    from tabela_latex import tabela, fmt
    tabela("paper/tables/scaling.tex",
           cabecalho=["Model", "Macro-F1", "Wh/1k notes"],
           linhas=[["Qwen3-14B", fmt(0.7951, 3), fmt(5.095, 2)]],
           caption="Extraction Quality and Cost per Model", label="tab:scaling",
           tipos="lCC", larga=False, nota="Macro-F1 against the provisional reference.")
O preâmbulo precisa das definições de L, C e \\tablenota da seção 9.1 (PREAMBULO abaixo).
Só biblioteca padrão.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PREAMBULO = r"""\usepackage{booktabs,tabularx}
\renewcommand{\arraystretch}{1.15}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\newcommand{\tablenota}[1]{\par\smallskip\begin{minipage}{\linewidth}\scriptsize #1\end{minipage}}
"""
PALAVRAS_CONCLUSAO = ("show", "outperform", "better", "best", "significant", "superior", "demonstrat")


def fmt(v, casas: int, na: str = "n.a.") -> str:
    """Número com casas fixas (mesma métrica, mesmas casas em todas as tabelas); None vira n.a."""
    if v is None:
        return na
    q = Decimal(str(v)).quantize(Decimal(1).scaleb(-casas), rounding=ROUND_HALF_UP)   # 5.095 -> 5.10, como à mão
    return f"{q:,}".replace(",", "{,}")


def tabela(arquivo, cabecalho, linhas, caption, label, tipos=None, larga=False, nota=None, grupos=None):
    """tipos: uma letra por coluna (l, L, C, ou S{...} do siunitx); padrão: l + C para as demais.
    grupos: lista de (texto, coluna_inicial, coluna_final) para \\cmidrule sobre o cabeçalho (1-indexado)."""
    n = len(cabecalho)
    tipos = tipos or "l" + "C" * (n - 1)
    if any("|" in t for t in tipos):
        raise ValueError("sem linhas verticais nas tabelas (seção 9.1)")
    if len(caption.split()) > 12 or any(p in caption.lower() for p in PALAVRAS_CONCLUSAO):
        raise ValueError(f"caption deve ser curta e sem conclusão: {caption!r}")
    for i, l in enumerate(linhas):
        if len(l) != n:
            raise ValueError(f"linha {i + 1} tem {len(l)} células, o cabeçalho tem {n}")
        if any(str(c).strip() == "" for c in l):
            raise ValueError(f"célula vazia na linha {i + 1}: use n.a. e explique na nota")
    env = "table*" if larga else "table"
    out = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\footnotesize", rf"\begin{{tabularx}}{{\linewidth}}{{{tipos}}}", r"\toprule"]
    if grupos:
        out.append(" & ".join(next((rf"\multicolumn{{{b - a + 1}}}{{c}}{{{t}}}" for t, a, b in grupos if a == j), "")
                              for j in range(1, n + 1) if not any(a < j <= b for _, a, b in grupos)) + r" \\")
        out.append(" ".join(rf"\cmidrule(lr){{{a}-{b}}}" for _, a, b in grupos))
    out += [" & ".join(cabecalho) + r" \\", r"\midrule"]
    out += [" & ".join(str(c) for c in l) + r" \\" for l in linhas]
    out += [r"\bottomrule", r"\end{tabularx}"]
    if nota:
        out.append(rf"\tablenota{{{nota}}}")
    out.append(rf"\end{{{env}}}")
    Path(arquivo).parent.mkdir(parents=True, exist_ok=True)
    Path(arquivo).write_text("\n".join(out) + "\n", encoding="utf-8")
    return arquivo
