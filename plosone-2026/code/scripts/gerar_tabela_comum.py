#!/usr/bin/env python3
"""Etapa 04: funções comuns aos geradores de tabelas (não é executável sozinho).

macros(): devolve uma função m("Nome") -> "\\hmNome" que falha se a macro não estiver em paper/numeros.csv.
grupo(): linha de bloco (título em itálico sobre todas as colunas), inserida depois da geração pelo
tabela_latex.py, que só aceita linhas com o mesmo número de células do cabeçalho.
"""
from __future__ import annotations

import csv
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MARCA = "@@GRUPO@@"


def macros():
    with open(RAIZ / "paper/numeros.csv", newline="", encoding="utf-8") as f:
        existentes = {r["macro"] for r in csv.DictReader(f)}

    def m(nome):
        macro = "\\hm" + nome
        if macro not in existentes:
            raise SystemExit(f"macro ausente em paper/numeros.csv: {macro}")
        return macro + "{}"

    return m


def grupo(texto, n_colunas):
    return [f"{MARCA}{n_colunas}@@{texto}"] + ["x"] * (n_colunas - 1)


def posprocessar(arquivo):
    """Troca as linhas de grupo por \\midrule + \\multicolumn (a primeira, logo após o cabeçalho, sem \\midrule extra)."""
    path = Path(arquivo)
    saida = []
    for l in path.read_text(encoding="utf-8").splitlines():
        if l.startswith(MARCA):
            n, texto = l[len(MARCA):].split(" & ")[0].split("@@", 1)
            if saida and saida[-1] != r"\midrule":
                saida.append(r"\midrule")
            saida.append(rf"\multicolumn{{{n}}}{{l}}{{\textit{{{texto}}}}} \\")
        else:
            saida.append(l)
    path.write_text("\n".join(saida) + "\n", encoding="utf-8")
