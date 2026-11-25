#!/usr/bin/env python3
"""Confere se as tabelas e as legendas das figuras seguem o molde do grupo (07-padroes-formato.md, seção 9.1).

Uso: python3 conferir_tabelas.py paper/main.tex paper/tables/*.tex
Aponta, por tabela: falta de \\centering, de \\footnotesize ou de [!t]; \\label antes da caption; caption acima
de ~12 palavras ou com verbo de conclusão; linhas verticais ou \\hline; tabular em vez de tabularx; \\vspace;
célula vazia; casas decimais diferentes numa mesma coluna. Nas figuras: [!t], caption ABAIXO do conteúdo,
\\label depois da caption, caption com até ~30 palavras e sem conclusão. Só lê arquivos; não altera nada.
"""
from __future__ import annotations

import re
import sys

CONCLUSAO = re.compile(r"\b(shows?|outperforms?|better|best|significant(ly)?|superior|demonstrates?)\b", re.I)


def tabelas(texto):
    for m in re.finditer(r"\\begin\{(table\*?)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", texto, re.S):
        yield m.group(2) or "", m.group(3)


def casas(c):
    m = re.fullmatch(r"\s*\$?-?[\d{},]*\.(\d+)\$?\s*(\[.*\])?\s*", c)
    return len(m.group(1)) if m else None


def conferir(arq, pos, corpo):
    av = []
    if pos != "[!t]":
        av.append(f"posição {pos or '(nenhuma)'}: use [!t]")
    if "\\centering" not in corpo:
        av.append("sem \\centering")
    if "\\footnotesize" not in corpo:
        av.append("sem \\footnotesize (mesmo tamanho em todas)")
    if "\\vspace" in corpo:
        av.append("\\vspace dentro da tabela")
    if "\\hline" in corpo:
        av.append("\\hline: use booktabs")
    if re.search(r"\\begin\{tabular\}", corpo):
        av.append("tabular: use tabularx em \\linewidth")
    spec = re.search(r"\\begin\{tabularx\}\{[^}]*\}\{(.*?)\}\s*\n", corpo)
    if spec and "|" in spec.group(1):
        av.append("linha vertical na especificação de colunas")
    cap = re.search(r"\\caption\{(.*?)\}\s*\n", corpo, re.S)
    lab = corpo.find("\\label")
    if cap:
        texto = re.sub(r"\\[a-zA-Z]+\{?|[{}$]", "", cap.group(1))
        if len(texto.split()) > 12:
            av.append(f"caption com {len(texto.split())} palavras (até ~12; ressalvas vão na nota)")
        if CONCLUSAO.search(texto):
            av.append("caption com conclusão (shows/outperforms/best…): mova para o texto")
        if 0 <= lab < cap.start():
            av.append("\\label antes da \\caption")
    else:
        av.append("sem \\caption")
    corpo_linhas = corpo.split("\\midrule", 1)[-1].split("\\bottomrule", 1)[0]
    linhas = [l for l in corpo_linhas.split("\\\\") if "&" in l]
    cols = {}
    for l in linhas:
        cel = [c.strip() for c in l.split("&")]
        for j, c in enumerate(cel):
            if c == "":
                av.append("célula vazia (use n.a. e explique na nota)")
            elif c in ("-", "--", "---", "—", "–"):
                av.append("traço como célula (use n.a. e explique na nota)")
            k = casas(c)
            if k is not None:
                cols.setdefault(j, set()).add(k)
    for j, ks in cols.items():
        if len(ks) > 1:
            av.append(f"coluna {j + 1} com casas decimais diferentes {sorted(ks)}")
    nome = cap.group(1)[:60] if cap else "?"
    return nome, sorted(set(av), key=av.index)


def figuras(texto):
    for m in re.finditer(r"\\begin\{(figure\*?)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", texto, re.S):
        yield m.group(2) or "", m.group(3)


def conferir_figura(pos, corpo):
    av = []
    if pos != "[!t]":
        av.append(f"posição {pos or '(nenhuma)'}: use [!t]")
    cap = re.search(r"\\caption\{(.*?)\}\s*\n\s*\\label", corpo, re.S) or re.search(r"\\caption\{(.*?)\}\s*$", corpo, re.S)
    if not cap:
        return "?", ["sem \\caption (ou \\label fora do lugar)"]
    conteudo = max(corpo.rfind("\\includegraphics"), corpo.rfind("\\end{tikzpicture}"), corpo.rfind("\\input"))
    if conteudo > cap.start():
        av.append("caption acima do conteúdo: em figura, caption vai ABAIXO")
    lab = corpo.find("\\label")
    if 0 <= lab < cap.start():
        av.append("\\label antes da \\caption")
    texto = re.sub(r"\\[a-zA-Z]+\{?|[{}$~]", " ", cap.group(1))
    n = len(texto.split())
    if n > 30:
        av.append(f"caption com {n} palavras (figura: até ~30; a explicação vai no texto)")
    if CONCLUSAO.search(texto):
        av.append("caption com conclusão (shows/outperforms/best…): mova para o texto")
    return re.sub(r"\s+", " ", cap.group(1))[:60], av


def main():
    total = 0
    for arq in sys.argv[1:]:
        texto = open(arq, encoding="utf-8").read()
        for pos, corpo in tabelas(texto):
            nome, av = conferir(arq, pos, corpo)
            total += len(av)
            print(f"{arq} — tabela {nome}: " + ("ok" if not av else "; ".join(av)))
        for pos, corpo in figuras(texto):
            nome, av = conferir_figura(pos, corpo)
            total += len(av)
            print(f"{arq} — figura {nome}: " + ("ok" if not av else "; ".join(av)))
    print(f"\n{total} aviso(s)")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
