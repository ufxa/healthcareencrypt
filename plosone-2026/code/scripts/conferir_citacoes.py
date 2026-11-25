#!/usr/bin/env python3
"""Confere se cada citação "exata" extraída de um PDF existe mesmo no PDF, e em que página.

Lê uma tabela Markdown de citações (colunas com DOI, citação entre aspas ou não, e
página/seção), localiza o PDF correspondente na pasta de PDFs (nome gerado a partir do
DOI, como em baixar_pdfs.py), extrai o texto com `pdftotext` (poppler-utils) e procura
o trecho página a página, tolerando quebras de linha, hifenização e ligaduras.

Uso:
    python3 conferir_citacoes.py docs/artigo/referencias/citacoes.md \\
        --pdfs docs/artigo/referencias/pdfs

Status: `exata` (trecho encontrado na página informada) · `exata, outra página` ·
`aproximada` (≥85% do trecho casa: palavra trocada ou diferença de extração — corrija a citação pelo PDF antes de usar) ·
`não encontrada` (provável paráfrase ou citação inventada — não usar como citação
literal) · `sem PDF`.

Requer `pdftotext` no PATH. Só lê arquivos; não altera nada.
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
import unicodedata

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s|,;\"'<>{}]+)", re.I)


def nome_arquivo(doi: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", doi.strip().lower()) + ".pdf"


def normalizar(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)               # ligaduras ﬁ → fi
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)        # hifenização no fim da linha
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    t = re.sub(r"\s+", " ", t)
    return t.strip().lower()


def paginas(pdf: str):
    out = subprocess.run(["pdftotext", "-enc", "UTF-8", pdf, "-"], capture_output=True,
                         text=True, errors="replace", timeout=120)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "pdftotext falhou")
    return [normalizar(p) for p in out.stdout.split("\f")]


def ler_tabela(caminho: str):
    linhas = open(caminho, encoding="utf-8").read().splitlines()
    cab, itens = None, []
    for l in linhas:
        if not l.startswith("|"):
            continue
        cel = [c.strip() for c in l.strip().strip("|").split("|")]
        if set("".join(cel)) <= set("-: "):
            continue
        if cab is None:
            cab = [normalizar(c) for c in cel]
            continue
        reg = dict(zip(cab, cel))
        doi = DOI_RE.search(l)
        col_cit = next((k for k in cab if "cita" in k or "quote" in k or "trecho" in k), None)
        col_pag = next((k for k in cab if "pág" in k or "pag" in k or "page" in k), None)
        citacao = (reg.get(col_cit, "") if col_cit else "").strip().strip('"“”')
        if not (doi and citacao):
            continue
        pag = re.search(r"\d+", reg.get(col_pag, "") if col_pag else "")
        itens.append({"doi": doi.group(1).rstrip(".)"), "citacao": citacao,
                      "pagina": int(pag.group()) if pag else None,
                      "id": cel[0]})
    return itens


def procurar(citacao: str, pags):
    alvo = normalizar(citacao)
    achadas = [i + 1 for i, p in enumerate(pags) if alvo in p]
    if achadas:
        return "exata", achadas, 1.0
    melhor, melhor_pag = 0.0, None
    for i, p in enumerate(pags):
        if not p:
            continue
        sm = difflib.SequenceMatcher(None, p, alvo, autojunk=False)
        m = sm.find_longest_match(0, len(p), 0, len(alvo))
        # janela do tamanho do trecho em volta do maior bloco comum
        ini = max(0, m.a - m.b)
        janela = p[ini:ini + len(alvo) + 20]
        r = difflib.SequenceMatcher(None, janela, alvo, autojunk=False).ratio()
        if r > melhor:
            melhor, melhor_pag = r, i + 1
    if melhor >= 0.85:
        return "aproximada", [melhor_pag], melhor
    return "não encontrada", [melhor_pag] if melhor_pag else [], melhor


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("tabela", help="Markdown com DOI, citação exata e página/seção")
    p.add_argument("--pdfs", default="docs/artigo/referencias/pdfs")
    a = p.parse_args()
    if not shutil.which("pdftotext"):
        sys.exit("pdftotext não encontrado (instale poppler-utils)")
    itens = ler_tabela(a.tabela)
    if not itens:
        sys.exit("nenhuma linha com DOI e citação encontrada na tabela")

    cache, resultados = {}, []
    for it in itens:
        pdf = os.path.join(a.pdfs, nome_arquivo(it["doi"]))
        if not os.path.exists(pdf):
            resultados.append({**it, "status": "sem PDF", "pags": [], "sim": 0.0})
            continue
        if pdf not in cache:
            try:
                cache[pdf] = paginas(pdf)
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                resultados.append({**it, "status": f"erro: {e}", "pags": [], "sim": 0.0})
                continue
        status, pags, sim = procurar(it["citacao"], cache[pdf])
        if status == "exata" and it["pagina"] and it["pagina"] not in pags:
            status = "exata, outra página"
        resultados.append({**it, "status": status, "pags": pags, "sim": sim})

    print("| ID | DOI | Página informada | Encontrada em | Status | Similaridade | Trecho (início) |")
    print("|---|---|---|---|---|---|---|")
    for r in resultados:
        trecho = r["citacao"][:60].replace("|", "\\|") + ("…" if len(r["citacao"]) > 60 else "")
        print(f"| {r['id']} | {r['doi']} | {r['pagina'] or '—'} | "
              f"{', '.join(map(str, r['pags'])) or '—'} | {r['status']} | {r['sim']:.2f} | {trecho} |")
    cont = {}
    for r in resultados:
        cont[r["status"]] = cont.get(r["status"], 0) + 1
    print("\n" + " · ".join(f"{k}: {v}" for k, v in sorted(cont.items())))
    print("\nObs.: a página do PDF pode diferir da numeração impressa no periódico. "
          "'não encontrada' não pode ser usada como citação literal.")


if __name__ == "__main__":
    main()
