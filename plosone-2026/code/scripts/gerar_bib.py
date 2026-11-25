#!/usr/bin/env python3
"""Gera paper/references.bib com os metadados oficiais do Crossref (não os da busca), só para as
referências com status "verificada" em verificacao.md, e acrescenta os preprints aceitos de um .bib à parte.

Lê a tabela Markdown de verificacao.md pelas colunas "Chave BibTeX", "DOI" e "Status" (nomes no cabeçalho).
Para cada linha "verificada" com DOI, pede o BibTeX ao Crossref (transform/application/x-bibtex), troca a chave
pela da tabela e limpa o que quebra o IEEEtran: url, ISSN, abstract, travessões e aspas tipográficas, mês por
extenso, sublinhado sem escape.

Uso:
    CROSSREF_MAILTO=voce@instituicao.br python3 gerar_bib.py docs/artigo/referencias/verificacao.md \\
        --saida paper/references.bib [--preprints docs/artigo/referencias/preprints.bib]

Só biblioteca padrão. Precisa de rede. O e-mail do "polite pool" vem do ambiente (nunca do repositório).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.parse
import urllib.request

TROCA = {"–": "--", "—": "---", "‘": "'", "’": "'", "“": "``", "”": "''", "®": "", "‐": "-", "‑": "-",
         " ": " "}


def ler_tabela(caminho: str):
    linhas = [l for l in open(caminho, encoding="utf-8").read().splitlines() if l.startswith("|")]
    cab = [c.strip().lower() for c in linhas[0].strip("|").split("|")]
    def col(*nomes):
        return next((i for i, c in enumerate(cab) if any(n in c for n in nomes)), None)
    ic, idoi, ist = col("chave", "bibtex"), col("doi"), col("status")
    if None in (ic, idoi, ist):
        sys.exit("verificacao.md precisa das colunas 'Chave BibTeX', 'DOI' e 'Status'")
    for l in linhas[2:]:
        cel = [c.strip() for c in l.strip("|").split("|")]
        if len(cel) <= max(ic, idoi, ist):
            continue
        if cel[ist].lower().startswith("verificada") and re.match(r"10\.\d{4,9}/", cel[idoi]):
            yield cel[ic], cel[idoi]


def limpar(b: str, chave: str) -> str:
    b = re.sub(r"^@(\w+)\{[^,]+,", lambda m: "@" + m.group(1) + "{" + chave + ",", b.strip(), count=1)
    b = re.sub(r",\s*(url|ISSN|abstract)=\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", "", b, flags=re.I)
    for a, c in TROCA.items():
        b = b.replace(a, c)
    b = re.sub(r"\s+", " ", b).replace(" title=", "\n  title=")
    b = re.sub(r"month=(\w+)", lambda m: "month=" + m.group(1)[:3].lower(), b)
    return re.sub(r"(?<!\\)_", r"\\_", b) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("verificacao")
    p.add_argument("--saida", default="paper/references.bib")
    p.add_argument("--preprints", help=".bib com os preprints aceitos (entram como estão)")
    a = p.parse_args()
    mailto = os.environ.get("CROSSREF_MAILTO", "")
    ua = "gerar_bib/1.0 (artigo-cientifico skill)" + (f" (mailto:{mailto})" if mailto else "")
    saida = ["% GERADO por gerar_bib.py a partir do Crossref; só referências 'verificada' (etapa 02)\n"]
    for chave, doi in ler_tabela(a.verificacao):
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi) + "/transform/application/x-bibtex"
        for t in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": ua})
                b = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
                break
            except Exception as e:  # noqa: BLE001
                print(f"tentativa {t + 1} {chave}: {e}", file=sys.stderr)
                time.sleep(3)
        else:
            sys.exit(f"falhou: {chave} {doi}")
        saida.append(limpar(b, chave))
        time.sleep(0.5)
    if a.preprints:
        saida.append(open(a.preprints, encoding="utf-8").read())
    os.makedirs(os.path.dirname(a.saida) or ".", exist_ok=True)
    open(a.saida, "w", encoding="utf-8").write("\n".join(saida))
    print(f"{len(saida) - 1} blocos em {a.saida}")


if __name__ == "__main__":
    main()
