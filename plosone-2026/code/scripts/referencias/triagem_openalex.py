#!/usr/bin/env python3
"""Triagem de acesso (etapa 02b) pelo OpenAlex, sem e-mail e sem baixar nada.

Lê as referências do .bib (DOI) e a prioridade A/B de verificacao.md, consulta
https://api.openalex.org/works/doi:<doi> e grava pendentes.md no mesmo formato do
baixar_pdfs.py --triagem, com a coluna 'Acesso UFPA/CAPES?' para o humano preencher.

Uso: python3 scripts/referencias/triagem_openalex.py paper/references.bib \
         docs/artigo/referencias/verificacao.md --saida docs/artigo/referencias/pdfs
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from baixar_pdfs import nome_arquivo, rota  # noqa: E402

UA = "artigo14-triagem/1.0 (kit-orquestracao)"


def ler_bib(caminho):
    texto = open(caminho, encoding="utf-8").read()
    saida = []
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)(?=\n@|\Z)", texto, re.S):
        doi = re.search(r"doi\s*=\s*[{\"]([^}\"]+)", m.group(2), re.I)
        if doi:
            saida.append((m.group(1).strip(), doi.group(1).replace("\\_", "_").strip()))
    return saida


def ler_prioridades(caminho):
    prio = {}
    for linha in open(caminho, encoding="utf-8"):
        cols = [c.strip() for c in linha.split("|")]
        if len(cols) > 6 and re.match(r"^[CE]\d{3}|^E\d{2}", cols[1]):
            prio[cols[2]] = (cols[1], cols[5] if cols[5] in ("A", "B") else "—")
    return prio


def consultar(doi):
    url = "https://api.openalex.org/works/doi:" + urllib.parse.quote(doi, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r), ""
    except Exception as e:  # noqa: BLE001
        return None, str(e)[:80]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("bib")
    p.add_argument("verificacao")
    p.add_argument("--saida", default="docs/artigo/referencias/pdfs")
    p.add_argument("--pausa", type=float, default=0.3)
    a = p.parse_args()

    prio = ler_prioridades(a.verificacao)
    linhas = []
    for chave, doi in ler_bib(a.bib):
        ident, pr = prio.get(chave, ("?", "—"))
        dados, erro = consultar(doi)
        if dados is None:
            st, url = "erro (repetir)", erro
        else:
            oa = dados.get("open_access") or {}
            loc = dados.get("best_oa_location") or {}
            url = loc.get("pdf_url") or oa.get("oa_url") or ""
            st = f"OA ({oa.get('oa_status')})" if oa.get("is_oa") else "fechado"
        linhas.append((pr, ident, chave, doi, st, url))
        time.sleep(a.pausa)

    ordem = {"A": 0, "B": 1, "—": 2}
    linhas.sort(key=lambda l: (ordem[l[0]], "OA" in l[4], l[1]))
    os.makedirs(a.saida, exist_ok=True)
    destino = os.path.join(a.saida, "pendentes.md")
    with open(destino, "w", encoding="utf-8") as f:
        f.write("# PDFs a obter (etapa 02b) — triagem pelo OpenAlex\n\n"
                "Nada foi baixado. Para os **fechados**, preencha 'Acesso UFPA/CAPES?' (sim / não). "
                "Os 'não' ficam sem PDF e só podem ser citados em nível de contexto. Ao obter um PDF, "
                "salve-o em `docs/artigo/referencias/pdfs/` com o nome da coluna 'Arquivo'.\n\n"
                "Prioridade: A = lista curta; B = se houver espaço; — = provavelmente não entra no artigo de 8 páginas.\n\n"
                "| Prio | ID | Chave | DOI | Arquivo | Status | Rota provável | Link OA | Acesso UFPA/CAPES? |\n"
                "|---|---|---|---|---|---|---|---|---|\n")
        for pr, ident, chave, doi, st, url in linhas:
            r, _ = rota(doi)
            acesso = "não se aplica (OA)" if st.startswith("OA") else "conferir"
            f.write(f"| {pr} | {ident} | {chave} | https://doi.org/{doi} | {nome_arquivo(doi)} | "
                    f"{st} | {r} | {url} | {acesso} |\n")
    cont = {}
    for l in linhas:
        k = (l[0], "OA" if l[4].startswith("OA") else l[4])
        cont[k] = cont.get(k, 0) + 1
    for k in sorted(cont, key=lambda k: (ordem[k[0]], k[1])):
        print(f"prio {k[0]} · {k[1]}: {cont[k]}")
    print(f"Pendentes: {destino}")


if __name__ == "__main__":
    main()
