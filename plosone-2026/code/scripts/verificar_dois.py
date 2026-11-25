#!/usr/bin/env python3
"""Verifica DOIs de referências candidatas no Crossref.

Lê DOIs de um arquivo Markdown (tabela de candidatas) ou BibTeX, consulta
https://api.crossref.org/works/<doi> e compara título e ano com o que está no arquivo.
Linhas sem DOI (ex.: plano gratuito do Consensus, que não devolve DOI) são resolvidas
pelo título na busca bibliográfica do Crossref; o DOI encontrado vem como sugestão.
Gera uma tabela Markdown com o status sugerido para docs/artigo/referencias/verificacao.md.

Uso:
    python3 verificar_dois.py docs/artigo/referencias/candidatas.md
    python3 verificar_dois.py paper/references.bib --json

Só biblioteca padrão. Faz uma requisição por DOI, com pausa entre elas. Defina
CROSSREF_MAILTO com seu e-mail (boa prática da API pública do Crossref).
O resultado é uma sugestão: "verificada" aqui significa que o DOI existe e os metadados
batem, não que o artigo sustenta a afirmação — isso exige leitura.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s|,;\"'<>{}]+)", re.I)


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto or "")
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[{}\\$]", "", texto.lower())
    return re.sub(r"[^a-z0-9]+", " ", texto).strip()


def extrair_md(texto: str):
    """Linhas de tabela Markdown: procura DOI, título (2ª coluna) e ano (4 dígitos)."""
    itens = []
    for linha in texto.splitlines():
        if not linha.startswith("|") or set(linha.replace("|", "").strip()) <= set("-: "):
            continue
        celulas = [c.strip() for c in linha.strip("|").split("|")]
        m = DOI_RE.search(linha)
        ano = next((c for c in celulas if re.fullmatch(r"(19|20)\d\d", c)), "")
        titulo = celulas[1] if len(celulas) > 1 else ""
        if not m and (not titulo or titulo.lower() in ("título", "title")):
            continue
        itens.append({"id": celulas[0], "doi": m.group(1).rstrip(".)") if m else "",
                      "titulo": titulo, "ano": ano})
    return itens


def extrair_bib(texto: str):
    itens = []
    for bloco in re.split(r"\n(?=@)", texto):
        chave = re.match(r"@\w+\s*\{\s*([^,]+),", bloco)
        doi = re.search(r"doi\s*=\s*[{\"]([^}\"]+)", bloco, re.I)
        if not (chave and doi):
            continue
        titulo = re.search(r"\btitle\s*=\s*[{\"](.+?)[}\"]\s*,?\s*\n", bloco, re.I | re.S)
        ano = re.search(r"\byear\s*=\s*[{\"]?(\d{4})", bloco, re.I)
        itens.append({"id": chave.group(1).strip(), "doi": doi.group(1).strip(),
                      "titulo": titulo.group(1) if titulo else "",
                      "ano": ano.group(1) if ano else ""})
    return itens


def consultar(doi: str, mailto: str):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    agente = "verificar_dois/1.0" + (f" (mailto:{mailto})" if mailto else "")
    req = urllib.request.Request(url, headers={"User-Agent": agente})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)["message"], ""
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}"
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return None, f"erro de rede: {e}"


def resolver_por_titulo(item, mailto: str):
    """Busca o DOI pelo título no Crossref. Devolve (msg, erro, similaridade)."""
    params = {"query.bibliographic": item["titulo"], "rows": "5"}
    if mailto:
        params["mailto"] = mailto
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "verificar_dois/1.1"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            itens = json.load(r)["message"].get("items", [])
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return None, f"erro de rede: {e}", 0.0
    melhor, sim_melhor = None, 0.0
    for cand in itens:
        t = (cand.get("title") or [""])[0]
        sim = difflib.SequenceMatcher(None, normalizar(item["titulo"]), normalizar(t)).ratio()
        if sim > sim_melhor:
            melhor, sim_melhor = cand, sim
    if melhor is None or sim_melhor < 0.85:
        return None, "título não encontrado no Crossref", sim_melhor
    return melhor, "", sim_melhor


def avaliar(item, msg, erro):
    if msg is None:
        status = "não encontrada" if erro.startswith("HTTP 404") else "erro (repetir)"
        return {**item, "status": status, "obs": erro}
    titulo_cr = (msg.get("title") or [""])[0]
    partes = (msg.get("issued") or {}).get("date-parts") or [[None]]
    ano_cr = str(partes[0][0] or "")
    venue = (msg.get("container-title") or [""])[0]
    tipo = msg.get("type", "")
    sim = difflib.SequenceMatcher(None, normalizar(item["titulo"]), normalizar(titulo_cr)).ratio()
    problemas = []
    if item["titulo"] and sim < 0.85:
        problemas.append(f"título difere (similaridade {sim:.2f})")
    if item["ano"] and ano_cr and abs(int(item["ano"]) - int(ano_cr)) > 1:
        problemas.append(f"ano {item['ano']} ≠ {ano_cr}")
    if tipo == "posted-content":
        status = "preprint"
    elif problemas:
        status = "divergente"
    else:
        status = "verificada"
    return {**item, "status": status, "titulo_crossref": titulo_cr, "ano_crossref": ano_cr,
            "venue_crossref": venue, "tipo_crossref": tipo, "obs": "; ".join(problemas)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("arquivo", help="candidatas.md ou references.bib")
    p.add_argument("--json", action="store_true")
    p.add_argument("--pausa", type=float, default=1.0, help="segundos entre consultas")
    a = p.parse_args()

    texto = open(a.arquivo, encoding="utf-8").read()
    itens = extrair_bib(texto) if a.arquivo.endswith(".bib") else extrair_md(texto)
    if not itens:
        sys.exit("nenhum DOI encontrado no arquivo")
    mailto = os.environ.get("CROSSREF_MAILTO", "")
    vistos, resultados = set(), []
    for i, item in enumerate(itens):
        if not item["doi"]:
            msg, erro, sim = resolver_por_titulo(item, mailto)
            if msg is None:
                resultados.append({**item, "status": "sem DOI", "obs": erro})
            else:
                r = avaliar({**item, "doi": msg.get("DOI", "")}, msg, "")
                r["obs"] = (f"DOI sugerido pelo título (similaridade {sim:.2f}); confira"
                            + (f"; {r['obs']}" if r.get("obs") else ""))
                if r["status"] == "verificada":
                    r["status"] = "verificada (DOI pelo título)"
                resultados.append(r)
            if i < len(itens) - 1:
                time.sleep(a.pausa)
            continue
        if item["doi"].lower() in vistos:
            resultados.append({**item, "status": "duplicada", "obs": "DOI repetido"})
            continue
        vistos.add(item["doi"].lower())
        msg, erro = consultar(item["doi"], mailto)
        resultados.append(avaliar(item, msg, erro))
        if i < len(itens) - 1:
            time.sleep(a.pausa)

    if a.json:
        print(json.dumps(resultados, ensure_ascii=False, indent=2))
        return
    print("| ID | DOI | Status sugerido | Título no Crossref | Ano | Venue | Observação |")
    print("|---|---|---|---|---|---|---|")
    for r in resultados:
        cel = lambda v: str(v or "").replace("|", "\\|")
        print(f"| {cel(r['id'])} | {cel(r['doi'])} | {r['status']} | "
              f"{cel(r.get('titulo_crossref'))} | {cel(r.get('ano_crossref'))} | "
              f"{cel(r.get('venue_crossref'))} | {cel(r.get('obs'))} |")
    cont = {}
    for r in resultados:
        cont[r["status"]] = cont.get(r["status"], 0) + 1
    print("\n" + " · ".join(f"{k}: {v}" for k, v in sorted(cont.items())))
    print("\nLembrete: 'verificada' = DOI existe e metadados batem. Afirmações centrais "
          "exigem leitura do artigo (coluna 'Lida?').")


if __name__ == "__main__":
    main()
