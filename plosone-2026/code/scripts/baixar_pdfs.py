#!/usr/bin/env python3
"""Baixa PDFs em acesso aberto (Open Access) das referências verificadas, via Unpaywall.

Lê DOIs de `verificacao.md` (só linhas com status "verificada"), de `candidatas.md` ou
de um `.bib`; consulta https://api.unpaywall.org/v2/<doi>?email=<email>; baixa o PDF
da melhor cópia OA para a pasta de saída; grava `manifesto.md` com status e sha256.

Uso:
    UNPAYWALL_EMAIL=voce@instituicao.br \\
      python3 baixar_pdfs.py docs/artigo/referencias/verificacao.md \\
                             --saida docs/artigo/referencias/pdfs

Primeiro rode com --triagem (não baixa nada): grava pendentes.md com o status OA/fechado e a
rota provável de cada DOI, para o humano marcar quais fechados a instituição (UFPA/CAPES) assina
ANTES de qualquer tentativa manual. Depois rode sem --triagem para baixar os de acesso aberto.

Só biblioteca padrão. Não contorna paywall: artigo sem cópia OA fica como
"sem OA — baixar manualmente" (ex.: pelo Portal de Periódicos CAPES com acesso
institucional) e deve ser salvo na mesma pasta com o nome indicado no manifesto.
PDFs são material com direitos autorais: não versione a pasta no git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s|,;\"'<>{}]+)", re.I)
MAX_BYTES = 60 * 1024 * 1024
UA = "baixar_pdfs/1.0 (artigo-cientifico skill)"

# Rota provável para o que o script não baixa, por prefixo de DOI (aprendido no uso real, nov/2026).
# "navegador do app": abre no navegador embutido da IA e baixa pelo citation_pdf_url ou pelo link "PDF".
# "navegador do usuário": a editora bloqueia navegadores automatizados (Cloudflare, ScienceDirect, F5/IEEE);
#   só o Chrome do usuário (ou o Codex com o plugin Chrome) passa. Nunca marque a caixa do Cloudflare por ele.
ROTAS = {
    "10.2196": ("navegador do app", "JMIR: <página do artigo>/PDF"),
    "10.18653": ("direto", "ACL Anthology: https://aclanthology.org/<id>.pdf"),
    "10.1007": ("navegador do app", "Springer: meta citation_pdf_url"),
    "10.1186": ("navegador do app", "BMC/Springer: meta citation_pdf_url"),
    "10.1038": ("navegador do app", "Nature: meta citation_pdf_url"),
    "10.1371": ("navegador do app", "PLOS: meta citation_pdf_url"),
    "10.3389": ("navegador do app", "Frontiers: meta citation_pdf_url"),
    "10.1016": ("navegador do usuário", "Elsevier/ScienceDirect recusa navegador automatizado"),
    "10.1006": ("navegador do usuário", "Elsevier (prefixo antigo)/ScienceDirect recusa navegador automatizado"),
    "10.1002": ("navegador do usuário", "Wiley: Cloudflare"),
    "10.1093": ("navegador do usuário", "OUP: Cloudflare"),
    "10.1148": ("navegador do usuário", "RSNA: Cloudflare"),
    "10.34133": ("navegador do usuário", "Science/SPJ: Cloudflare"),
    "10.1109": ("navegador do usuário + CAPES", "IEEE Xplore: anti-bot F5; acesso por CAPES/CAFe"),
    "10.2307": ("navegador do usuário + CAPES", "JSTOR: só leitura online sem login institucional"),
    "10.1145": ("navegador do usuário + CAPES", "ACM DL: acesso por CAPES/CAFe"),
}


def rota(doi: str):
    return ROTAS.get(doi.split("/")[0], ("conferir", "editora sem rota conhecida"))


def nome_arquivo(doi: str) -> str:
    """10.1145/3600006.3613165 -> 10.1145_3600006.3613165.pdf"""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", doi.strip().lower()) + ".pdf"


def ler_dois(caminho: str):
    texto = open(caminho, encoding="utf-8").read()
    dois = []
    if caminho.endswith(".bib"):
        dois = re.findall(r"doi\s*=\s*[{\"]([^}\"]+)", texto, re.I)
    else:
        verificacao = "verificacao" in os.path.basename(caminho)
        for linha in texto.splitlines():
            if not linha.startswith("|"):
                continue
            m = DOI_RE.search(linha)
            if not m:
                continue
            if verificacao and "verificada" not in linha.lower():
                continue  # só referências aprovadas na etapa 02
            dois.append(m.group(1))
    vistos, unicos = set(), []
    for d in dois:
        d = d.strip().rstrip(".)")
        if d.lower() not in vistos:
            vistos.add(d.lower())
            unicos.append(d)
    return unicos


def get(url: str, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/pdf,*/*"})
    return urllib.request.urlopen(req, timeout=timeout)


def consultar_unpaywall(doi: str, email: str):
    url = (f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi, safe='/')}"
           f"?email={urllib.parse.quote(email)}")
    try:
        with get(url) as r:
            return json.load(r), ""
    except urllib.error.HTTPError as e:
        return None, f"Unpaywall HTTP {e.code}"
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return None, f"erro de rede: {e}"


def urls_pdf(dados):
    """URLs candidatas de PDF, da melhor localização OA para as demais."""
    locais = []
    if dados.get("best_oa_location"):
        locais.append(dados["best_oa_location"])
    locais += [l for l in dados.get("oa_locations") or [] if l not in locais]
    urls = []
    for l in locais:
        for chave in ("url_for_pdf", "url"):
            u = l.get(chave)
            if u and u not in urls:
                urls.append(u)
    doi = dados.get("doi") or ""
    if doi.lower().startswith("10.18653/v1/"):            # cópia oficial da ACL Anthology
        aid = doi.split("/v1/", 1)[1]
        if re.fullmatch(r"[a-z]\d{2}-\d{4}", aid):     # IDs antigos (N19-1423) são maiúsculos na Anthology
            aid = aid.upper()
        urls.append("https://aclanthology.org/" + aid + ".pdf")
    return urls


def baixar(url: str, destino: str):
    try:
        with get(url, timeout=60) as r:
            dados = r.read(MAX_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return False, f"falha no download: {e}"
    if len(dados) > MAX_BYTES:
        return False, "arquivo grande demais"
    if not dados.startswith(b"%PDF"):
        return False, "link não devolveu PDF (página HTML ou bloqueio)"
    tmp = destino + ".part"
    with open(tmp, "wb") as f:
        f.write(dados)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, destino)
    return True, ""


def sha256(caminho: str) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("entrada", help="verificacao.md, candidatas.md ou references.bib")
    p.add_argument("--saida", default="docs/artigo/referencias/pdfs")
    p.add_argument("--email", default=os.environ.get("UNPAYWALL_EMAIL")
                   or os.environ.get("CROSSREF_MAILTO"),
                   help="e-mail exigido pela API do Unpaywall (ou UNPAYWALL_EMAIL)")
    p.add_argument("--pausa", type=float, default=1.0)
    p.add_argument("--triagem", action="store_true",
                   help="não baixa nada: só classifica cada DOI (OA / fechado) e grava pendentes.md "
                        "para o humano conferir o acesso institucional ANTES de qualquer download")
    a = p.parse_args()
    if not a.email:
        sys.exit("informe --email ou UNPAYWALL_EMAIL (a API do Unpaywall exige)")

    dois = ler_dois(a.entrada)
    if not dois:
        sys.exit("nenhum DOI encontrado (em verificacao.md só contam linhas 'verificada')")
    os.makedirs(a.saida, exist_ok=True)

    linhas = []
    for i, doi in enumerate(dois):
        arq = nome_arquivo(doi)
        destino = os.path.join(a.saida, arq)
        if os.path.exists(destino):
            linhas.append((doi, arq, "já existia", "", sha256(destino)))
            continue
        dados, erro = consultar_unpaywall(doi, a.email)
        if dados is None:
            linhas.append((doi, arq, "erro (repetir)", erro, ""))
        elif not dados.get("is_oa"):
            linhas.append((doi, arq, "sem OA — baixar manualmente", "", ""))
        elif a.triagem:
            linhas.append((doi, arq, "OA (não baixado: triagem)", dados.get("oa_status", ""), ""))
        else:
            ok, motivo = False, "sem link de PDF"
            for url in urls_pdf(dados):
                ok, motivo = baixar(url, destino)
                if ok:
                    break
            if ok:
                linhas.append((doi, arq, "baixado (OA)", dados.get("oa_status", ""),
                               sha256(destino)))
            else:
                linhas.append((doi, arq, "OA sem PDF direto — baixar manualmente",
                               motivo, ""))
        if i < len(dois) - 1:
            time.sleep(a.pausa)

    manifesto = os.path.join(a.saida, "manifesto.md")
    with open(manifesto, "w", encoding="utf-8") as f:
        f.write("# Manifesto de PDFs (etapa 02b)\n\n")
        f.write("Arquivos manuais: salve com o nome da coluna 'Arquivo' e rode o script de "
                "novo para registrar o sha256.\n\n")
        f.write("| DOI | Arquivo | Status | Observação | sha256 |\n|---|---|---|---|---|\n")
        for doi, arq, st, obs, h in linhas:
            f.write(f"| {doi} | {arq} | {st} | {obs} | {h[:16] + '…' if h else ''} |\n")
    pend = [l for l in linhas if "baixar manualmente" in l[2] or "triagem" in l[2]]
    with open(os.path.join(a.saida, "pendentes.md"), "w", encoding="utf-8") as f:
        f.write("# PDFs a obter fora do script (etapa 02b)\n\n"
                "Antes de pedir qualquer download, o humano preenche a coluna 'Acesso UFPA/CAPES?' "
                "(sim / não) para os fechados. Os 'não' ficam 'sem PDF' e só são citados em nível de "
                "contexto. Salve cada arquivo com o nome da coluna 'Arquivo' e rode o script de novo.\n\n"
                "| DOI | Arquivo | Status | Rota provável | Dica | Acesso UFPA/CAPES? |\n"
                "|---|---|---|---|---|---|\n")
        for doi, arq, st, obs, h in sorted(pend, key=lambda l: rota(l[0])[0]):
            r, dica = rota(doi)
            acesso = "não se aplica (OA)" if "OA" in st and "sem OA" not in st else "conferir"
            f.write(f"| https://doi.org/{doi} | {arq} | {st} | {r} | {dica} | {acesso} |\n")
    cont = {}
    for l in linhas:
        cont[l[2]] = cont.get(l[2], 0) + 1
    print(" · ".join(f"{k}: {v}" for k, v in sorted(cont.items())))
    print(f"Manifesto: {manifesto}")
    print(f"Pendentes por rota: {os.path.join(a.saida, 'pendentes.md')}")


if __name__ == "__main__":
    main()
