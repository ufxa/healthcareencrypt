"""Registra candidatas do Consensus (metadados como vieram) e deduplica por DOI."""
import json, sys, os
sys.path.insert(0, "scripts/referencias")
from parse_consensus import parse
STATE = "docs/artigo/referencias/consensus_registro.json"
D = "docs/artigo/referencias/consensus_raw/"

def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"cands": [], "buscas": []}

def save(s):
    json.dump(s, open(STATE, "w"), indent=1, ensure_ascii=False)

def registrar(rodada, nec, arquivo, consulta, filtros, escolhas):
    """escolhas: {indice: (necessidades, triagem, para_que)}"""
    s = load(); recs = parse(D + arquivo)
    dois = {c["doi"].lower(): c for c in s["cands"] if c["doi"]}
    novos = 0
    for i, (necs, triagem, para) in escolhas.items():
        r = recs[i - 1]
        key = r["doi"].lower()
        if key and key in dois:
            c = dois[key]
            for n in necs.split(","):
                if n not in c["necs"].split(","):
                    c["necs"] += "," + n
            continue
        cid = f"C{len(s['cands']) + 1:03d}"
        c = dict(id=cid, title=r["title"], first=r["authors"].split(" and ")[0].split(",")[0],
                 authors=r["authors"], date=r["date"], venue=r["venue"], sjr=r["sjr"], doi=r["doi"],
                 cites=r["cites"], preprint=r["preprint"], necs=necs, triagem=triagem, para=para,
                 consulta=f"R{rodada}-{nec}", url=r["url"])
        s["cands"].append(c); novos += 1
        if key: dois[key] = c
    s["buscas"].append(dict(rodada=rodada, nec=nec, consulta=consulta, filtros=filtros,
                            resultados=len(recs), aceitos=len(escolhas), novos=novos))
    save(s); print(f"R{rodada} {nec}: {len(recs)} resultados, {len(escolhas)} aceitos, {novos} novos; total {len(s['cands'])}")
