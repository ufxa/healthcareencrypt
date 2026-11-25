import re, sys, json
def parse(path):
    txt=open(path).read()
    recs=[]
    blocks=re.split(r"\n(?=\[\d+\] \[)", txt)
    for b in blocks:
        m=re.match(r"\[(\d+)\] \[(.*?)\]\((https?://[^)]+)\) \((.*?)\)\n", b, flags=re.S)
        if not m: continue
        n,title,url,meta=m.groups()
        parts=[p.strip() for p in meta.split(", ")]
        authors=parts[0]
        date=next((p for p in parts if re.match(r"^\d{4}(-\d{2}(-\d{2})?)?$",p)),"")
        doi=re.search(r"DOI: (\S+)",meta); doi=doi.group(1) if doi else ""
        sjr=re.search(r"SJR (Q\d)",meta); sjr=sjr.group(1) if sjr else ""
        cites=re.search(r"(\d+) citations",meta); cites=cites.group(1) if cites else ""
        pre="Preprint" in b[:600]
        # venue: element before SJR or before DOI
        venue=""
        idx=[i for i,p in enumerate(parts) if p.startswith("SJR") or p.startswith("DOI:")]
        if idx: venue=parts[idx[0]-1]
        if re.search(r"citations",venue): venue=""
        body=b[m.end():]
        abstract=" ".join(l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith(("id:","Study:","Institutions:","IMPORTANT")))
        recs.append(dict(n=int(n),title=title,url=url,authors=authors,date=date,venue=venue,sjr=sjr,doi=doi,cites=cites,preprint=pre,abstract=abstract))
    return recs
if __name__=="__main__":
    for p in sys.argv[1:]:
        recs=parse(p)
        print(f"## {p.split('/')[-1]}  ({len(recs)} records)")
        for r in recs:
            print(f"[{r['n']}] {r['title']} | {r['authors'].split(' and ')[0]} | {r['date']} | {r['venue']} {r['sjr']} | {r['doi']} | cites {r['cites']}{' | PREPRINT' if r['preprint'] else ''}")
            print("     ", r['abstract'][:420])
