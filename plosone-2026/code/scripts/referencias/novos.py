import json,sys
sys.path.insert(0,"scripts/referencias"); from parse_consensus import parse
D="docs/artigo/referencias/consensus_raw/"
s=json.load(open("docs/artigo/referencias/consensus_registro.json")); known={c["doi"].lower() for c in s["cands"] if c["doi"]}
for f in sys.argv[1:]:
    r=parse(D+f); print("##",f,len(r))
    for x in r:
        tag="  JÁ  " if x["doi"].lower() in known else "      "
        print(f"{tag}[{x['n']}] {x['title'][:120]} | {x['date'][:4]} | {x['venue'][:45]} {x['sjr']}{' |PREPRINT' if x['preprint'] else ''}")
