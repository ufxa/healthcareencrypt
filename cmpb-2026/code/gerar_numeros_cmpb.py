"""Gera paper_cmpb/numeros_cmpb.tex e paper_cmpb/numeros_cmpb.csv (macro, valor, fonte, chave, rótulo) a partir de
resultados/resumo.json e dos parâmetros fixados no PROTOCOLO.md. Não editar as saídas à mão.

    python3 experimentos_cmpb/gerar_numeros_cmpb.py
"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper_cmpb"
RES = json.loads((HERE / "resultados/resumo.json").read_text())
SRC = "experimentos_cmpb/resultados/resumo.json"
ROWS = []


def name_ok(n):
    assert re.fullmatch(r"cm[A-Za-z]+", n), n
    return n


def add(name, value, key, label="medido", source=SRC):
    ROWS.append((name_ok(name), value, source, key, label))


def sgn(x, d=4):
    s = f"{x:+.{d}f}"
    return ("$+$" if s[0] == "+" else "$-$") + s[1:]


def num(x, d=4):
    s = f"{x:.{d}f}"
    return ("$-$" + s[1:]) if s.startswith("-") else s


def pval(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


ARM = {"original": "Orig", "isolado": "Iso"}
MET = {"relu": "Relu", "swap7": "Swap", "m1_7": "Mone", "gbdt": "Gbdt", "gbdt_nativo": "Gbdtn"}
PAIR = {"m1_7 - relu": "MoneRelu", "swap7 - relu": "SwapRelu", "m1_7 - swap7": "MoneSwap", "gbdt - relu": "GbdtRelu",
        "gbdt_nativo - relu": "GbdtnRelu", "gbdt_nativo - m1_7": "GbdtnMone", "gbdt - m1_7": "GbdtMone",
        "gbdt_nativo - gbdt": "GbdtnGbdt"}


def contrast_macros(prefix, c, key, d=4):
    add(prefix, sgn(c["mean"], d), key + ".mean")
    add(prefix + "Lo", sgn(c["ci95_t"][0], d), key + ".ci95_t[0]")
    add(prefix + "Hi", sgn(c["ci95_t"][1], d), key + ".ci95_t[1]")
    add(prefix + "P", pval(c["p_signflip"]), key + ".p_signflip")
    add(prefix + "Npos", str(c["n_positive"]), key + ".n_positive")
    add(prefix + "Nneg", str(c["n_negative"]), key + ".n_negative")
    add(prefix + "LooMin", sgn(c["loo_min"], d), key + ".loo_min")
    add(prefix + "LooMax", sgn(c["loo_max"], d), key + ".loo_max")


# ---------------- E1/E2
e = RES["e1_e2"]
for arm, A in ARM.items():
    a = e["arms"][arm]
    for m, M in MET.items():
        k = f"e1_e2.arms.{arm}"
        t = a["auroc_test"][m]
        add(f"cm{A}{M}Auroc", num(t["mean"]), f"{k}.auroc_test.{m}.mean")
        add(f"cm{A}{M}AurocLo", num(t["ci95"][0]), f"{k}.auroc_test.{m}.ci95[0]")
        add(f"cm{A}{M}AurocHi", num(t["ci95"][1]), f"{k}.auroc_test.{m}.ci95[1]")
        add(f"cm{A}{M}Ext", num(a["auroc_ext_media"][m], 3), f"{k}.auroc_ext_media.{m}")
        c = a["clinico_test"][m]
        add(f"cm{A}{M}Ece", num(c["ece"], 3), f"{k}.clinico_test.{m}.ece")
        add(f"cm{A}{M}Nb", num(c["nb10"], 3), f"{k}.clinico_test.{m}.nb10")
        add(f"cm{A}{M}Sens", f"{100 * c['sens10']:.1f}", f"{k}.clinico_test.{m}.sens10")
        add(f"cm{A}{M}Spec", f"{100 * c['spec10']:.1f}", f"{k}.clinico_test.{m}.spec10")
    for p, P in PAIR.items():
        contrast_macros(f"cm{A}D{P}", a["contrastes_test"][p], f"e1_e2.arms.{arm}.contrastes_test.{p}")
        contrast_macros(f"cm{A}NbD{P}", a["contrastes_nb10"][p], f"e1_e2.arms.{arm}.contrastes_nb10.{p}")
ctrl = e["controle_reproducao"]
add("cmCtrlMaxDif", f"{ctrl['max_abs_dif_auroc_teste']:.1g}" if ctrl["max_abs_dif_auroc_teste"] else "0",
    "e1_e2.controle_reproducao.max_abs_dif_auroc_teste")
add("cmCtrlN", str(ctrl["n_comparacoes"]), "e1_e2.controle_reproducao.n_comparacoes")
for g, G in (("feminino", "Fem"), ("masculino", "Masc"), ("idade < 65", "Young"), ("idade >= 65", "Old")):
    s = e["subgrupos_isolado"][g]
    add(f"cmSub{G}N", f"{s['n']:,}".replace(",", "{,}"), f"e1_e2.subgrupos_isolado.{g}.n")
    for m, M in (("relu", "Relu"), ("m1_7", "Mone"), ("gbdt_nativo", "Gbdtn")):
        add(f"cmSub{G}{M}", num(s[m]), f"e1_e2.subgrupos_isolado.{g}.{m}")

# ---------------- E3
x = RES["e3"]
if x:
    add("cmNSplits", str(x["n_particoes"]), "e3.n_particoes")
    for m, M in (("relu", "Relu"), ("swap7", "Swap"), ("m1_7", "Mone"), ("gbdt_nativo", "Gbdtn")):
        t = x["auroc_test"][m]
        add(f"cmPart{M}Auroc", num(t["mean"]), f"e3.auroc_test.{m}.mean")
        add(f"cmPart{M}Sd", num(t["sd"]), f"e3.auroc_test.{m}.sd")
    for p in ("m1_7 - relu", "swap7 - relu", "m1_7 - swap7", "gbdt_nativo - relu", "gbdt_nativo - m1_7"):
        contrast_macros(f"cmPartD{PAIR[p]}", x["contrastes"][p], f"e3.contrastes.{p}")
add("cmSplitFirst", "1000", "PROTOCOLO.md E3", "assumido", "experimentos_cmpb/PROTOCOLO.md")
add("cmSplitLast", "1019", "PROTOCOLO.md E3", "assumido", "experimentos_cmpb/PROTOCOLO.md")
add("cmGbdtGridSize", "8", "PROTOCOLO.md E2", "assumido", "experimentos_cmpb/PROTOCOLO.md")

# ---------------- E4
x = RES["e4"]
if x:
    VN = {"cheb_a5": "ChebFive", "cheb_a3": "ChebThree", "cheb_a8": "ChebEight", "minimax_a5": "Minimax",
          "treinavel_a5": "Train"}
    add("cmApproxNSeeds", str(len(x["seeds"])), "e4.seeds")
    for v, V in VN.items():
        if v not in x["variantes"]:
            continue
        r = x["variantes"][v]
        add(f"cm{V}Linf", num(r["erro_aprox"]["linf"], 3), f"e4.variantes.{v}.erro_aprox.linf")
        add(f"cm{V}Rmse", num(r["erro_aprox"]["rmse"], 3), f"e4.variantes.{v}.erro_aprox.rmse")
        add(f"cm{V}PreMax", num(r["max_preativacao_teste_m1"], 2), f"e4.variantes.{v}.max_preativacao_teste_m1")
        add(f"cm{V}SwapPreMax", num(r["max_preativacao_teste_troca"], 2), f"e4.variantes.{v}.max_preativacao_teste_troca")
        add(f"cm{V}LinfUsed", f"{r['erro_aprox_usado_media']['linf']:.0f}" if r["erro_aprox_usado_media"]["linf"] > 10
            else num(r["erro_aprox_usado_media"]["linf"], 3), f"e4.variantes.{v}.erro_aprox_usado_media.linf")
        add(f"cm{V}MoneAuroc", num(r["m1_test"]["mean"]), f"e4.variantes.{v}.m1_test.mean")
        add(f"cm{V}SwapAuroc", num(r["troca_test"]["mean"]), f"e4.variantes.{v}.troca_test.mean")
        contrast_macros(f"cm{V}DSwap", r["troca_menos_relu"], f"e4.variantes.{v}.troca_menos_relu")
        contrast_macros(f"cm{V}DMone", r["m1_menos_relu"], f"e4.variantes.{v}.m1_menos_relu")
        if r["m1_menos_m1_cheb_a5"]:
            contrast_macros(f"cm{V}DRef", r["m1_menos_m1_cheb_a5"], f"e4.variantes.{v}.m1_menos_m1_cheb_a5")

# ---------------- E5
x = RES["e5"]
if x:
    f = x["fluxo_eicu_demo"]
    for i, n in ((1, "Age"), (2, "First"), (3, "Hours")):
        add(f"cmFlow{n}", f"{f[i]['restam']:,}".replace(",", "{,}"), f"e5.fluxo_eicu_demo[{i}].restam")
    RV = {"transportada": "Tr", "local_platt_cv10": "Pl", "local_intercepto_cv10": "In"}
    for r in x["metricas"]:
        if r["oe_ic95"] is None:  # IC só no braço isolado
            continue
        A, M, V = ARM[r["braco"]], MET[r["metodo"]], RV[r["recalibracao"]]
        k = f"e5.metricas[{r['braco']},{r['metodo']},{r['recalibracao']}]"
        add(f"cmExt{A}{M}{V}Auroc", num(r["auroc"], 3), k + ".auroc")
        add(f"cmExt{A}{M}{V}Oe", num(r["oe"], 2), k + ".oe")
        add(f"cmExt{A}{M}{V}OeLo", num(r["oe_ic95"][0], 2), k + ".oe_ic95[0]")
        add(f"cmExt{A}{M}{V}OeHi", num(r["oe_ic95"][1], 2), k + ".oe_ic95[1]")
        add(f"cmExt{A}{M}{V}Slope", num(r["slope"], 2), k + ".slope")
        add(f"cmExt{A}{M}{V}Nb", num(r["nb10"], 3), k + ".nb10")
        add(f"cmExt{A}{M}{V}NbLo", num(r["nb10_ic95"][0], 3), k + ".nb10_ic95[0]")
        add(f"cmExt{A}{M}{V}NbHi", num(r["nb10_ic95"][1], 3), k + ".nb10_ic95[1]")
        add(f"cmExt{A}{M}{V}AurocLo", num(r["auroc_ic95"][0], 3), k + ".auroc_ic95[0]")
        add(f"cmExt{A}{M}{V}AurocHi", num(r["auroc_ic95"][1], 3), k + ".auroc_ic95[1]")
    for r in x["diferencas_auroc"]:
        A, P = ARM[r["braco"]], PAIR[r["contraste"]]
        k = f"e5.diferencas_auroc[{r['braco']},{r['contraste']}]"
        add(f"cmExt{A}D{P}", sgn(r["media"], 3), k + ".media")
        add(f"cmExt{A}D{P}Lo", sgn(r["ic95"][0], 3), k + ".ic95[0]")
        add(f"cmExt{A}D{P}Hi", sgn(r["ic95"][1], 3), k + ".ic95[1]")

v = RES["e1_e2"].get("versions") or {}
vs = json.loads((HERE / "resultados/e1_e2/seed42.json").read_text())["versions"]
add("cmTorchLocal", vs["torch"].split("+")[0], "versions.torch", "declarado", "experimentos_cmpb/resultados/e1_e2/seed42.json")
add("cmSklearnLocal", vs["scikit-learn"], "versions.scikit-learn", "declarado", "experimentos_cmpb/resultados/e1_e2/seed42.json")

names = [r[0] for r in ROWS]
assert len(names) == len(set(names)), "macro duplicada"
PAPER.mkdir(exist_ok=True)
with open(PAPER / "numeros_cmpb.tex", "w", encoding="utf-8") as fh:
    fh.write("% Gerado por experimentos_cmpb/gerar_numeros_cmpb.py -- não editar à mão. Procedência: numeros_cmpb.csv\n")
    for n, val, *_ in ROWS:
        fh.write(f"\\newcommand{{\\{n}}}{{{val}}}\n")
with open(PAPER / "numeros_cmpb.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["macro", "valor", "fonte", "chave", "rotulo"])
    w.writerows(ROWS)
print(f"{len(ROWS)} macros")
