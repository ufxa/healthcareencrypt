#!/usr/bin/env python3
"""Etapa 04: Fig. 2 (largura de página), a partir dos caches versionados de gerar_derivados_brutos.py.

(a) curvas de decisão recalibradas nos pacientes de teste com SAPS-I e SOFA: ReLU, troca pós-treino grau 7,
    M1 grau 7 sob CKKS (faixas: IC 95% t entre as 10 sementes), SAPS-I e SOFA (faixas: bootstrap de pacientes),
    tratar todos e tratar ninguém;
(b) decomposição pareada da AUROC em relação à ReLU, por etapa (polinômio em claro, CKKS), nos dois caminhos:
    troca pós-treino (CKKS da campanha de 17/11) e M1 (IC 95% t pareado), com a margem do H3; desde a etapa 04b,
    também o ponto da rede rasa 48-16-1 com x^2 sob CKKS (job M2), pareado por semente com a ReLU.

Saídas: paper/figures/fig2_clinical.pdf (sem data nos metadados), .png (300 dpi) e fig2_clinical_float.tex.
Os valores escritos na figura são conferidos contra paper/numeros.csv.

    python3 scripts/gerar_fig2.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from gerar_numeros import fnum  # noqa: E402
from gerar_tabela_comum import macros  # noqa: E402

DADOS = RAIZ / "paper/figures/dados"
SAIDA = RAIZ / "paper/figures/fig2_clinical"
FLOAT = RAIZ / "paper/figures/fig2_clinical_float.tex"

# paleta categórica validada (dataviz, scripts/validate_palette.js: todas as checagens passam em modo claro);
# cor nunca é a única pista: estilo de linha, marcador e rótulo direto/legenda
COR = {"plaintext": "#2a78d6", "he_aat7": "#eb6834", "relu_swap_poly7_cleartext": "#1baf7a",
       "SAPS-I": "#eda100", "SOFA": "#e87ba4"}
ESTILO = {"plaintext": "-", "he_aat7": "-", "relu_swap_poly7_cleartext": "--", "SAPS-I": "-.", "SOFA": ":"}
ROTULO = {"plaintext": "ReLU (cleartext)", "relu_swap_poly7_cleartext": "Post-training swap, degree 7",
          "he_aat7": "M1 degree 7 (CKKS)", "SAPS-I": "SAPS-I", "SOFA": "SOFA"}
INK, INK2, GRADE = "#0b0b0b", "#52514e", "#d9d8d4"


def ler(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def valores_numeros():
    with open(RAIZ / "paper/numeros.csv", newline="", encoding="utf-8") as f:
        return {r["macro"]: r for r in csv.DictReader(f)}


def main():
    macros()  # falha cedo se numeros.csv não existir
    num = valores_numeros()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
                         "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK,
                         "pdf.fonttype": 42, "svg.hashsalt": "fig2"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.25, 1]})

    # ---------------- (a) curvas de decisão ----------------
    a = ler(DADOS / "fig2a_decision_curves.csv")
    serie = {}
    for r in a:
        serie.setdefault(r["series"], []).append(
            (float(r["threshold"]), float(r["net_benefit"]), float(r["ci95_low"]), float(r["ci95_high"])))
    xmax = 0.50
    ta = np.array(serie["treat_all"])
    ax.plot(ta[:, 0], ta[:, 1], color=INK2, lw=0.8, ls=(0, (1, 1)), label="Treat all", zorder=2)
    ax.axhline(0, color=INK, lw=0.8, label="Treat none", zorder=2)
    for k in ("SOFA", "SAPS-I", "relu_swap_poly7_cleartext", "he_aat7", "plaintext"):
        s = np.array(serie[k])
        ax.fill_between(s[:, 0], s[:, 2], s[:, 3], color=COR[k], alpha=0.18, lw=0, zorder=3)
        ax.plot(s[:, 0], s[:, 1], color=COR[k], ls=ESTILO[k], lw=2.0 if k == "he_aat7" else 1.1,
                label=ROTULO[k], zorder=4)
    ax.set_xlim(0.01, xmax)
    ax.set_ylim(-0.01, 0.145)
    ax.set_xlabel("Risk threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("(a) Decision curves after recalibration", loc="left")
    ax.grid(True, color=GRADE, lw=0.5)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    ordem = [ROTULO["plaintext"], ROTULO["relu_swap_poly7_cleartext"], ROTULO["he_aat7"], "SAPS-I", "SOFA",
             "Treat all", "Treat none"]
    ax.legend([h[l.index(o)] for o in ordem], ordem, frameon=False, loc="upper right", handlelength=2.6,
              borderaxespad=0.2, labelspacing=0.3)

    # ---------------- (b) decomposição pareada da AUROC ----------------
    b = ler(DADOS / "fig2b_auroc_decomposition.csv")
    resumo = {}
    for r in b:
        resumo[(r["path"], r["stage"])] = (float(r["mean"]), float(r["ci95_low"]), float(r["ci95_high"]))
    etapas = ["relu", "polynomial", "ckks"]
    xt = np.arange(len(etapas))
    caminhos = (("swap", "relu_swap_poly7_cleartext", "o", -0.11, "Post-training swap (CKKS: 17 Nov)"),
                ("m1", "he_aat7", "s", 0.11, "M1, approximation-aware training"))
    margem = float(num["\\hmHThreeMargin"]["valor_bruto"])
    bx.axhline(0, color=INK, lw=0.8, zorder=2)
    bx.axhline(margem, color=INK2, lw=0.8, ls="--", zorder=2)
    bx.text(1.58, margem - 0.0003, "H3 margin", color=INK2, fontsize=8, va="top", ha="center")
    for cam, cor_k, mk, dx, rot in caminhos:
        ys = [0.0] + [resumo[(cam, e)][0] for e in etapas[1:]]
        lo = [0.0] + [resumo[(cam, e)][1] for e in etapas[1:]]
        hi = [0.0] + [resumo[(cam, e)][2] for e in etapas[1:]]
        ys, lo, hi = map(np.array, (ys, lo, hi))
        bx.plot(xt + dx, ys, color=COR[cor_k], lw=1.0, ls=ESTILO[cor_k], marker=mk, ms=5, mec="white", mew=0.6,
                zorder=3, label=rot)
        bx.errorbar(xt[1:] + dx, ys[1:], yerr=[ys[1:] - lo[1:], hi[1:] - ys[1:]], fmt=mk, color=COR[cor_k],
                    ms=5, capsize=2.5, lw=1.0, mec="white", mew=0.6, zorder=4)
        bx.plot(xt[0] + dx, 0, mk, color=COR[cor_k], ms=5, mec="white", mew=0.6, zorder=4)
        # rótulo direto com o valor final (conferido contra numeros.csv)
        macro = "\\hmSwapSevenDauroc" if cam == "swap" else "\\hmHThreeDauroc"
        alvo = num[macro]["valor"].replace("$-$", "-").replace("$+$", "+")
        texto = f"{ys[-1]:+.4f}"
        assert fnum(ys[-1], 4, sinal=True).replace("$-$", "-").replace("$+$", "+") == alvo == texto, (texto, alvo)
        bx.annotate(texto.replace("-", chr(0x2212)), (xt[-1] + dx, ys[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=8, color=INK)
    # etapa 04b: rede rasa 48-16-1 com x^2 sob CKKS (job M2), um ponto só, na etapa CKKS; cor neutra (não é
    # uma das séries do painel a), identidade pelo marcador e pela legenda
    if ("shallow", "ckks") in resumo:
        ym, ylo, yhi = resumo[("shallow", "ckks")]
        alvo = num["\\hmShallowDauroc"]["valor"].replace("$-$", "-").replace("$+$", "+")
        texto = f"{ym:+.4f}"
        assert fnum(ym, 4, sinal=True).replace("$-$", "-").replace("$+$", "+") == alvo == texto, (texto, alvo)
        bx.errorbar([xt[2]], [ym], yerr=[[ym - ylo], [yhi - ym]], fmt="D", color=INK2, ms=4.5, capsize=2.5, lw=1.0,
                    mec="white", mew=0.6, zorder=4, label=r"Shallow 48–16–1 MLP, $x^2$ (CKKS)")
        bx.annotate(texto.replace("-", chr(0x2212)), (xt[2], ym), xytext=(-7, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=8, color=INK)
    bx.legend(frameon=False, loc="upper right", borderaxespad=0.2, handlelength=2.6)
    bx.set_xticks(xt, ["ReLU\n(cleartext)", "Polynomial\n(cleartext)", "Polynomial\n(CKKS)"])
    bx.set_xlim(-0.4, 2.9)
    bx.set_ylim(-0.0135, 0.0098)
    bx.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.002))
    bx.set_ylabel(r"$\Delta$AUROC vs. ReLU (paired)")
    bx.set_title(r"(b) Paired $\Delta$AUROC by stage", loc="left")
    bx.grid(True, axis="y", color=GRADE, lw=0.5)
    bx.set_axisbelow(True)
    for lado in ("top", "right"):
        bx.spines[lado].set_visible(False)
    bx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:+.3f}".replace("-", "\u2212") if abs(v) > 1e-12 else "0"))

    fig.tight_layout(w_pad=1.5)
    fig.savefig(SAIDA.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                                     "Creator": None})
    fig.savefig(SAIDA.with_suffix(".png"), dpi=300, metadata={"Software": None})
    plt.close(fig)

    m = macros()
    FLOAT.write_text(
        "% Gerado por scripts/gerar_fig2.py -- não editar à mão.\n"
        "\\begin{figure*}[!t]\n\\centering\n"
        "\\includegraphics[width=\\textwidth]{figures/fig2_clinical.pdf}\n"
        f"\\caption{{Decision curves for the {m('NScorePatients')} test patients with both severity scores, and paired "
        f"AUROC decomposition versus the ReLU network over {m('NReplicas')} seeds. Shading and bars: 95\\% CIs.}}\n"
        "\\label{fig:clinical}\n\\end{figure*}\n", encoding="utf-8")
    print(SAIDA.with_suffix(".pdf").relative_to(RAIZ))


if __name__ == "__main__":
    main()
