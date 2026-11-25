#!/usr/bin/env python3
"""Etapa 04b: Table III (uma coluna): validação externa e transferência entre tipos de UTI (exploratório).

Substitui a tabela de profundidade × grau do anel da etapa 04 (que virou macros para o texto em
scripts/gerar_numeros.py: \\hmDepthDegThree, \\hmDepthDegSeven, \\hmNFourteenAuroc, \\hmPf...Built etc.).

Fontes (via paper/numeros.csv): data/results/m2_externa/{eicu_demo,eicu_demo_min24h}/validacao_externa.json
(eICU-CRD Demo sem retreino; AUROC média de 10 sementes, IC por bootstrap de pacientes), data/results/m2_apollo/
eicu_resumo.json (CKKS no eICU) e data/results/m2_icu_tipo/deixa_um_tipo_fora.json (média simples dos 4 tipos).

    python3 scripts/gerar_tabela3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from gerar_tabela_comum import grupo, macros, posprocessar  # noqa: E402
from tabela_latex import tabela  # noqa: E402

SAIDA = RAIZ / "paper/tables/tabela3_externa.tex"
NA = "n.a."


def main():
    m = macros()

    def ci(base):
        # \par em vez de \newline: o \newline do LaTeX põe \hfil no fim da linha e descentraliza a 1ª linha
        return rf"{m(base)}\par\mbox{{[{m(base + 'Lo')}, {m(base + 'Hi')}]}}"

    def linha(rotulo, chave, loio):
        return [rotulo, ci(f"EicuMain{chave}Auroc"), ci(f"EicuSens{chave}Auroc"), m(loio) if loio else NA]

    linhas = [
        grupo("AUROC [95\\% CI]", 4),
        linha("ReLU", "Relu", "LoioReluAuroc"),
        linha("Swap, degree 7", "SwapSeven", "LoioSwapSevenAuroc"),
        linha(r"\textbf{M1 degree 7 (CKKS)}\textsuperscript{a}", "MOneGSeven", "LoioMOneGSevenAuroc"),
        linha("M1 degree 3", "MOneGThree", None),
        [r"APACHE IVa\textsuperscript{b}", m("EicuMainApacheAuroc"), m("EicuSensApacheAuroc"), NA],
        grupo("Paired difference [95\\% CI]", 4),
        [r"M1 deg.~7 $-$ ReLU", ci("EicuMainMOneGSevenMinusRelu"), ci("EicuSensMOneGSevenMinusRelu"),
         m("LoioMOneGSevenMinusRelu")],
        [r"M1 deg.~7 $-$ APACHE\textsuperscript{b}", ci("EicuMainMOneGSevenMinusApache"),
         ci("EicuSensMOneGSevenMinusApache"), NA],
        grupo("Transported calibration, M1 degree 7\\textsuperscript{c}", 4),
        ["O/E [95\\% CI]", ci("EicuMainMOneGSevenOe"), ci("EicuSensMOneGSevenOe"), NA],
        ["NB at 10\\% [95\\% CI]", ci("EicuMainMOneGSevenNbTen"), ci("EicuSensMOneGSevenNbTen"), NA],
        ["NB at 10\\%, treat all", m("EicuMainTreatAllNbTen"), m("EicuSensTreatAllNbTen"), NA],
    ]
    nota = (
        r"All exploratory; cleartext evaluation unless marked CKKS. Swap: post-training ReLU-to-polynomial swap. "
        r"eICU-CRD Demo, networks trained on PhysioNet 2012 without retraining: "
        rf"$\geq$48~h stays ({m('EicuMainN')} stays, {m('EicuMainHospitals')} hospitals, {m('EicuMainDeaths')} deaths) "
        rf"and $\geq$24~h stays ({m('EicuSensN')}, {m('EicuSensHospitals')}, {m('EicuSensDeaths')}); means over "
        rf"{m('NReplicas')} seeds with patient-bootstrap intervals ({m('EicuNBoot')} resamples). "
        rf"Held-out type: trained on three PhysioNet ICU types, tested on the fourth; unweighted mean over the "
        rf"{m('LoioNTypes')} types. "
        rf"\textsuperscript{{a}}Cleartext evaluation of the circuit function; measured under CKKS on the $\geq$48~h "
        rf"stays: {m('EicuCkksAuroc')} (maximum probability difference ${m('EicuCkksProbErrMax')}$). "
        rf"\textsuperscript{{b}}On the {m('EicuMainApacheN')} and {m('EicuSensApacheN')} stays with a score "
        rf"(M1 degree 7 on them: {m('EicuMainApacheMOneGSevenSame')} and {m('EicuSensApacheMOneGSevenSame')}). "
        r"\textsuperscript{c}Post-review: observed-to-expected ratio of deaths (O/E) and net benefit (NB) with Platt "
        r"recalibration transported from PhysioNet, not refitted on eICU. "
        r"n.a.: not run or not applicable.")
    tabela(SAIDA, cabecalho=["Model", r"eICU\par $\geq$48~h", r"eICU\par $\geq$24~h", r"Held-out\par ICU type"],
           linhas=linhas, caption="External Validation and ICU-Type Transfer (Exploratory)",
           label="tab:external",
           tipos=r">{\raggedright\arraybackslash\hsize=1.0\hsize}X >{\centering\arraybackslash\hsize=1.19\hsize}X "
                 r">{\centering\arraybackslash\hsize=1.19\hsize}X >{\centering\arraybackslash\hsize=0.62\hsize}X",
           larga=False, nota=nota)
    posprocessar(SAIDA)
    print(SAIDA.relative_to(RAIZ))


if __name__ == "__main__":
    main()
