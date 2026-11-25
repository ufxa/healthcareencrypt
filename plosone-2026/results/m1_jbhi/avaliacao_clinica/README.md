# M1d — Avaliação clínica das redes M1 (PhysioNet 2012, 10 réplicas)

Gerado por `python3 scripts/clinical_utility_m1.py` (laptop, 2026-11-22) a partir de
`data/results/cluster_raw/jbhi_m1_2026-11/runs_m1/` — mesmas regras de `scripts/clinical_utility.py`
(recalibração de Platt e limiares escolhidos **só na validação** de cada réplica; teste nunca usado para escolher).
Rótulo: **medido**.

## Conferências (`tabelas/verificacoes_resumo.json`)
Probabilidades guardadas × recalculadas a partir dos checkpoints: plaintext e troca pós-treino 5e-11;
CKKS × mesma rede em claro 2,5e-5 (grau 7) e 2,1e-5 (grau 3); rótulos idênticos à coorte.

## Principais resultados (média sobre 10 réplicas [IC 95% pareado])
| | ReLU (claro) | Troca pós-treino g7 | **M1 g7 (CKKS)** | M1 g3 (CKKS) |
|---|---|---|---|---|
| ECE recalibrado | 0,016 | 0,012 | **0,012** | 0,012 |
| Inclinação de calibração (recalibrada) | 0,99 | 0,99 | 0,98 | 0,98 |
| Sens / esp com risco ≥ 10% | 85,3% / 64,1% | 85,8% / 61,3% | **86,3% / 62,4%** | 86,5% / 60,8% |

Diferença pareada de benefício líquido (recalibrado) em relação à ReLU:

| Limiar | Troca pós-treino g7 | **M1 g7 (CKKS)** | M1 g3 (CKKS) |
|---|---|---|---|
| 10% | −0,0021 [−0,0033; −0,0009] | **−0,0003 [−0,0015; +0,0010]** | −0,0015 [−0,0030; −0,0000] |
| 20% | −0,0022 [−0,0037; −0,0008] | **+0,0006 [−0,0016; +0,0027]** | −0,0027 [−0,0051; −0,0003] |
| 30% | −0,0039 [−0,0056; −0,0021] | **−0,0000 [−0,0024; +0,0023]** | −0,0041 [−0,0066; −0,0016] |

Especificidade com risco ≥ 10% (diferença pareada): troca −2,9 pp [−3,6; −2,1]; **M1 g7 −1,7 pp [−2,4; −1,0]**;
M1 g3 −3,3 pp. Sensibilidade: M1 g7 +0,9 pp [+0,1; +1,8]. No ponto de operação "sensibilidade ≥ 90% na validação",
nenhuma diferença é significativa.

Escores clínicos (2.268 pacientes de teste com SAPS-I e SOFA; modelo logístico univariado treinado no treino):
SAPS-I AUROC 0,636, SOFA 0,636; **M1 g7 − SAPS-I = +0,198 [+0,168; +0,229]** (bootstrap pareado, 2.000 reamostras).

## Leitura
- A troca pós-treino (cenário de 17/11) perde benefício líquido em 10–30% (ICs excluem 0). Com o M1 grau 7,
  as diferenças de benefício líquido ficam em torno de zero em todos os limiares (ICs incluem 0).
- A perda de especificidade no limiar de 10% cai de 2,9 para 1,7 pp; ainda significativa.
- O grau 3 continua perdendo benefício líquido.

## Arquivos
`tabelas/` (calibração, benefício líquido, pontos de operação, diferenças pareadas, escores, verificações),
`figuras/fig_m1_decision_curve.*`, `figuras/fig_m1_calibration.*`, `dados_dos_graficos/`.
