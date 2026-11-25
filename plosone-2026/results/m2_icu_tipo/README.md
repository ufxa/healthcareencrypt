# A2 — Análises por tipo de UTI no PhysioNet 2012 (exploratórias)

Gerado por `python3 scripts/icu_type_analysis.py` (laptop, 2026-11-23). Rótulo: **medido** (em claro; no PhysioNet o
CKKS reproduziu as funções em claro com diferença ≤ 2,5e-5 em probabilidade). Médias de 10 sementes [IC 95% t].

## Parte 1 — Subgrupos do teste fixo (predições da campanha M1)
| UTI | n | óbitos | ReLU | Troca g7 | M1 g7 CKKS | M1 g7 − ReLU |
|---|---|---|---|---|---|---|
| Coronariana (CCU) | 350 | 57 | 0,811 | 0,812 | 0,818 | +0,007 |
| Pós-op. cardíaca (CSRU) | 491 | 31 | 0,850 | 0,845 | 0,853 | +0,003 |
| Clínica (MICU) | 893 | 155 | 0,810 | 0,791 | 0,802 | −0,008 |
| Cirúrgica (SICU) | 666 | 98 | 0,854 | 0,845 | 0,853 | −0,001 |

## Parte 2 — Deixa um tipo de UTI fora (treina em 3 tipos, testa em todas as internações do 4º)
Pré-processamento ajustado só no treino; indicadores de tipo de UTI zerados; M1 com inicializações do zero/ajuste fino,
penalidade 0 (nunca escolhida na campanha), seleção na validação.

| UTI deixada fora | n teste (óbitos) | ReLU | Troca g7 | M1 g7 | M1 g7 − ReLU | M1 g7 − troca g7 |
|---|---|---|---|---|---|---|
| CCU | 1.769 (224) | 0,820 | 0,822 | 0,822 | +0,002 [−0,003; +0,008] | +0,000 [−0,003; +0,003] |
| CSRU | 2.530 (123) | 0,857 | 0,851 | 0,858 | +0,001 [−0,004; +0,006] | +0,007 [+0,003; +0,011] |
| MICU | 4.293 (852) | 0,763 | 0,760 | 0,766 | +0,004 [+0,000; +0,007] | +0,006 [+0,002; +0,009] |
| SICU | 3.408 (508) | 0,782 | 0,776 | 0,785 | +0,003 [−0,006; +0,013] | +0,009 [+0,003; +0,016] |

## Leitura
- Transferir para um tipo de UTI não visto custa AUROC sobretudo na UTI clínica (0,76) e cirúrgica (0,78).
- Em todos os 4 cenários, o M1 grau 7 fica **igual ou acima** da ReLU e, em 3 de 4, acima da troca pós-treino —
  coerente com a validação externa no eICU. Nenhuma correção para múltiplas comparações (exploratório).
