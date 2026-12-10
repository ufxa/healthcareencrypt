# Resumo dos experimentos locais (gerado por analise.py; não editar à mão)

Todos post hoc e exploratórios, em texto claro (ver PROTOCOLO.md). Rótulo: medido (esta máquina).

Controle de reprodução (braços retreinados × `sensibilidade_preproc.py` guardado): máx. |Δ AUROC de teste| = 0.0 em 60 comparações.

## E1/E2 — braço original (partição 42, 10 sementes)

| Método | AUROC teste [IC 95% t] | AUROC eICU (média) | ECE | NB 10% | Sens/Esp 10% |
|---|---|---|---|---|---|
| ReLU (claro) | 0.8352 [0.8327; 0.8378] | 0.772 | 0.016 | 0.0870 | 85.3/64.1 |
| troca pós-treino g7 | 0.8251 [0.8235; 0.8268] | 0.787 | 0.012 | 0.0850 | 85.8/61.2 |
| M1 g7 | 0.8328 [0.8310; 0.8346] | 0.780 | 0.012 | 0.0868 | 86.3/62.4 |
| GBDT, mesmas entradas | 0.8401 [0.8378; 0.8424] | 0.784 | 0.013 | 0.0878 | 84.8/65.7 |
| GBDT nativo (brutas) | 0.8478 [0.8454; 0.8501] | 0.791 | 0.014 | 0.0888 | 84.3/67.5 |

| Contraste (teste) | ΔAUROC | ΔNB 10% |
|---|---|---|
| m1_7 - relu | -0.0024 [-0.0065; +0.0016], p_perm = 0.215 | -0.0002 [-0.0015; +0.0010], p_perm = 0.668 |
| swap7 - relu | -0.0101 [-0.0115; -0.0087], p_perm = 0.002 | -0.0020 [-0.0032; -0.0008], p_perm = 0.010 |
| m1_7 - swap7 | +0.0077 [+0.0047; +0.0106], p_perm = 0.004 | +0.0018 [+0.0002; +0.0034], p_perm = 0.035 |
| gbdt - relu | +0.0049 [+0.0019; +0.0080], p_perm = 0.010 | +0.0008 [-0.0009; +0.0026], p_perm = 0.266 |
| gbdt_nativo - relu | +0.0125 [+0.0094; +0.0157], p_perm = 0.002 | +0.0018 [+0.0005; +0.0032], p_perm = 0.020 |
| gbdt_nativo - m1_7 | +0.0150 [+0.0116; +0.0184], p_perm = 0.002 | +0.0021 [+0.0009; +0.0033], p_perm = 0.002 |
| gbdt - m1_7 | +0.0073 [+0.0037; +0.0110], p_perm = 0.002 | +0.0011 [-0.0005; +0.0027], p_perm = 0.145 |
| gbdt_nativo - gbdt | +0.0076 [+0.0059; +0.0094], p_perm = 0.002 | +0.0010 [-0.0002; +0.0022], p_perm = 0.078 |

## E1/E2 — braço isolado (partição 42, 10 sementes)

| Método | AUROC teste [IC 95% t] | AUROC eICU (média) | ECE | NB 10% | Sens/Esp 10% |
|---|---|---|---|---|---|
| ReLU (claro) | 0.8362 [0.8344; 0.8380] | 0.775 | 0.015 | 0.0871 | 85.5/64.0 |
| troca pós-treino g7 | 0.8258 [0.8243; 0.8272] | 0.787 | 0.012 | 0.0856 | 86.2/61.3 |
| M1 g7 | 0.8316 [0.8298; 0.8334] | 0.780 | 0.012 | 0.0865 | 86.3/62.1 |
| GBDT, mesmas entradas | 0.8391 [0.8367; 0.8416] | 0.780 | 0.014 | 0.0882 | 85.3/65.4 |
| GBDT nativo (brutas) | 0.8478 [0.8454; 0.8501] | 0.791 | 0.014 | 0.0888 | 84.3/67.5 |

| Contraste (teste) | ΔAUROC | ΔNB 10% |
|---|---|---|
| m1_7 - relu | -0.0046 [-0.0076; -0.0017], p_perm = 0.004 | -0.0007 [-0.0015; +0.0001], p_perm = 0.096 |
| swap7 - relu | -0.0105 [-0.0112; -0.0097], p_perm = 0.002 | -0.0016 [-0.0027; -0.0005], p_perm = 0.018 |
| m1_7 - swap7 | +0.0058 [+0.0033; +0.0084], p_perm = 0.006 | +0.0009 [-0.0001; +0.0019], p_perm = 0.084 |
| gbdt - relu | +0.0029 [-0.0000; +0.0058], p_perm = 0.039 | +0.0011 [-0.0000; +0.0022], p_perm = 0.051 |
| gbdt_nativo - relu | +0.0115 [+0.0085; +0.0146], p_perm = 0.002 | +0.0017 [+0.0006; +0.0028], p_perm = 0.012 |
| gbdt_nativo - m1_7 | +0.0162 [+0.0134; +0.0189], p_perm = 0.002 | +0.0024 [+0.0011; +0.0037], p_perm = 0.002 |
| gbdt - m1_7 | +0.0075 [+0.0044; +0.0107], p_perm = 0.004 | +0.0018 [+0.0005; +0.0031], p_perm = 0.020 |
| gbdt_nativo - gbdt | +0.0086 [+0.0060; +0.0113], p_perm = 0.002 | +0.0006 [-0.0007; +0.0019], p_perm = 0.305 |

## E3 — 20 partições independentes (braço isolado)

| Método | AUROC teste [IC 95% t] | DP entre partições |
|---|---|---|
| ReLU (claro) | 0.8371 [0.8325; 0.8416] | 0.0097 |
| troca pós-treino g7 | 0.8294 [0.8252; 0.8336] | 0.0090 |
| M1 g7 | 0.8404 [0.8355; 0.8453] | 0.0105 |
| GBDT nativo (brutas) | 0.8597 [0.8558; 0.8635] | 0.0083 |

| Contraste | Δ (IC 95% t sobre partições) | n+/n− | média sem 1 partição |
|---|---|---|---|
| m1_7 - relu | +0.0033 [+0.0006; +0.0060], p_perm = 0.016 | 14/6 | +0.0026 a +0.0037 |
| swap7 - relu | -0.0077 [-0.0096; -0.0058], p_perm = 0.000 | 1/19 | -0.0083 a -0.0074 |
| m1_7 - swap7 | +0.0110 [+0.0091; +0.0129], p_perm = 0.000 | 20/0 | +0.0105 a +0.0114 |
| gbdt_nativo - relu | +0.0226 [+0.0186; +0.0265], p_perm = 0.000 | 20/0 | +0.0217 a +0.0233 |
| gbdt_nativo - m1_7 | +0.0193 [+0.0151; +0.0235], p_perm = 0.000 | 20/0 | +0.0184 a +0.0199 |

## E4 — aproximações da ativação (grau 7, braço isolado, 10 sementes; sem CKKS)

ReLU: 0.8362

| Variante | erro máx / RMS | troca − ReLU | M1 − ReLU | M1 − M1 Chebyshev [−5,5] |
|---|---|---|---|---|
| cheb_a5 | 0.214 / 0.056 | -0.0105 [-0.0112; -0.0097], p_perm = 0.002 | -0.0046 [-0.0076; -0.0017], p_perm = 0.004 | ref. |
| cheb_a3 | 0.128 / 0.034 | -0.0054 [-0.0060; -0.0048], p_perm = 0.002 | -0.0001 [-0.0024; +0.0021], p_perm = 0.889 | +0.0045 [+0.0024; +0.0066], p_perm = 0.004 |
| cheb_a8 | 0.342 / 0.090 | -0.0147 [-0.0157; -0.0138], p_perm = 0.002 | -0.0080 [-0.0108; -0.0051], p_perm = 0.002 | -0.0033 [-0.0052; -0.0015], p_perm = 0.008 |
| minimax_a5 | 0.115 / 0.080 | -0.0082 [-0.0089; -0.0076], p_perm = 0.002 | -0.0023 [-0.0056; +0.0010], p_perm = 0.172 | +0.0023 [+0.0006; +0.0040], p_perm = 0.008 |
| treinavel_a5 | 0.214 / 0.056 | -0.0105 [-0.0112; -0.0097], p_perm = 0.002 | -0.0016 [-0.0034; +0.0002], p_perm = 0.078 | +0.0030 [+0.0006; +0.0055], p_perm = 0.018 |

## E5 — eICU demo (783 estadas, 92 óbitos)

Fluxo de exclusão:

- estadas no demo: 2520
- idade >= 16 anos: 2515 (−5)
- primeira estada na UTI (unitvisitnumber == 1): 2114 (−401)
- estada na UTI >= 48 h: 793 (−1321)
- status de alta hospitalar conhecido: 783 (−10)
- hospitais na coorte final: 180
- óbitos na coorte final: 92

| Braço | Método | Recalibração | AUROC | O/E [IC] | Inclinação | NB 10% [IC] |
|---|---|---|---|---|---|---|
| original | ReLU (claro) | transportada | 0.772 | 0.71 [nan; nan] | 0.91 | 0.047 [nan; nan] |
| original | ReLU (claro) | local_platt_cv10 | 0.768 | 1.00 [nan; nan] | 0.98 | 0.050 [nan; nan] |
| original | ReLU (claro) | local_intercepto_cv10 | 0.771 | 1.00 [nan; nan] | 0.78 | 0.051 [nan; nan] |
| original | troca pós-treino g7 | transportada | 0.787 | 0.68 [nan; nan] | 0.96 | 0.051 [nan; nan] |
| original | troca pós-treino g7 | local_platt_cv10 | 0.784 | 1.00 [nan; nan] | 0.98 | 0.054 [nan; nan] |
| original | troca pós-treino g7 | local_intercepto_cv10 | 0.786 | 1.00 [nan; nan] | 1.22 | 0.053 [nan; nan] |
| original | M1 g7 | transportada | 0.780 | 0.69 [nan; nan] | 0.92 | 0.048 [nan; nan] |
| original | M1 g7 | local_platt_cv10 | 0.777 | 1.00 [nan; nan] | 0.98 | 0.053 [nan; nan] |
| original | M1 g7 | local_intercepto_cv10 | 0.779 | 1.00 [nan; nan] | 0.87 | 0.054 [nan; nan] |
| original | GBDT, mesmas entradas | transportada | 0.784 | 0.80 [nan; nan] | 0.85 | 0.055 [nan; nan] |
| original | GBDT, mesmas entradas | local_platt_cv10 | 0.781 | 1.00 [nan; nan] | 0.98 | 0.057 [nan; nan] |
| original | GBDT, mesmas entradas | local_intercepto_cv10 | 0.783 | 1.00 [nan; nan] | 0.75 | 0.057 [nan; nan] |
| original | GBDT nativo (brutas) | transportada | 0.791 | 0.74 [nan; nan] | 0.89 | 0.055 [nan; nan] |
| original | GBDT nativo (brutas) | local_platt_cv10 | 0.789 | 1.00 [nan; nan] | 0.98 | 0.057 [nan; nan] |
| original | GBDT nativo (brutas) | local_intercepto_cv10 | 0.791 | 1.00 [nan; nan] | 0.77 | 0.058 [nan; nan] |
| isolado | ReLU (claro) | transportada | 0.775 | 0.71 [0.67; 0.75] | 0.92 | 0.047 [0.037; 0.055] |
| isolado | ReLU (claro) | local_platt_cv10 | 0.772 | 1.00 [0.94; 1.06] | 0.98 | 0.051 [0.040; 0.061] |
| isolado | ReLU (claro) | local_intercepto_cv10 | 0.775 | 1.00 [0.93; 1.07] | 0.81 | 0.052 [0.041; 0.062] |
| isolado | troca pós-treino g7 | transportada | 0.787 | 0.68 [0.64; 0.72] | 0.96 | 0.051 [0.042; 0.059] |
| isolado | troca pós-treino g7 | local_platt_cv10 | 0.784 | 1.00 [0.94; 1.07] | 0.98 | 0.053 [0.043; 0.064] |
| isolado | troca pós-treino g7 | local_intercepto_cv10 | 0.786 | 1.00 [0.95; 1.05] | 1.23 | 0.053 [0.042; 0.063] |
| isolado | M1 g7 | transportada | 0.780 | 0.68 [0.65; 0.72] | 0.93 | 0.048 [0.039; 0.056] |
| isolado | M1 g7 | local_platt_cv10 | 0.778 | 1.00 [0.94; 1.06] | 0.98 | 0.053 [0.043; 0.064] |
| isolado | M1 g7 | local_intercepto_cv10 | 0.780 | 1.00 [0.93; 1.07] | 0.88 | 0.053 [0.043; 0.064] |
| isolado | GBDT, mesmas entradas | transportada | 0.780 | 0.80 [0.75; 0.86] | 0.83 | 0.056 [0.046; 0.064] |
| isolado | GBDT, mesmas entradas | local_platt_cv10 | 0.778 | 1.00 [0.94; 1.06] | 0.98 | 0.056 [0.047; 0.066] |
| isolado | GBDT, mesmas entradas | local_intercepto_cv10 | 0.780 | 1.00 [0.92; 1.09] | 0.70 | 0.056 [0.046; 0.067] |
| isolado | GBDT nativo (brutas) | transportada | 0.791 | 0.74 [0.69; 0.79] | 0.89 | 0.055 [0.046; 0.064] |
| isolado | GBDT nativo (brutas) | local_platt_cv10 | 0.789 | 1.00 [0.94; 1.07] | 0.98 | 0.057 [0.047; 0.066] |
| isolado | GBDT nativo (brutas) | local_intercepto_cv10 | 0.791 | 1.00 [0.92; 1.09] | 0.77 | 0.058 [0.048; 0.068] |

| Braço | Contraste AUROC no eICU | Δ [IC 95% bootstrap] |
|---|---|---|
| original | m1_7 - relu | +0.008 [-0.001; +0.018] |
| original | m1_7 - swap7 | -0.007 [-0.016; +0.002] |
| original | gbdt_nativo - relu | +0.020 [-0.013; +0.054] |
| original | gbdt_nativo - m1_7 | +0.012 [-0.021; +0.045] |
| original | gbdt - relu | +0.012 [-0.012; +0.037] |
| isolado | m1_7 - relu | +0.005 [-0.004; +0.015] |
| isolado | m1_7 - swap7 | -0.007 [-0.015; +0.002] |
| isolado | gbdt_nativo - relu | +0.016 [-0.017; +0.051] |
| isolado | gbdt_nativo - m1_7 | +0.011 [-0.022; +0.045] |
| isolado | gbdt - relu | +0.005 [-0.017; +0.029] |

## Subgrupos no teste do PhysioNet (braço isolado, média de 10 sementes)

| Subgrupo | n (óbitos) | ReLU | M1 g7 | GBDT nativo |
|---|---|---|---|---|
| feminino | 1091 (164) | 0.8485 | 0.8440 | 0.8536 |
| masculino | 1307 (177) | 0.8268 | 0.8216 | 0.8431 |
| idade < 65 | 1059 (101) | 0.8679 | 0.8614 | 0.8767 |
| idade >= 65 | 1341 (240) | 0.8039 | 0.7997 | 0.8168 |
