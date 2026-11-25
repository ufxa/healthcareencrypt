# M2 — Validação externa no eICU-CRD Demo (sem retreino)

- **Base:** eICU Collaborative Research Database Demo v2.0.1 (PhysioNet, acesso aberto, ODbL), baixada em 2026-11-23;
  12 tabelas conferidas com o `SHA256SUMS.txt` oficial (`data/raw/eicu_demo/`, fora do git).
- **Coorte:** `scripts/build_eicu_demo_cohort.py` — mesmas 48 variáveis e unidades do PhysioNet 2012; critério do desafio
  2012 (adulto, 1ª internação na UTI, ≥ 48 h, desfecho conhecido); janela 0–48 h. Mapeamento documentado no script.
  Arquivos derivados (`data/processed/eicu_demo*.csv`) ficam fora do git; `*_build.json` com contagens e sha256 é versionado.
- **Validação:** `scripts/external_validation_m1.py` — checkpoints das 10 réplicas da campanha M1 e pré-processamento
  ajustado **só no treino do PhysioNet** (`src/datagen/external.py`, conferido idêntico ao `load_and_preprocess`).
  Probabilidades em claro com a função exata de cada circuito (no PhysioNet, CKKS × claro ≤ 2,5e-5); CKKS no eICU medido no Apollo (job 205501): AUROC 0,7799 idêntico ao claro, max |Δp| ≤ 2,4e-5 (`data/results/m2_apollo/`).
  Recalibração de Platt transportada da validação do PhysioNet (não reajustada no eICU). Rótulo: **medido**.

## Coortes
| Coorte | Internações | Hospitais | Óbitos (%) | APACHE IVa disponível |
|---|---|---|---|---|
| Principal (≥ 48 h) | 783 | 180 | 92 (11,7%) | 660 |
| Sensibilidade (≥ 24 h) | 1.401 | 186 | 121 (8,6%) | 1.168 |

## AUROC (média de 10 réplicas; IC 95% por bootstrap de pacientes, 2.000 reamostras estratificadas)
| Modelo | Principal (≥ 48 h) | Sensibilidade (≥ 24 h) |
|---|---|---|
| ReLU (claro) | 0,772 [0,722; 0,819] | 0,824 [0,788; 0,858] |
| Troca pós-treino g7 | 0,787 [0,738; 0,832] | 0,835 [0,798; 0,868] |
| **M1 g7** | **0,780 [0,730; 0,827]** | **0,830 [0,793; 0,864]** |
| M1 g3 | 0,782 [0,732; 0,829] | 0,830 [0,792; 0,864] |
| APACHE IVa (mesmos pacientes com escore) | 0,790 (n = 660) | 0,839 (n = 1.168) |

Diferenças pareadas (bootstrap de pacientes): M1 g7 − ReLU +0,008 [−0,001; +0,018] (principal), +0,006 [−0,001; +0,014]
(sensibilidade); M1 g7 − APACHE IVa −0,012 [−0,059; +0,035] e −0,009 [−0,044; +0,024]. Calibração bruta ruim (ECE 0,29–0,34,
efeito do peso da classe positiva no treino); após a recalibração transportada, ECE ≈ 0,05–0,06.

## Deslocamento de dados e tamanho da amostra (ressalvas)
- **Ausência muito maior que no PhysioNet**, imputada com estatísticas do treino do PhysioNet: pressão arterial invasiva
  ~76% ausente, colesterol 90%, troponina T 97%, troponina I 73%, lactato 70% (`data/processed/eicu_demo_build.json`).
- **Tipo de UTI:** 582 das 783 internações (74%) caíram em "MICU" por causa da reclassificação de "Med-Surg ICU"
  (admissão não cirúrgica → MICU); a distribuição difere muito da do PhysioNet.
- **~4 internações por hospital** (783 em 180 hospitais): não há análise por hospital; descrever como
  "amostra multicêntrica de 180 hospitais" (186 na coorte de sensibilidade).
- **92 óbitos:** ICs de ±0,05 no AUROC; todas as comparações externas são **exploratórias**. M1 − ReLU +0,008
  [−0,001; +0,018] **não** pode ser lido como "melhor"; o único contraste confirmatório continua sendo o H3 interno
  (regras em `data/results/m1_jbhi/robustez/README.md`).

## Leitura (exploratória; a hipótese confirmatória H3 é a interna)
- Queda esperada de transporte na coorte principal (0,835 → ~0,78); na coorte ≥ 24 h, desempenho próximo ao interno.
- Fora do centro de desenvolvimento, as redes com ativação polinomial não ficaram abaixo da ReLU (diferenças pequenas, ICs incluindo zero; não é evidência de superioridade).
- Desempenho estatisticamente indistinguível do APACHE IVa, que usa diagnóstico de admissão e piores valores das 24 h.
- Limites: amostra pequena (92 óbitos), mapeamento de variáveis aproximado (ex.: SaO2 só de gasometria, tipo de UTI
  "Med-Surg" reclassificado), recalibração transportada.

## Calibração e benefício líquido externos (W5 da revisão 06; pós-revisão, exploratório)
Gerado por `python3 scripts/calibracao_externa.py` (2026-11-25) a partir de `predicoes_externas.npz` (recalibração de Platt
transportada do PhysioNet, nada reajustado no eICU). Média de 10 réplicas; IC 95% por bootstrap de pacientes estratificado
(2.000 reamostras). Saídas: `calibracao_externa/calibracao_externa.{json,csv}`.

| Coorte | Modelo | O/E [IC 95%] | Intercepto (CITL) | Inclinação | ECE | NB 10% [IC 95%] |
|---|---|---|---|---|---|---|
| ≥ 48 h (783; NB tratar todos = 0,019) | ReLU | 0,706 [0,667; 0,748] | −0,48 | 0,91 | 0,053 | 0,048 [0,038; 0,056] |
| | Troca g7 | 0,679 [0,640; 0,722] | −0,55 | 0,96 | 0,057 | 0,051 [0,042; 0,059] |
| | **M1 g7** | **0,688 [0,648; 0,732]** | **−0,53** | **0,92** | **0,056** | **0,048 [0,039; 0,057]** |
| ≥ 24 h (1.401; NB tratar todos = −0,015) | M1 g7 | 0,611 [0,580; 0,644] | −0,67 | 1,08 | 0,056 | 0,033 [0,027; 0,038] |

(Valores completos de todos os modelos no CSV/JSON.) Diferença pareada de NB, M1 g7 − ReLU (≥ 48 h): +0,001 [−0,004; +0,005]
a 10%, +0,005 [+0,002; +0,009] a 20%, +0,006 [+0,001; +0,010] a 30%.

**Leitura:** todos os modelos **superestimam o risco** fora do centro de origem (razão observado/esperado ≈ 0,6–0,7: o risco
médio previsto é maior que a mortalidade observada de 11,7%), mesmo após a recalibração transportada. A discriminação
transporta melhor que o risco absoluto; uso clínico exigiria recalibração local. Ainda assim, o benefício líquido a 10%
fica acima de tratar todos e de não tratar ninguém, e as redes polinomiais não ficam abaixo da ReLU.
