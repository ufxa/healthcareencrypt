# Campanha M1 + P1 + P2 (JBHI) — resultados

- **Origem:** Apollo (CENAPAD-UFC), jobs 205047–205059, pacote `hemed_apollo_jbhi.tar.gz`
  (sha256 `57870a1d…`), código `etapa/m1-treino-polinomial` @ `eff842f`. Todos os jobs terminaram com código 0.
- **Dados brutos:** `data/results/cluster_raw/jbhi_m1_2026-11/` (fora do git), `jbhi_results.tar.gz` sha256 `f073daa8…`.
- **Coorte:** PhysioNet 2012, sha256 `eac2417a…` em todos os manifestos; 10 réplicas (sementes 42–51, divisão 42).
- **Resumo:** `m1_summary.json/.csv`, gerado no cluster por `src/evaluation/summarize_m1.py`
  e **reproduzido idêntico localmente** em 2026-11-22.

## Conferências
- Rede de referência (ReLU): AUROC idêntico, réplica a réplica, ao da campanha de 2026-11-17 (diferença máx. 0,0).
- Troca pós-treino grau 7 em claro × HE grau 7 de 17/11: diferença máx. 1,4e-6.
- CKKS × mesma rede em claro (redes M1): diferença máx. de probabilidade 2,5e-5 (grau 7) e 2,1e-5 (grau 3).
- Log de auditoria verificado e adulteração detectada em todas as 20 execuções HE.
- Configuração escolhida (só validação): grau 7 — do zero 7×, ajuste fino 3×; grau 3 — 5×/5×; penalidade sempre 0 (inativa).

## Resultados (AUROC, média [IC 95%], n = 10) — rótulo: medido
| Método | AUROC |
|---|---|
| Referência ReLU (claro) | 0,8352 [0,8327; 0,8378] |
| Troca pós-treino, grau 7 (cenário de 17/11) | 0,8251 [0,8235; 0,8268] |
| **M1 grau 7, CKKS** | **0,8328 [0,8310; 0,8346]** |
| Troca pós-treino, grau 3 | 0,8175 [0,8157; 0,8192] |
| M1 grau 3, CKKS | 0,8232 [0,8206; 0,8258] |
| P1 regressão logística, CKKS (n=2^13) | 0,8169 (= claro; erro máx. no logit 6,2e-7) |
| P2 DP-SGD (ε = 0,995) | 0,7763 ± 0,0076 (DP) |

| Diferença pareada | Média [IC 95%] |
|---|---|
| **H3: M1 grau 7 CKKS − ReLU** | **−0,0024 [−0,0065; +0,0016]**, p = 0,21 |
| Troca pós-treino grau 7 − ReLU | −0,0101 [−0,0115; −0,0087] |
| Recuperado pelo M1, grau 7 | +0,0077 [+0,0047; +0,0106] |
| M1 grau 3 CKKS − ReLU | −0,0120 [−0,0159; −0,0081] |
| Recuperado pelo M1, grau 3 | +0,0057 [+0,0022; +0,0092] |

**H3 pela regra pré-registrada (−0,003):** não refutada (o IC não fica todo abaixo de −0,003); a média
(−0,0024) atinge a meta, mas o IC não exclui perdas de até 0,0065. Não houve diferença significativa
em relação à rede ReLU em claro. O efeito robusto é a recuperação de +0,0077 (≈ 76% da perda de 0,010).

## Latência (Apollo, 16 workers; nós compartilhados)
- M1 grau 7: 324,8 s/lote de 512 (677 ms por registro real); grau 3: 330,8 s/lote.
- P1: 462 ms/lote. Treino M1 incluído no job; réplicas de 48 min a 1h32.
