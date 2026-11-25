# M2 no Apollo — lote cheio, eICU sob CKKS e baseline estilo C030

- **Job:** 205501 (cpuq, nó do Apollo, AMD EPYC 7713, 16 CPUs fixadas, 59G), 2026-11-24/25, exit 0, 1h59 de parede,
  1120% de CPU (70% de eficiência), pico de RSS 5,1 GB. Código `src/experiments/run_m2.py` (commit `f964c29`), pacote
  `hemed_apollo_m2.tar.gz` (sha256 `1311d123…`). Coorte de desenvolvimento sha256 `eac2417a…`; eICU sha256 `7d65dfaf…`
  (igual à local). Brutos: `data/results/cluster_raw/m2_2026-11-25/` (fora do git; `m2_results.tar.gz` sha256 `b234b5d4…`).
  Aqui: `c030.json`, `slots.json` e `eicu_resumo.json` (sem predições). Rótulo: **medido**. Tudo exploratório.

## 1. Lote cheio (rede M1 grau 7 da réplica 0, n = 2^15, 16 workers)
| Lote (posições) | Registros reais | Tempo de parede | ms por registro real | ms por posição | AUROC CKKS = claro |
|---|---|---|---|---|---|
| 2.400 (teste inteiro) | 2.400 | 534,3 s | 222,6 | 222,6 | 0,8320 |
| 16.384 (capacidade) | 2.400 | 526,8 s | 219,5 | **32,2** | 0,8320 |

- Dentro do mesmo job, o custo não depende do tamanho do lote (526,8 × 534,3 s).
- Neste job cada passagem levou ~500–530 s, contra ~325 s por passagem na campanha M1 (outro dia, carga do nó
  diferente): compare latências **dentro** de um mesmo job. Com o lote de 512 da campanha, 677 ms por registro real.

## 2. eICU-CRD Demo sob CKKS (783 internações, 10 redes M1 grau 7, um lote cada)
AUROC CKKS 0,7799 [0,7767; 0,7830] (média das 10 redes; faixa 0,770–0,787), **idêntico ao cálculo em claro local
(0,7799)**; |AUROC CKKS − claro| ≤ 1,6e-5; max |Δp| ≤ 2,4e-5. ~501 s por passagem.

## 3. Baseline estilo C030 (48-16-1, ativação x², n = 2^13, cadeia [40,26,26,26,26,40], lote de 4.096 posições)
Inspirado em Haq et al. 2025 (C030), não é reprodução. 10 sementes treinadas no PhysioNet (mesma divisão).
- AUROC CKKS 0,8292 [0,8275; 0,8308]; |AUROC CKKS − claro| ≤ 3,3e-5; max |Δp| 3,1e-3 (escala 2^26).
- **4,10 s por lote de 2.400 (1,71 ms por registro)** no mesmo nó.

| Diferença pareada por semente (n = 10) | Média [IC 95% t] | p (t) | p (permutação de sinais) |
|---|---|---|---|
| M1 g7 CKKS − rede rasa x² CKKS | **+0,0036 [+0,0010; +0,0063]** | 0,013 | 0,022 |
| ReLU (claro) − rede rasa x² CKKS | +0,0061 [+0,0031; +0,0090] | — | 0,004 |

**Leitura (exploratória):** a rede profunda com M1 tem AUROC um pouco maior que a rede rasa x² (+0,004), mas custa
~130× mais tempo por lote (534 s × 4,1 s no mesmo job). É um compromisso acurácia × latência a discutir no artigo;
a rede rasa é uma alternativa prática quando a latência importa. Sem predições da rede rasa salvas: só comparação
por semente (sem bootstrap de pacientes).
