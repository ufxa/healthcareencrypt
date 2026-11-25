# Campanha JBHI no Apollo (M1 + P1 + P2) — passo a passo

Uma submissão só coloca na fila tudo o que a revisão para a JBHI precisa:

| Job | O que faz | Recursos pedidos |
|---|---|---|
| `hemed_m1r0` … `hemed_m1r9` | M1: por réplica (semente 42+i), treina a rede de referência (ReLU), treina as redes com a ativação polinomial (graus 7 e 3; escolha só na validação) e roda a inferência **CKKS real** das redes escolhidas (n=2^15) | 16 CPUs, 59G, 3 h cada; 2 por vez |
| `hemed_m1_logreg` | P1: regressão logística **criptografada** no PhysioNet 2012 | 1 CPU, 2G, 1 h |
| `hemed_m1_dpsgd` | P2: DP-SGD (ε = 1), 10 sementes, no PhysioNet 2012 | 4 CPUs, 8G, 1 h |
| `hemed_m1_sum` | resumo (`m1_summary.json/.csv`) depois que todos terminarem | 1 CPU, 2G, 15 min |

Dimensionamento: o mesmo circuito da campanha PhysioNet de 2026-11-17 (pico de memória
do piloto 46,6 GB → 59G; réplicas de 34 min a 1h02). O treino extra do M1 levou ~3 min no
teste local. O tempo de 3 h deixa ~2,5× de folga.

## Regras do CENAPAD-UFC (antes de tudo)

- Acesso só a partir da rede da instituição de pesquisa (nada de hotspot/VPN).
- Uso dentro do projeto registrado; só quem assinou o Termo de Responsabilidade.
- No headnode, só comandos simples (descompactar, `sbatch`, `squeue`). Todo o processamento
  roda via Slurm; os scripts fixam cada job nas CPUs pedidas e param o job a 90% da memória.
- Publicações citam o apoio do CENAPAD-UFC.

## 1. No seu computador

O pacote já vem pronto em `dist/hemed_apollo_jbhi.tar.gz` (o sha256 está na entrega da
etapa M1). Para refazer: `bash slurm/make_bundle_jbhi.sh`.

## 2. No Apollo (headnode)

```bash
mkdir -p ~/artigo14_jbhi && cd ~/artigo14_jbhi
# envie dist/hemed_apollo_jbhi.tar.gz para esta pasta (Teleport) e confira:
sha256sum hemed_apollo_jbhi.tar.gz
tar -xzf hemed_apollo_jbhi.tar.gz
ln -s ~/artigo14/.venv .venv          # mesmo ambiente da campanha de 17/11
DRY_RUN=1 bash slurm/submit_jbhi.sh   # mostra o que será submetido, sem submeter
bash slurm/submit_jbhi.sh             # responda "s" à pergunta da regra 4
```

O script recusa submeter se já houver jobs `hemed_*` na fila, se o pacote não bater com
`data/SHA256SUMS_jbhi` ou se faltar o `.venv`.

## 3. Acompanhar e trazer os resultados

```bash
squeue -u $USER
cat m1_summary.csv                    # quando o hemed_m1_sum terminar
tar -czf jbhi_results.tar.gz runs_m1 m1_state/*/manifest.json extras m1_summary.* hemed_m1*.out hemed_m1*.err
sha256sum jbhi_results.tar.gz
```

Baixe `jbhi_results.tar.gz` (o CENAPAD não faz backup). Se uma réplica falhar, basta rodar
`bash slurm/submit_jbhi.sh` de novo: as réplicas prontas são puladas.
