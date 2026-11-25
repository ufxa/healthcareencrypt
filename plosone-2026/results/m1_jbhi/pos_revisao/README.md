# Análises pós-revisão W2 e W3 (etapa 05b-A): exploratórias

Respondem às críticas W2 (pré-processamento ajustado fora do treino interno) e W3 (atribuição do ganho do M1 a treinar
mais/selecionar entre mais) do parecer da etapa 06. **São pós-revisão e exploratórias:** não substituem nem alteram o H3,
que continua sendo o único contraste confirmatório, nem os resultados preservados da campanha M1 (`../m1_summary.*`,
`../robustez/`). ICs nominais, sem correção de multiplicidade.

- **Rótulo:** `medido` (laptop, em claro, 2026-11-25; torch 2.12.1, numpy 2.5.0, scikit-learn 1.9.0; 3 threads do torch
  por processo, dois processos em paralelo). Coorte `data/processed/physionet2012.csv` (sha256 `eac2417a…`), split externo
  semente 42 (teste fixo de 2.400 pacientes), sementes de treino 42–51, como na campanha.
- **Sem CKKS.** Na campanha M1, o CKKS reproduziu as mesmas redes em claro com diferença ≤ 2,5e-5 (probabilidade), por
  isso as redes polinomiais aqui são avaliadas com a função em claro do circuito (`run_m1.cleartext_polynomial_logits`).
  Nesta reexecução, a AUROC do M1 g7 em claro difere da AUROC CKKS da campanha em no máximo 1,4e-6.
- **Seleção só na validação.** Toda escolha (configuração da grade, λ, inicialização) usa só a AUROC de validação, pela
  regra de `run_m1.select_configuration`. A AUROC de teste das configurações não escolhidas fica gravada nos JSON por
  semente apenas para transparência (`test_auroc_not_used_for_selection`).
- **Estatística:** para cada contraste, as 10 diferenças pareadas por semente; média, IC 95% do t pareado (9 g.l.),
  permutação exata de sinais bilateral (2¹⁰ padrões, `robustez_h3.sign_flip`; p = 0,002 é o mínimo possível) e, como
  diagnóstico, a faixa das médias retirando uma semente de cada vez. As 10 sementes compartilham coorte e teste: medem
  variação entre sementes de treino, não estudos independentes.

Gerado por:

```
M1_RAW_DIR=<raiz da campanha M1, com runs_m1/ e m1_state/> python3 scripts/sensibilidade_preproc.py --threads 3
M1_RAW_DIR=<idem> python3 scripts/controle_orcamento.py --threads 3
```

Arquivos: `sensibilidade_preproc.{json,csv}`, `controle_orcamento.{json,csv}` e `por_semente/*.json` (um por semente e
análise; os scripts reaproveitam esses arquivos e só reagregam). Reexecutar uma semente do zero reproduz o JSON
idêntico (conferido na semente 44).

## Conferência de reprodução antes da análise

| Item | Resultado |
|---|---|
| Pré-processamento original (`load_and_preprocess`) no laptop | idêntico bit a bit ao da campanha: os checkpoints da campanha avaliados no laptop dão as mesmas AUROCs de teste (10/10, diferença 0) |
| Reimplementação do pré-processamento com ajuste em subconjunto (`preprocess_fit`) | ajustada como na campanha, reproduz `load_and_preprocess` bit a bit (asserção no script, 10/10) |
| ReLU de referência retreinada no laptop (`train_one_run`) | igual à campanha em 6/10 sementes; nas outras 4, diferença de AUROC de teste ≤ 4,7e-5 (mesma época escolhida). Atribuído ao build do torch/CPU (cluster: torch 2.14.1+cpu, AMD EPYC; laptop: torch 2.12.1); o número de threads não muda o resultado no laptop (1 e 6 threads iguais) |
| Troca pós-treino g7 e M1 g7 retreinados no laptop (braço "original" de W2) | diferença ≤ 1,9e-5 (troca) e ≤ 2,1e-5 (M1) frente à campanha; mesma configuração escolhida em 10/10 |
| Grade M1 g7 retreinada a partir do checkpoint de referência da campanha (W3) | AUROCs de validação das 4 configurações idênticas às do manifesto (10/10) e AUROC de teste do M1 selecionado idêntica à `aat7_cleartext` da campanha (10/10) |

Por isso W3 parte do checkpoint de referência da campanha (reprodução exata), e W2 mede o efeito do pré-processamento
como **isolado − original, ambos retreinados no laptop**, para que a diferença de plataforma (≤ 5e-5) não se misture
ao efeito.

**Achado da conferência (vale para W2 e W3):** a penalidade de domínio nunca atuou. Em todas as 80 execuções com
λ = 1e-2 (W2: 2 braços × 2 inicializações × 10 sementes; W3: M1 e ReLU × 2 inicializações × 10 sementes) o resultado é
idêntico bit a bit ao de λ = 0 (mesma AUROC de validação e de teste, épocas e pré-ativação máxima), o que indica que o
termo de penalidade foi nulo em todos os lotes: nenhuma pré-ativação saiu de [−5, 5] durante o treino. A grade de 4 configurações do M1 equivale, na prática, a 2 redes distintas (scratch e finetune), e "todos os
vencedores com λ = 0" é efeito do desempate pela ordem da grade.

## W2: pré-processamento ajustado só no treino interno

Por semente: regra de ausência (> 40%), mediana, IterativeImputer e padronização/clip ajustados **só no treino interno**
(os 90% do treino externo que sobram após separar a validação daquela semente; 8.640 pacientes) e aplicados à validação
(960) e ao teste (2.400) sem reajuste. Retreinados: ReLU de referência (`train_one_run`, mesmos hiperparâmetros), troca
pós-treino g7 e M1 g7 (mesma grade e regra de seleção de `run_m1`). As linhas de validação são as mesmas da campanha
(asserção no script).

**Lista de colunas de alta ausência:** não muda em nenhuma semente. As mesmas 13 colunas passam de 40% de ausência na
coorte inteira, no treino externo e no treino interno de cada uma das 10 sementes.

AUROC média (DP entre sementes):

| Braço | ReLU | Troca g7 | M1 g7 |
|---|---|---|---|
| Campanha (cluster) | 0,8352 (0,0036) | 0,8251 (0,0023) | 0,8328 (0,0025) |
| Original, retreinado no laptop | 0,8352 (0,0036) | 0,8251 (0,0023) | 0,8328 (0,0025) |
| Isolado (ajuste só no treino interno) | 0,8362 (0,0025) | 0,8258 (0,0020) | 0,8316 (0,0025) |

Contrastes pareados por semente (n = 10):

| Contraste | Média | IC 95% (t pareado) | Permutação de sinais, p | +/− | Média sem 1 semente (faixa) |
|---|---|---|---|---|---|
| **Original (laptop):** M1 g7 − ReLU | −0,0024 | [−0,0065; +0,0016] | 0,215 | 2/8 | [−0,0038; −0,0013] |
| Original: troca g7 − ReLU | −0,0101 | [−0,0115; −0,0087] | 0,002 | 0/10 | [−0,0106; −0,0099] |
| Original: M1 g7 − troca g7 | +0,0077 | [+0,0047; +0,0106] | 0,004 | 9/1 | [+0,0069; +0,0086] |
| **Isolado:** M1 g7 − ReLU | −0,0046 | [−0,0076; −0,0017] | 0,004 | 1/9 | [−0,0052; −0,0037] |
| Isolado: troca g7 − ReLU | −0,0105 | [−0,0112; −0,0097] | 0,002 | 0/10 | [−0,0106; −0,0103] |
| Isolado: M1 g7 − troca g7 | +0,0058 | [+0,0033; +0,0084] | 0,006 | 9/1 | [+0,0053; +0,0066] |
| Isolado − original: AUROC ReLU | +0,0010 | [−0,0008; +0,0028] | 0,229 | 5/5 | [+0,0002; +0,0012] |
| Isolado − original: AUROC troca g7 | +0,0006 | [−0,0004; +0,0017] | 0,287 | 7/3 | [+0,0003; +0,0008] |
| Isolado − original: AUROC M1 g7 | −0,0012 | [−0,0038; +0,0014] | 0,324 | 6/4 | [−0,0014; −0,0000] |
| Isolado − original: Δ(M1 g7 − ReLU) | −0,0022 | [−0,0066; +0,0022] | 0,090 | 4/6 | [−0,0025; −0,0003] |
| Isolado − original: Δ(troca g7 − ReLU) | −0,0004 | [−0,0017; +0,0010] | 0,625 | 4/6 | [−0,0006; +0,0002] |
| Isolado − original: Δ(M1 g7 − troca g7) | −0,0018 | [−0,0050; +0,0014] | 0,133 | 3/7 | [−0,0021; −0,0005] |

Os contrastes dentro da campanha (cluster) e "isolado − campanha" têm as mesmas médias e ICs da tabela até a 4ª casa
(o p da permutação muda na 3ª casa em alguns; ver `sensibilidade_preproc.csv`); "original (laptop) − campanha" é
≤ 5e-5 em todos.

**Leitura (exploratória):**
1. O ajuste isolado do pré-processamento **não muda a AUROC de nenhum método de forma detectável** (diferenças de
   +0,0010, +0,0006 e −0,0012, ICs com zero), e a lista de colunas de alta ausência é a mesma. A preocupação de W2 com
   vazamento pela validação não se confirma em magnitude.
2. **O ganho do M1 sobre a troca pós-treino se mantém** com o pré-processamento isolado: +0,0058 [+0,0033; +0,0084],
   9 de 10 sementes positivas (era +0,0077). A perda da troca pós-treino também se mantém (−0,0105).
3. **O contraste M1 g7 − ReLU fica mais desfavorável:** −0,0046 [−0,0076; −0,0017], p = 0,004, 9 de 10 negativas; no
   braço isolado o IC exclui zero e a média passa da margem de −0,003 usada no H3. A mudança em relação ao original
   (−0,0022, IC [−0,0066; +0,0022]) não é significativa e vem quase toda de uma semente: na semente 44 (réplica 002), a
   ReLU de referência sobe de 0,8282 para 0,8361 e a seleção do M1 troca de finetune para scratch por 1e-4 de AUROC de
   validação (0,8372 × 0,8371), com AUROC de teste 0,8379 → 0,8262. Sem a semente 44, isolado − original em Δ(M1 − ReLU)
   é −0,0003.
4. **Observação pós hoc (não altera o H3):** a mesma semente 44 é a única com M1 claramente acima da ReLU na campanha
   (+0,0097). Retirando uma semente de cada vez, a média de M1 g7 − ReLU da campanha varia de −0,0038 (sem a semente 44)
   a −0,0013. A estimativa do H3 é, portanto, sensível a uma réplica; isso reforça a leitura já registrada de que a não
   inferioridade na margem −0,003 não foi demonstrada.

## W3: orçamento de treino e seleção (pré-processamento original)

Por semente, a partir da ReLU de referência da campanha (checkpoint gravado):

- **ReLU com o mesmo orçamento do M1:** a mesma grade (scratch/finetune × λ ∈ {0; 1e-2}), o mesmo laço de treino
  (`run_m1.train_aat`, sem alteração, com a classe da rede e o passe em claro trocados por versões ReLU), a mesma regra
  de seleção na validação. "finetune" continua a partir da referência com `TRAIN_SETTINGS["finetune"]` (lr 1e-4, até 40
  épocas); "scratch" é uma segunda ReLU treinada da semente com `TRAIN_SETTINGS["scratch"]` (lr 5e-4, até 60 épocas).
  Orçamento: referência + 4 configurações, como o M1. A preferência por "dentro do domínio" da regra não mudou nenhuma
  escolha da ReLU (10/10).
- **Ablação do M1 g7 por inicialização:** só scratch e só finetune, cada um com λ escolhido na validação.

AUROC média (DP): ReLU referência 0,8352 (0,0036); ReLU com orçamento 0,8352 (0,0037); ReLU scratch 0,8352 (0,0036);
ReLU finetune 0,8356 (0,0039); troca g7 0,8251 (0,0023); M1 g7 selecionado 0,8328 (0,0025); M1 g7 scratch 0,8327
(0,0027); M1 g7 finetune 0,8331 (0,0025).

| Contraste (AUROC, pareado por semente) | Média | IC 95% (t pareado) | Permutação de sinais, p | +/− | Média sem 1 semente (faixa) |
|---|---|---|---|---|---|
| (a) ReLU com orçamento − ReLU referência | −0,0001 | [−0,0005; +0,0004] | 0,906 | 2/4 | [−0,0002; +0,0000] |
| (a) ReLU scratch − ReLU referência | +0,00000 | [−0,00001; +0,00001] | 0,875 | 2/2 | [−0,0000; +0,0000] |
| (a) ReLU finetune − ReLU referência | +0,0004 | [−0,0005; +0,0012] | 0,332 | 6/4 | [+0,0002; +0,0005] |
| M1 g7 selecionado − ReLU referência | −0,0024 | [−0,0065; +0,0016] | 0,213 | 2/8 | [−0,0038; −0,0013] |
| **M1 g7 selecionado − ReLU com orçamento** | **−0,0024** | **[−0,0065; +0,0018]** | **0,244** | 2/8 | [−0,0038; −0,0012] |
| M1 g7 scratch − ReLU scratch (mesma inicialização e orçamento) | −0,0025 | [−0,0038; −0,0012] | 0,006 | 1/9 | [−0,0028; −0,0022] |
| M1 g7 finetune − ReLU finetune (mesma inicialização e orçamento) | −0,0025 | [−0,0067; +0,0017] | 0,225 | 1/9 | [−0,0039; −0,0013] |
| (b) M1 g7 scratch − M1 g7 finetune | −0,0004 | [−0,0040; +0,0032] | 0,689 | 4/6 | [−0,0014; +0,0009] |
| (b) M1 g7 selecionado − M1 g7 scratch | +0,0001 | [−0,0035; +0,0036] | 1,000 | 1/2 | [−0,0012; +0,0011] |
| (b) M1 g7 selecionado − M1 g7 finetune | −0,0003 | [−0,0008; +0,0002] | 0,234 | 2/5 | [−0,0005; −0,0002] |
| Referência: M1 g7 selecionado − troca g7 (recuperação) | +0,0077 | [+0,0047; +0,0106] | 0,004 | 9/1 | [+0,0069; +0,0086] |

(+/− conta as sementes com diferença positiva/negativa; o restante é empate exato, por exemplo quando as duas seleções
escolhem a mesma rede.)

**Leitura (exploratória):**
1. **Treinar mais/selecionar entre mais não melhora a ReLU:** com o mesmo orçamento do M1, a ReLU fica onde estava
   (−0,0001; finetune isolado +0,0004, IC com zero). O "segundo scratch" reproduz a referência quase exatamente.
2. **Selecionar entre inicializações não acrescenta nada ao M1:** M1 só scratch, só finetune e selecionado diferem em
   menos de 0,0005 em média, ICs com zero. Na semente 44 a escolha entre scratch e finetune muda o teste em 0,0117, o
   que é variação de seleção, não ganho sistemático.
3. Portanto, **a recuperação do M1 sobre a troca pós-treino (+0,0077) não vem do orçamento extra de treino ou de
   seleção**: o mesmo orçamento dado à ReLU não produz ganho. Ela vem de treinar os pesos com o polinômio que o circuito
   calcula, o que corrige a perda da troca pós-treino. O desenho não separa "treinar com o polinômio" de "mais épocas
   sobre a rede trocada", mas o controle ReLU mostra que as épocas extras sozinhas não rendem AUROC.
4. **Comparado com uma ReLU de mesmo orçamento, o M1 continua abaixo:** −0,0024 (selecionado), e −0,0025 com
   inicialização scratch pareada (IC [−0,0038; −0,0012], 9/10 negativas). O M1 recupera parte da perda da troca, mas o
   polinômio de grau 7 custa cerca de 0,002–0,003 de AUROC frente à ReLU treinada da mesma forma.
5. A penalidade de domínio não atuou em nenhuma execução (ver conferência), então nada aqui sustenta efeito causal de λ.

## Limitações

- Pós-revisão e exploratório; multiplicidade não corrigida; a campanha preservada continua sendo a fonte do H3.
- W2 retreina no laptop: a plataforma muda as redes em ≤ 5e-5 de AUROC, muito abaixo dos efeitos discutidos.
- As 10 sementes compartilham coorte e teste; nada aqui cobre outra coorte (validação externa é outro trabalho).
- O controle ReLU usa a grade e as configurações do M1 (`[SUPOSIÇÃO]` em `run_m1.py`); não é uma busca ampla de
  hiperparâmetros da ReLU.
