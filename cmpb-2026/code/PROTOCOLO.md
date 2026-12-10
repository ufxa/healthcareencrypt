# Protocolo dos experimentos locais para a CMPB (etapa 03b, Pacote A)

Escrito e comitado **antes** de qualquer execução (2026-12-09). Tudo aqui é **post hoc e exploratório**. A única
análise confirmatória do artigo continua sendo a H3, pré-especificada antes da campanha M1 e já reportada. Nada aqui
substitui ou reabre a H3.

## Regras comuns
- Dados (só leitura) vêm do repositório "Artigo 14 - JBHI" (variável `A14_ROOT`; padrão: pasta irmã):
  `data/processed/physionet2012.csv` (12.000 estadas) e `data/processed/eicu_demo.csv` (783 estadas, coorte ≥ 48 h).
  O código daquele repositório é importado só para leitura (`src/`, `scripts/sensibilidade_preproc.py`,
  `scripts/clinical_utility.py`). Nada é escrito lá.
- Tudo em texto claro, nesta máquina (8 núcleos, sem GPU). Justificativa: na campanha M1, o CKKS reproduziu a função em
  claro de cada circuito até 2,5×10⁻⁵ em probabilidade. **As variantes novas de aproximação (E4) não foram executadas
  em CKKS**; o texto deve dizer isso.
- Arquitetura, hiperparâmetros, grade e regra de seleção do M1 iguais aos da campanha (`src/experiments/run_m1.py`). A
  seleção usa só o subconjunto de validação de cada semente; **o teste nunca escolhe nada**.
- Braços de pré-processamento: **original** (o da campanha: regra de >40% de ausência sobre todas as linhas; imputação e
  padronização ajustadas no pool de treino) e **isolado** (as mesmas etapas ajustadas só no treino interno de cada
  semente e aplicadas sem reajuste à validação, ao teste e ao eICU), como em `scripts/sensibilidade_preproc.py`.
- Recalibração de Platt ajustada na validação de cada semente e método, transportada sem reajuste ao teste e ao eICU.
- Contrastes pareados por semente ou partição: média, IC 95% t e p exato por permutação de sinais. No eICU, IC por
  bootstrap estratificado de pacientes (2.000 reamostras, semente 20261209), com as predições de todas as sementes
  mantidas juntas, como na campanha.

## E1 — pipeline sem vazamento também no eICU (lacuna L6)
Partição externa da campanha (semente 42), sementes de treino 42–51, os dois braços. Métodos: ReLU, troca pós-treino
g7, M1 g7. No eICU: AUROC, O/E, calibração-no-geral e inclinação, NB a 10%. **Controle:** no braço original, as
AUROCs de teste devem reproduzir as já guardadas por `sensibilidade_preproc.py` (`por_semente/*.json`); qualquer
diferença é registrada.

## E2 — baseline forte em texto claro: gradient boosting (lacuna L1)
Mesmas partições, sementes e braços de E1. `HistGradientBoostingClassifier` (scikit-learn), em duas versões:
(a) **GBDT, mesmas entradas**: as matrizes pré-processadas do braço; (b) **GBDT nativo**: as 48 variáveis brutas, com
os ausentes tratados pelo próprio GBDT (sem imputação nem padronização, logo sem ajuste de pré-processamento).
Grade fixa de 8 configurações, escolhida na validação da semente: `learning_rate` ∈ {0,05; 0,1} × `max_leaf_nodes` ∈
{15; 31} × `max_iter` ∈ {200; 500}, com `min_samples_leaf`=20, `l2_regularization`=1,0, sem early stopping interno,
`random_state` = semente; treino só no treino interno (igual à ReLU). Métricas iguais às de E1, mais o contraste GBDT −
ReLU e GBDT − M1 g7.

## E3 — variância entre partições (lacuna L3)
**20 partições externas independentes**, sementes de partição 1000–1019, cada uma com semente de treino igual à
semente de partição. Braço **isolado** (sem vazamento). Métodos: ReLU, troca g7, M1 g7, GBDT nativo. Saídas: AUROC por
partição, contrastes M1 − ReLU, troca − ReLU, M1 − troca, GBDT − ReLU, com IC t sobre as 20 partições (agora a
variância inclui a da partição), e a comparação com a dispersão entre sementes de E1.

## E4 — aproximações alternativas da ativação e domínio (lacunas L2 e M3)
Partição 42, braço isolado, sementes 42–51, grau 7. Variantes:
1. Chebyshev por mínimos quadrados em [−5, 5] (a da campanha; referência);
2. Chebyshev em [−3, 3];
3. Chebyshev em [−8, 8];
4. **minimax** (erro máximo mínimo) em [−5, 5], por programação linear sobre a mesma grade de 4.001 pontos;
5. **coeficientes treináveis** (inicializados no Chebyshev de [−5, 5] e aprendidos junto com os pesos durante o M1).
Para cada uma: erro máximo e RMS da aproximação no domínio; AUROC da troca pós-treino e do M1 (mesma grade e regra de
seleção, com o domínio da variante na regra "dentro do domínio" e na penalidade λ); contrastes com a ReLU.

## E5 — recalibração local no eICU e fluxo da coorte (lacunas L4 e L12)
Com as probabilidades de E1 no eICU: recalibração local por validação cruzada estratificada de 10 dobras (Platt
reajustado em 9 dobras, aplicado na 10ª), e a variante só de intercepto. Métricas fora da dobra: O/E, calibração-no-geral,
inclinação, ECE, NB a 10%. Contagem por passo do fluxo de exclusão do eICU demo, refeita a partir dos dados brutos
sem alterar a coorte.

## Opcional (L12): AUROC por subgrupo
Sexo e faixa etária (< 65, ≥ 65) no teste do PhysioNet, com as probabilidades de E1. Exploratório; sem conclusão de
equidade.
