# Avaliação clínica em dados reais — PhysioNet/CinC Challenge 2012

Mesma análise de `../avaliacao_clinica/` (calibração, curva de decisão, pontos
de operação), agora sobre a **campanha com pacientes reais** e com uma
comparação adicional com os escores de gravidade **SAPS-I e SOFA**.

Regerar (da raiz do repositório, ~4 min):

```bash
python scripts/clinical_utility.py --physionet2012
```

## 1. Dados e procedência

| Item | Valor |
|---|---|
| Base | [PhysioNet/CinC Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/), Open Access, ODC-By 1.0; 12.000 internações adultas em UTI (MIMIC-II, Boston), primeiras 48 h |
| Desfecho | óbito hospitalar, 1.707 óbitos (14,2%) |
| Coorte | `data/physionet2012.csv`, 48 variáveis, SHA-256 `eac2417a…9838` (gerada por `scripts/build_physionet2012_cohort.py`) |
| Campanha | 10 réplicas (seeds 42–51) × plaintext, HE grau 7, HE grau 3, CENAPAD-UFC Apollo, 17/11/2026; todas com exit 0 |
| Resultados brutos | `cluster_results/apollo_physionet2012/` (pacote SHA-256 `a5b250fa…`, conferido) |
| Teste | 2.400 pacientes (5 lotes CKKS) |

### Verificações (`tabelas/verificacoes_*`)

| Verificação | Resultado |
|---|---|
| Checkpoint reproduz as predições plaintext | diferença máxima 5×10⁻¹¹ |
| Probabilidade HE vs. mesma rede polinomial em claro | diferença máxima 2,0×10⁻⁵ |
| AUROC da rede polinomial recalculada vs. gravada | idêntica |
| Rótulos de todas as execuções = coorte | sim |

## 2. Calibração (`tabelas/calibracao_resumo.csv`, `figuras/fig8_calibration`)

| Modelo | Versão | Brier | ECE | Slope | Obs/Esp |
|---|---|---|---|---|---|
| Plaintext | como treinado | 0,175 | 0,223 | 0,86 | 0,39 |
| HE grau 7 | como treinado | 0,159 | 0,226 | 1,26 | 0,39 |
| HE grau 3 | como treinado | 0,161 | 0,227 | 1,37 | 0,40 |
| Plaintext | recalibrado | 0,096 | 0,016 | 0,99 [0,93; 1,05] | 0,98 |
| HE grau 7 | recalibrado | 0,098 | 0,012 | 0,99 [0,93; 1,04] | 0,97 |
| HE grau 3 | recalibrado | 0,100 | 0,014 | 0,99 [0,93; 1,04] | 0,96 |

Como treinados, os três superestimam o risco em cerca de 2,5 vezes. A
recalibração ajustada na validação (dois números, aplicados pelo hospital
depois de decriptar) deixa os três bem calibrados, com o HE tão calibrado
quanto o plaintext.

## 3. Curva de decisão (`tabelas/net_benefit_*`, `figuras/fig7_decision_curve`)

Benefício líquido (recalibrado), média das 10 réplicas:

| Limiar de risco | Plaintext | HE grau 7 | HE grau 3 | Tratar todos | HE7 − plaintext [IC 95%] |
|---|---|---|---|---|---|
| 5% | 0,110 | 0,110 | 0,109 | 0,097 | −0,0006 [−0,0020; 0,0007] |
| 10% | 0,087 | 0,085 | 0,084 | 0,047 | −0,0021 [−0,0033; −0,0009] |
| 15% | 0,069 | 0,066 | 0,065 | −0,009 | −0,0023 [−0,0035; −0,0011] |
| 20% | 0,055 | 0,053 | 0,051 | −0,072 | −0,0022 [−0,0037; −0,0008] |
| 30% | 0,035 | 0,031 | 0,029 | −0,226 | −0,0039 [−0,0056; −0,0021] |

- Os três modelos superam "tratar todos" e "tratar ninguém".
- **Em dados reais o HE perde um pouco de benefício líquido**: cerca de 2 a 4
  pacientes corretamente identificados a cada 1.000, com IC que exclui zero a
  partir de 10%. A perda vem da aproximação polinomial (o CKKS em si não muda
  nada) e é maior no grau 3, coerente com a AUROC.
- Na coorte sintética essa perda não aparecia.

## 4. Pontos de operação (`tabelas/pontos_de_operacao_*`)

Recalibrado, média das 10 réplicas:

| Regra | Modelo | Sens. | Espec. | VPP | VPN | Alertas/100 |
|---|---|---|---|---|---|---|
| risco ≥ 10% | Plaintext | 85,3% | 64,1% | 28,3% | 96,4% | 42,9 |
| | HE grau 7 | 85,8% | 61,3% | 26,8% | 96,3% | 45,4 |
| risco ≥ 20% | Plaintext | 70,1% | 79,3% | 35,9% | 94,1% | 27,8 |
| | HE grau 7 | 65,5% | 81,3% | 36,7% | 93,4% | 25,4 |
| sens. ≥ 90% (validação) | Plaintext | 89,4% | 57,6% | 26,0% | 97,1% | 49,1 |
| | HE grau 7 | 89,6% | 55,3% | 25,0% | 97,0% | 51,1 |
| espec. ≥ 90% (validação) | Plaintext | 50,6% | 90,2% | 46,1% | 91,7% | 15,6 |
| | HE grau 7 | 49,8% | 89,3% | 43,7% | 91,5% | 16,2 |

Diferenças pareadas HE grau 7 − plaintext:
- **Risco ≥ 10%:** mesma sensibilidade (+0,4 p.p., IC inclui zero); especificidade
  −2,9 p.p. [−3,6; −2,1], ou seja, cerca de 2,5 alertas a mais por 100 pacientes.
- **Sensibilidade-alvo de 90% (validação):** sensibilidade igual; especificidade
  −2,3 p.p., com IC que inclui zero.
- **Riscos fixos de 20–30%:** o HE marca menos pacientes (sensibilidade −4,6 e
  −7,8 p.p.; especificidade +2,0 p.p.), porque a distribuição dos riscos
  recalibrados muda na cauda alta.

## 5. Comparação com SAPS-I e SOFA (`tabelas/comparacao_escores_*`, `figuras/fig9_*`)

Avaliada nos **2.268 pacientes do teste com os dois escores registrados**
(132 excluídos por escore ausente). Cada escore vira risco por uma regressão
logística ajustada **só no treino**.

| Modelo | AUROC [IC 95%] | Brier | Benef. líq. 10% | Sens. 10% | Espec. 10% | Alertas/100 (10%) |
|---|---|---|---|---|---|---|
| Plaintext | 0,836 [0,834; 0,839]ᵃ | 0,097 | 0,091 | 85,5% | 64,4% | 42,9 |
| **HE grau 7** | **0,826 [0,824; 0,827]ᵃ** | 0,100 | 0,088 | 85,9% | 61,4% | 45,5 |
| HE grau 3 | 0,818 [0,816; 0,819]ᵃ | 0,102 | 0,087 | 85,5% | 60,6% | 46,1 |
| SAPS-I | 0,636 [0,604; 0,669]ᵇ | 0,120 | 0,057 | 81,5% | 35,2% | 67,2 |
| SOFA | 0,636 [0,605; 0,666]ᵇ | 0,119 | 0,060 | 84,2% | 34,2% | 68,5 |

ᵃ variação entre as 10 réplicas; ᵇ 2.000 reamostragens bootstrap dos pacientes.

Bootstrap pareado (mesmos pacientes; `comparacao_escores_auroc_bootstrap.csv`):
- HE grau 7 − SAPS-I: **+0,190 [0,160; 0,220]**; HE grau 7 − SOFA: +0,189 [0,160; 0,220].
  Nenhuma das 2.000 reamostragens favoreceu o escore.
- Plaintext − SAPS-I: +0,201 [0,169; 0,232].

Leitura: com o mesmo limiar de 10%, o modelo criptografado capta tantos óbitos
quanto o SAPS-I e o SOFA, com **cerca de 22 alertas a menos por 100 pacientes**
e benefício líquido maior em toda a faixa (Fig. 9).

Os valores do SAPS-I e do SOFA não dependem do nosso pipeline: calculados
direto do arquivo oficial de desfechos em todas as internações, dão AUROC de
0,65–0,67 (SAPS-I) e 0,62–0,65 (SOFA) nos três conjuntos do desafio.

## 6. Cenário de uso

Escore diário de risco para todos os pacientes de uma UTI, para priorizar
revisão clínica. Uma UTI de 50 leitos cabe em um lote CKKS (512 vagas), ou
seja, cerca de 4,7 min por rodada diária (283 s medidos por lote). Compatível
com uso em lote, não com alerta em tempo real.

## 7. Limites (manter no texto)

1. **Uma base, retrospectiva, de um único centro** (MIMIC-II, Boston). Não é
   estudo prospectivo nem validação externa multicêntrica.
2. **A comparação com SAPS-I e SOFA não é entre modelos equivalentes.** Os
   escores usam as primeiras 24 h e entram como uma única variável; o MLP usa
   48 variáveis das primeiras 48 h. A comparação mostra a distância em relação
   aos escores que já existem nos dados, não que o MLP supera modelos de
   mortalidade completos (por exemplo, SAPS-II ou APACHE recalibrados).
3. Recalibração e limiares vêm de um split de validação da mesma base; em outro
   hospital teriam de ser refeitos localmente.
4. Os IC dos modelos refletem a variação entre os 10 treinos com o mesmo
   conjunto de teste; os IC dos escores refletem a amostragem do teste.
5. Os limiares de 10%, 20% e 30% são ilustrativos.
6. 13 das 48 variáveis têm mais de 40% de ausência e foram imputadas pela
   mediana do treino (regra do pipeline); indicadores de ausência poderiam
   melhorar o modelo, mas não foram testados.

## 8. Arquivos

| Arquivo | Conteúdo |
|---|---|
| `tabelas/calibracao_*`, `net_benefit_*`, `pontos_de_operacao_*` | Mesmas tabelas da análise sintética |
| `tabelas/comparacao_escores_clinicos.csv` | Modelos × SAPS-I/SOFA nos mesmos 2.268 pacientes |
| `tabelas/comparacao_escores_auroc_bootstrap.csv` | Diferença de AUROC com bootstrap pareado |
| `tabelas/escores_modelo_logistico.json` | Ajuste logístico dos escores (treino) e contagem de pacientes |
| `figuras/fig7_decision_curve`, `fig8_calibration` | Curva de decisão e calibração (PDF e PNG) |
| `figuras/fig9_decision_curve_vs_scores` | Curva de decisão: modelos × SAPS-I × SOFA |
| `dados_dos_graficos/` | Dados exatos das figuras |
