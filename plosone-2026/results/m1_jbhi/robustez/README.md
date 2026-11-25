# Análises de robustez do H3 e dos contrastes secundários (sugestão da auditoria 03)

Gerado por `python3 scripts/robustez_h3.py` (laptop, 2026-11-23; 2.000 reamostras, semente 20261123,
reamostragem de pacientes estratificada por desfecho). Entradas: `runs_m1/*/predictions.csv` (10 sementes,
mesmo teste fixo de 2.400 pacientes). Rótulo: **medido**. Só o H3 é confirmatório; o resto é exploratório.

| Contraste (AUROC) | Média | Permutação de sinais, p (vs 0) | Bootstrap pareado de pacientes, IC 95% | Bootstrap em dois níveis (sementes + pacientes), IC 95% |
|---|---|---|---|---|
| **H3: M1 g7 CKKS − ReLU** | **−0,0024** | **0,213** | **[−0,0055; +0,0007]** | **[−0,0071; +0,0025]** |
| M1 g7 − troca pós-treino g7 (recuperado) | +0,0077 | 0,004 | [+0,0032; +0,0126] | [+0,0025; +0,0138] |
| Troca pós-treino g7 − ReLU | −0,0101 | 0,002 | [−0,0160; −0,0041] | [−0,0162; −0,0038] |
| M1 g3 CKKS − ReLU | −0,0120 | 0,002 | [−0,0184; −0,0057] | [−0,0193; −0,0047] |
| M1 g3 − troca pós-treino g3 (recuperado) | +0,0057 | 0,008 | [+0,0015; +0,0101] | [+0,0008; +0,0118] |

(p = 0,002 é o menor valor possível com 10 diferenças todas do mesmo sinal: 2/2¹⁰.)

**H3 contra a margem −0,003** (H0: perda ≥ 0,003): permutação de sinais unilateral p = 0,36; fração das reamostras
abaixo de −0,003: 36% (pacientes) e 42% (dois níveis). Conclusão igual à do teste t: **não refutada e inconclusiva
quanto à não inferioridade**.

**O que é robusto:** em todos os métodos, o M1 recupera AUROC em relação à troca pós-treino (grau 7 e grau 3), e a
troca pós-treino perde AUROC; as conclusões não dependem do teste t.

## Regras de redação para o artigo (etapa 05)
1. **H3 é o único contraste confirmatório.** Reportar média, IC do teste t, permutação de sinais e os dois bootstraps;
   dizer "not significantly different from plaintext; non-inferiority at the −0.003 margin not demonstrated".
2. **Contrastes secundários e todos os limiares clínicos (benefício líquido, sensibilidade/especificidade) são
   exploratórios:** ICs nominais, sem correção de multiplicidade; dizer isso na legenda/texto.
3. **As 10 réplicas** compartilham a coorte e o conjunto de teste: medem variabilidade entre sementes de treino, não
   10 estudos independentes. O bootstrap de pacientes mede a incerteza do conjunto de teste para os modelos treinados;
   nenhum dos dois cobre outra coorte ou centro → limitação explícita (validação externa como trabalho futuro).
4. IC que inclui zero **não** prova equivalência clínica.
