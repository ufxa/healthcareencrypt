# Post hoc cleartext analyses — CMPB version (2026)

This folder accompanies the version of *"Encrypted inference for intensive care mortality prediction: the accuracy
cost lies in the activation approximation, not in the encryption"* submitted to *Computer Methods and Programs in
Biomedicine*. It holds the scripts and results of the post hoc analyses added in that version. The CKKS campaign,
the derived PhysioNet cohort and the per-patient predictions of the encrypted runs are in [`../plosone-2026/`](../plosone-2026/).

All analyses ran in cleartext on one workstation, after the design was fixed in `code/PROTOCOLO.md` (Portuguese).
They are exploratory.

| Script | Analysis | Output |
|---|---|---|
| `code/e1_e2_principal.py` | E1: leakage-free preprocessing (fitted within each seed's inner training split); E2: gradient boosting (same inputs, and raw features with native missing values) | `results/e1_e2/seed*.json` |
| `code/e3_particoes.py` | E3: 20 independent stratified partitions (seeds 1000–1019) | `results/e3/split*.json` |
| `code/e4_aproximacoes.py` | E4: degree-7 approximations of ReLU (Chebyshev on [−3,3], [−5,5], [−8,8]; minimax on [−5,5]; trainable coefficients), swap and approximation-aware training | `results/e4/seed*.json` |
| `code/e5_externa.py` | E5: eICU demo exclusion flow; transported vs local recalibration (Platt or intercept only, 10-fold, out-of-fold); patient bootstrap | `results/e5/e5_externa.json` |
| `code/analise.py` | aggregation | `results/resumo.json`, `results/RESUMO.md` (Portuguese) |
| `code/gerar_numeros_cmpb.py` | LaTeX macros of the manuscript, each with its source key | — |

## Re-running
The scripts import, unchanged, the code published in `../plosone-2026/code/` (TenSEAL is not needed; it is stubbed).

```bash
cd cmpb-2026/code
export A14_ROOT=../../plosone-2026/code
export PHYSIONET_CSV=../../plosone-2026/cohorts/physionet2012.csv
# eICU-CRD Demo v2.0.1 (ODbL), from PhysioNet; rebuild the derived table with
# ../../plosone-2026/code/scripts/build_eicu_demo_cohort.py
export EICU_CSV=/path/to/eicu_demo.csv
export EICU_PATIENT_CSV=/path/to/eicu-crd-demo/patient.csv.gz
pip install numpy scipy scikit-learn pandas torch
OMP_NUM_THREADS=4 python3 e1_e2_principal.py --threads 4
OMP_NUM_THREADS=4 python3 e3_particoes.py --threads 4
OMP_NUM_THREADS=4 python3 e4_aproximacoes.py --threads 4
python3 e5_externa.py
python3 analise.py
```
Each script skips seeds or partitions whose results already exist (delete `results/` to recompute). Library versions
are recorded in every JSON (`versions`). Per-patient probabilities (`*.npz`) are not distributed, because they include
predictions on the eICU demo; the scripts regenerate them.

## Data sources and licenses
- PhysioNet/Computing in Cardiology Challenge 2012, via PhysioNet; Open Data Commons Attribution License v1.0.
- eICU Collaborative Research Database Demo v2.0.1, via PhysioNet; ODbL v1.0 (not redistributed).
- Code: MIT License (see repository root).

`CHECKSUMS.sha256` lists the SHA-256 of every file in this folder.
