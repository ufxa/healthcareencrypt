# Reproducibility package — encrypted ICU mortality inference (PLOS ONE submission, 2026)

This folder accompanies the manuscript *"Encrypted inference for intensive care mortality prediction: the accuracy cost lies
in the activation approximation, not in the encryption"* (submitted to PLOS ONE). It lets readers re-derive every reported
number from the stored per-patient predictions, and re-run the experiments.

## Contents
| Folder | What it holds |
|---|---|
| `code/` | Source code (`src/`), analysis scripts (`scripts/`), Slurm job scripts (`slurm/`), tests, requirements |
| `cohorts/` | Derived PhysioNet/CinC Challenge 2012 cohort (`physionet2012.csv`, 12,000 stays, 48 features; ODC-By v1.0), record ids, build provenance (SHA-256); eICU-CRD Demo build provenance (the derived eICU table is not redistributed: rebuild it with `code/scripts/build_eicu_demo_cohort.py` from the open eICU-CRD Demo v2.0.1, ODbL) |
| `raw/m1_campaign/` | 10 replicas × 7 methods: per-patient test predictions, metrics, sanitized manifests, per-batch latency, trained checkpoints, hash-chained audit logs, per-seed selection records, P1/P2 baselines |
| `raw/physionet2012_campaign_2026-11-17/` | Earlier real-data campaign (post-training polynomial swap under CKKS) |
| `raw/m2_apollo_2026-11-25/` | Full-slot latency, eICU under CKKS, shallow x² baseline |
| `results/` | Summaries, robustness analyses, clinical evaluation, external validation, post-review analyses |
| `paper/` | Table and figure sources, and `numeros.csv` (every number in the paper → source file → evidence label) |
| `CHECKSUMS.sha256` | SHA-256 of every file (`sha256sum -c CHECKSUMS.sha256`) |

Infrastructure identifiers (host and node names, user names, home paths) were removed from all files.

## Quick check (no encryption library needed)
```bash
cd code
pip install numpy scipy scikit-learn pandas torch
python -m src.evaluation.summarize_m1 --runs-dir ../raw/m1_campaign/runs --extras-dir ../raw/m1_campaign/extras --out /tmp/m1_summary.json
```
This reproduces the pre-specified H3 contrast (encrypted approximation-aware degree-7 network minus plaintext ReLU:
−0.0024 [−0.0065, +0.0016], 10 seeds).

## Re-running the encrypted experiments
CKKS inference uses TenSEAL 0.3.18 (Microsoft SEAL); see `code/requirements-hpc.txt` and `code/slurm/README_JBHI.md`.
A full replica needs ~16 CPU cores and ~59 GB RAM for 1–1.5 h.

## Data sources and licenses
- PhysioNet/Computing in Cardiology Challenge 2012 (Silva et al., 2012), via PhysioNet; Open Data Commons Attribution License v1.0.
- eICU Collaborative Research Database Demo v2.0.1 (Johnson et al., 2021; Pollard et al., 2018), via PhysioNet; ODbL v1.0.
- Code: MIT License (see repository root).
