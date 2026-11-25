# Running Article 14 (HE-MedInfer) on CENAPAD-UFC (Apollo, partition `cpuq`)

## Rules these scripts follow

Sources: [CENAPAD-UFC policies](https://cenapad.ufc.br/quem-somos/politicas/),
[Apollo user guide](https://cenapad.ufc.br/ambiente-do-usuario/), and guidance
from CENAPAD-UFC support.

| Rule | How it is applied |
|---|---|
| Remote access only from research-institution IPs | Connect (`tsh`) only from your institution's network |
| Stay within the registered project's declared objectives (rule 4) | `submit_*.sh` ask for confirmation and refuse otherwise |
| Only users who signed the Termo de Responsabilidade use the cluster | Same confirmation prompt |
| The apollo headnode runs simple commands only; processing goes through Slurm | Environment install, unit tests and every experiment run as jobs; the headnode only runs `sbatch`, `squeue`, `ls`, `grep` |
| Request only what the job uses; always set `--time`; `--exclusive` sparingly (support) | Campaign `--mem`/`--time` come from the pilot; `--exclusive` is opt-in |
| Publications must mention CENAPAD-UFC support (rule 6) | Add to the paper's Acknowledgment in the final (non-anonymized) version |

Kept as good practice: CPU efficiency >= 50% (the campaign refuses otherwise).

## Resource locks (added after the 2026-10-21 incident)

Apollo does not confine jobs: a process sees the whole node whatever it
requested. On 2026-10-21 a 16-CPU job ran ~106 processes on a shared node. The
following locks make that impossible:

| Layer | Lock | If it fails |
|---|---|---|
| OS (`_resource_lock.sh`, every job) | Job and all children pinned with `taskset` to exactly `--cpus-per-task` CPUs, verified with `nproc` | Job exits (code 90) before any work |
| OS (`_resource_lock.sh`) | `--cpus-per-task` and `--mem` must be set | Job exits (code 90) |
| Scripts | HE worker count forced to the allocated CPU count | — |
| Python (`run_replications.py`) | Refuses to start inside Slurm if it can use more CPUs than allocated | Job exits immediately |
| Python | Refuses more workers than allocated CPUs | Job exits immediately |
| Python (`MemoryGuard`) | Sums memory (PSS) of all job processes every 2 s; stops the job at 90% of `--mem` | Job stops itself |
| Submission (`_rules.sh`) | No new submission while Article 14 jobs are queued or running | Script refuses |

## 0. Bundle and copy (from your machine, on an institutional network)

```bash
bash slurm/make_bundle.sh
tsh login --proxy=<proxy-teleport>
tsh scp dist/hemed_apollo.tar.gz <usuario>@<headnode>:~/
```

Then on apollo (`tsh ssh <usuario>@<headnode>`), unpacking is a simple command:

```bash
mkdir -p ~/artigo14 && tar -xzf ~/hemed_apollo.tar.gz -C ~/artigo14 && cd ~/artigo14
```

## 1. Preflight (read-only, simple commands)

```bash
bash slurm/preflight.sh
```

Checks the cpuq partition, SMT (threads per core), the Python module, the
project files and disk. Submit nothing until it prints `PREFLIGHT OK`. If it
reports SMT ON, have the scripts adjusted before the pilot.

## 2. Setup + check + sizing (one command)

```bash
bash slurm/submit_check.sh
```

Chains three jobs, each only if the previous succeeded:
`setup_env.sbatch` (2 CPUs, 8 GB, 45 min: builds `.venv`, skipped if it
exists), `smoke.sbatch` (1 CPU, 4 GB, 30 min: unit tests + environment check),
`pilot.sbatch` (16 CPUs, 96 GB, 2h: full n=2^15 network on one batch).
None of them produces evidence. If the setup job reports no PyPI access from
the compute nodes, request the installation from CENAPAD-UFC support.

## 3. Campaign

```bash
bash slurm/submit_campaign.sh
```

Reads the pilot's memory peak, CPU efficiency, wall time and worker count,
refuses if memory > 85% or efficiency < 50%, and submits 10 replicas (2 at a
time) with `--mem` = peak x 1.25 and `--time` = pilot estimate x 1.5, plus the
aggregation job.

For the final latency numbers only: `EXCLUSIVE=1 bash slurm/submit_campaign.sh`.

If a replica fails, run the same command again: finished replicas are skipped
and interrupted ones never leave partial data in `runs/`.

## 4. Follow-up

```bash
bash slurm/status.sh
```

## 5. Bring back

`runs/`, `results_table.csv`, and the `hemed_*.out/.err` logs.

## 6. Logistic-regression baseline under CKKS (separate job)

Encrypted logistic regression (`src/he_logreg.py`): one weighted sum per batch,
`n = 2^13`, chain 60+40+60 (160 of ~218 bits), scale `2^40`, full test set,
10 timing repetitions, with encrypt / evaluate / decrypt timed separately.
Needs only `data/cohort.csv` and the `.venv` from step 2 (no campaign
checkpoint). Copy an updated bundle first (step 0), then:

```bash
bash slurm/submit_logreg.sh
```

Requests 1 CPU, 2 GB and 1 h (a local run took ~1 min and 408 MiB; the
margin covers module loading, which has stalled for >15 min before, and an
unmeasured node, since the time limit cannot be raised after submission). Same CENAPAD-UFC gate as
the campaign. Bring back `logreg_he/` and `hemed_logreg_*.out/.err`.

## 7. Real-data campaign: PhysioNet/CinC Challenge 2012

Same pipeline on 12,000 real ICU stays
([PhysioNet 2012](https://physionet.org/content/challenge-2012/1.0.0/), Open
Access, ODC-By 1.0; in-hospital death, 14.2% prevalence). The cohort is built
locally by `scripts/build_physionet2012_cohort.py` with exactly 48 features, so
the CKKS circuit is unchanged. The test split has 2,400 records = 5 batches
(the synthetic cohort had 9), so each replica takes roughly half as long.

It runs in its **own directory** so its `runs/` never mixes with the synthetic
campaign, and it **reuses the existing `.venv`** (compute nodes have no internet).

From your machine, on an institutional network:

```bash
bash slurm/make_bundle.sh physionet2012
tsh login --proxy=<proxy-teleport>
tsh scp dist/hemed_apollo_physionet2012.tar.gz <usuario>@<headnode>:~/
```

On apollo (simple commands only):

```bash
mkdir -p ~/artigo14_physionet && tar -xzf ~/hemed_apollo_physionet2012.tar.gz -C ~/artigo14_physionet
cd ~/artigo14_physionet && ln -s ~/artigo14/.venv .venv
bash slurm/preflight.sh          # must print "input cohort: data/physionet2012.csv" and PREFLIGHT OK
bash slurm/submit_check.sh       # smoke -> pilot (setup is skipped: .venv exists)
bash slurm/submit_campaign.sh    # after the pilot: 10 replicas + aggregation
```

`data/ACTIVE_DATA` (written by the bundle) selects the cohort; every manifest
records `dataset.data_path` and `dataset.data_sha256`
(expected `eac2417a…9838` for `data/physionet2012.csv`). Bring back `runs/`,
`results_table.csv` and the `hemed_*.out/.err` logs, into
`cluster_results/apollo_physionet2012/`.
