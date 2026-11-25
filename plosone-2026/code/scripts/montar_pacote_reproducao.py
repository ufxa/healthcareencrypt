"""W1 (revisão 06): monta o pacote público de reprodução do artigo JBHI, sem dados de infraestrutura.

    PACOTE_DESTINO=<pasta vazia> CLUSTER_RAW=<data/results/cluster_raw> python3 scripts/montar_pacote_reproducao.py

Copia código, resumos versionados, predições e redes treinadas das campanhas (cluster_raw, fora do git)
e a coorte derivada do PhysioNet 2012 (ODC-By). Remove nomes de nós/hosts, usuários e caminhos de
home de todo arquivo de texto, não copia logs de job e grava CHECKSUMS.sha256. Não publica nada:
o envio ao GitHub é feito à parte, com autorização do humano.
"""
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEST = Path(os.environ["PACOTE_DESTINO"])
RAW = Path(os.environ.get("CLUSTER_RAW", REPO / "data/results/cluster_raw"))

REDACT_KEYS = {"hostname", "node", "machine_id", "nodelist", "login", "user", "username"}
PATTERNS = [
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "<HOME>"),
    (re.compile(r"\bapollo0\d\b"), "[redacted]"),
    (re.compile(r"[redacted][\w-]*"), "[redacted]"),
    (re.compile(r"allan\.costa(?!@)"), "[redacted]"),
    (re.compile(r"tp\.cenapad\.ufc\.br"), "[redacted]"),
]
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".py", ".sh", ".sbatch", ".txt", ".tex", ".yaml", ".yml", ""}
SKIP_NAMES = re.compile(r"^hemed_.*\.(out|err)$|\.log$|__pycache__|\.pyc$")


def scrub_text(text):
    for pattern, repl in PATTERNS:
        text = pattern.sub(repl, text)
    return text


def scrub_json(obj):
    if isinstance(obj, dict):
        return {k: ("[redacted]" if k.lower() in REDACT_KEYS and isinstance(v, str) else scrub_json(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_json(x) for x in obj]
    if isinstance(obj, str):
        return scrub_text(obj)
    return obj


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":
        dst.write_text(json.dumps(scrub_json(json.loads(src.read_text())), indent=1) + "\n")
    elif src.suffix in TEXT_SUFFIXES:
        try:
            dst.write_text(scrub_text(src.read_text()))
        except UnicodeDecodeError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def copy_tree(src, dst):
    for path in sorted(Path(src).rglob("*")):
        if path.is_file() and not SKIP_NAMES.search(path.name) and "__pycache__" not in path.parts:
            copy_file(path, dst / path.relative_to(src))


def main():
    if DEST.exists() and any(DEST.iterdir()):
        sys.exit(f"{DEST} não está vazia")
    DEST.mkdir(parents=True, exist_ok=True)
    for name in ("src", "scripts", "slurm", "tests"):
        copy_tree(REPO / name, DEST / "code" / name)
    for name in ("requirements.txt", "requirements-hpc.txt", "LICENSE"):
        copy_file(REPO / name, DEST / "code" / name)
    for name in ("m1_jbhi", "m2_externa", "m2_icu_tipo", "m2_apollo"):
        copy_tree(REPO / "data/results" / name, DEST / "results" / name)
    copy_tree(REPO / "data/results/resultados_finais/avaliacao_clinica_physionet2012",
              DEST / "results" / "clinical_physionet2012_2026-11-17")
    copy_tree(REPO / "paper/tables", DEST / "paper" / "tables")
    copy_tree(REPO / "paper/figures", DEST / "paper" / "figures")
    copy_file(REPO / "paper/numeros.csv", DEST / "paper" / "numeros.csv")
    copy_file(REPO / "paper/numeros.tex", DEST / "paper" / "numeros.tex")
    # Raw campaign artifacts: predictions, metrics, sanitized manifests, latency, checkpoints, audit chains.
    copy_tree(RAW / "jbhi_m1_2026-11" / "runs_m1", DEST / "raw" / "m1_campaign" / "runs")
    for manifest in sorted((RAW / "jbhi_m1_2026-11" / "m1_state").glob("*/manifest.json")):
        copy_file(manifest, DEST / "raw" / "m1_campaign" / "selection" / manifest.parent.name / "manifest.json")
    copy_tree(RAW / "jbhi_m1_2026-11" / "extras", DEST / "raw" / "m1_campaign" / "extras")
    copy_tree(RAW / "physionet2012_2026-11-17" / "runs", DEST / "raw" / "physionet2012_campaign_2026-11-17" / "runs")
    copy_tree(RAW / "m2_2026-11-25", DEST / "raw" / "m2_apollo_2026-11-25")
    # Derived development cohort (PhysioNet 2012, ODC-By v1.0) and provenance.
    for name in ("physionet2012.csv", "physionet2012_build.json", "physionet2012_record_ids.csv",
                 "eicu_demo_build.json", "eicu_demo_min24h_build.json"):
        copy_file(REPO / "data/processed" / name, DEST / "cohorts" / name)
    copy_file(REPO / "docs/artigo/repro_README.md", DEST / "README.md")
    sums = []
    for path in sorted(DEST.rglob("*")):
        if path.is_file():
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(DEST)}")
    (DEST / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n")
    leftovers = []
    for path in DEST.rglob("*"):
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            text = path.read_text(errors="ignore")
            if any(p.search(text) for p, _ in PATTERNS):
                leftovers.append(str(path.relative_to(DEST)))
    print(f"{len(sums)} arquivos; resíduos de infraestrutura: {leftovers or 'nenhum'}")


if __name__ == "__main__":
    main()
