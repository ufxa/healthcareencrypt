#!/usr/bin/env python3
"""Etapa 04: regenera todas as tabelas e figuras na ordem certa.

    python3 scripts/gerar_tudo.py            # usa os caches versionados de dados brutos
    M1_RAW_DIR=... M1_PREVIOUS_DIR=... python3 scripts/gerar_tudo.py   # refaz também os caches a partir dos brutos

Depois: python3 scripts/conferir_tabelas.py paper/figures_preview.tex paper/tables/*.tex paper/figures/*.tex
e cd paper && tectonic -X compile figures_preview.tex --outdir build. Rodar de novo não deve mudar o git.
"""
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PASSOS = ["gerar_numeros.py", "gerar_tabela1.py", "gerar_tabela2.py", "gerar_tabela3.py", "gerar_fig1.py",
          "gerar_fig2.py"]

if os.environ.get("M1_RAW_DIR") and os.environ.get("M1_PREVIOUS_DIR"):
    PASSOS.insert(0, "gerar_derivados_brutos.py")
else:
    print("M1_RAW_DIR/M1_PREVIOUS_DIR ausentes: usando os caches versionados de dados brutos")
for p in PASSOS:
    subprocess.run([sys.executable, str(RAIZ / "scripts" / p)], check=True, cwd=RAIZ)
