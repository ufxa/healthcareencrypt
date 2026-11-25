#!/usr/bin/env bash
# Compila o artigo com tectonic (padrão do grupo).
set -euo pipefail
cd "$(dirname "$0")/../paper"
tectonic -X compile main.tex --outdir build
echo "PDF: paper/build/main.pdf"
