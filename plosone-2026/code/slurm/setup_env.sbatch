#!/bin/bash
# One-time Python environment for Article 14, built INSIDE a Slurm job: the
# apollo headnode is for simple commands only (CENAPAD-UFC user guide), and
# downloading/installing PyTorch + TenSEAL is processing, not a simple command.
# Creates .venv in the project folder (shared filesystem, visible to later jobs).
#SBATCH --job-name=hemed_setup
#SBATCH --partition=cpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=hemed_setup_%j.out
#SBATCH --error=hemed_setup_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
# Make the 'module' command available in this non-interactive shell; system
# profile scripts may reference unset variables, so relax -u while loading.
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh
module load python/3.11.9-quwmrvs
set -u
# Pin to exactly the allocated CPUs; refuse to run otherwise (see the file).
source slurm/_resource_lock.sh

# TenSEAL ships Linux x86_64 wheels only for glibc >= 2.28 (Rocky 9.5 has 2.34).
GLIBC=$(ldd --version | head -n 1 | grep -oE '[0-9]+\.[0-9]+$')
echo "node $(hostname) | glibc ${GLIBC} | $(python3 --version)"
if [[ "$(printf '%s\n2.28\n' "${GLIBC}" | sort -V | head -n 1)" != "2.28" ]]; then
    echo "glibc ${GLIBC} < 2.28: no TenSEAL wheel installs here; contact CENAPAD-UFC support." >&2
    exit 3
fi

python3 -m venv .venv
# A half-built .venv would make submit_check.sh skip setup next time.
trap 'status=$?; [[ ${status} -ne 0 ]] && rm -rf .venv; exit ${status}' EXIT
source .venv/bin/activate

if [[ -d wheels ]]; then
    # Offline install: compute nodes have no internet. Wheels were downloaded on
    # the user's machine by slurm/fetch_wheels.sh and copied here.
    python -m pip install --no-index --find-links wheels torch -r requirements-hpc.txt
else
    if ! curl -s -o /dev/null --max-time 15 https://pypi.org/simple/tenseal/; then
        echo "No internet on this compute node and no wheels/ folder. On your machine run" >&2
        echo "bash slurm/fetch_wheels.sh, copy dist/hemed_wheels.tar to apollo, untar it" >&2
        echo "in the project folder, and resubmit." >&2
        exit 4
    fi
    python -m pip install --upgrade pip
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-hpc.txt
fi
python -c "import tenseal, torch, sklearn; print('tenseal', tenseal.__version__, '| torch', torch.__version__)"
