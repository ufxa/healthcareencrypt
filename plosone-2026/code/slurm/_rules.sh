#!/bin/bash
# Shared CENAPAD-UFC compliance gate, sourced by the submit_*.sh scripts.
#
# Rules (https://cenapad.ufc.br/quem-somos/politicas/ and the Apollo user guide
# https://cenapad.ufc.br/ambiente-do-usuario/), plus CENAPAD-UFC support guidance:
#   - Remote access only from research-institution IPs (rule 3).
#   - Stay within the declared objectives of the registered project (rule 4).
#   - Publications must state the work had CENAPAD-UFC support (rule 6).
#   - The apollo headnode is for simple commands only; all processing,
#     including environment installation and tests, runs through Slurm.
#   - Only users who signed the Termo de Responsabilidade use the cluster.
#   - Support guidance: request only what the job uses, always set --time,
#     use --exclusive sparingly (final measurements only).
# Good practice kept from HPC policies elsewhere: CPU efficiency >= 50%.

confirm_project_scope() {
    if [[ "${CENAPAD_PROJECT_OK:-}" == "1" ]]; then
        return 0
    fi
    echo "CENAPAD-UFC rule 4: use must stay within the declared objectives of your registered project."
    echo "This experiment: homomorphic-encryption (CKKS) inference for clinical ML (HE-MedInfer, Article 14)."
    read -r -p "Is this covered by your registered project, and have you signed the Termo de Responsabilidade? [s/N] " answer
    if [[ "${answer}" != "s" && "${answer}" != "S" ]]; then
        echo "Not submitting. Confirm with CENAPAD-UFC support first." >&2
        exit 5
    fi
}

ensure_not_on_compute_node() {
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        echo "Run this submit script on the apollo headnode, not inside a job." >&2
        exit 2
    fi
}

ensure_no_active_hemed_jobs() {
    # Never stack a second submission on top of running/pending Article 14 jobs.
    local active
    active=$(squeue -u "${USER}" -h -o "%i %j %T" | grep -E " hemed_" || true)
    if [[ -n "${active}" ]]; then
        echo "Article 14 jobs are already queued or running:" >&2
        echo "${active}" >&2
        echo "Not submitting more. Wait for them, or cancel them first (scancel)." >&2
        exit 6
    fi
}
