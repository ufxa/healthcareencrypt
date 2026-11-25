"""Build the self-contained results package for Article 14 (HE-MedInfer).

Reads ONLY the raw campaign artifacts (runs/*/metrics.json, latency.jsonl,
manifest.json) plus the original DP-SGD results and the CKKS parameter test,
and writes tables, statistics, figures and provenance to resultados_finais/.

Run from the repository root:
    python scripts/build_final_results.py

Re-running is deterministic; add the n=2^14 job output later with
    --n14 cluster_results/n14_check/he_n14_replica000.json
"""
import argparse
import csv
import glob
import json
import math
import shutil
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

CAMPAIGN = Path("cluster_results/apollo_2026-10-22_campaign")
OUT = Path("resultados_finais")
DPSGD = Path("results/dpsgd.json")  # original run, no environment record
DPSGD_NEW = Path("cluster_results/dpsgd_local/dpsgd.json")  # re-run with manifest.json
PARAMS = Path("cluster_results/param_feasibility.json")
MAJORITY_ACC = 1 - 0.11542100459337234  # test-set prevalence (results/plaintext.json)
WEIGHTS = (0.4, 0.2, 0.4)

# Validated categorical palette (dataviz reference, slots 1-3, all-pairs PASS).
COLOR = {"plaintext": "#2a78d6", "he_medinfer": "#eb6834", "he_degree3": "#1baf7a"}
LABEL = {"plaintext": "Plaintext MLP", "he_medinfer": "HE-MedInfer (degree 7)",
         "he_degree3": "Lee et al. proxy (degree 3)", "dpsgd": "DP-SGD"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
METHODS = ("plaintext", "he_medinfer", "he_degree3")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_campaign():
    runs = {}
    for metrics_path in glob.glob(str(CAMPAIGN / "runs/*/metrics.json")):
        run_dir = Path(metrics_path).parent
        metrics = json.loads(Path(metrics_path).read_text())
        manifest = json.loads((run_dir / "manifest.json").read_text())
        lat = [json.loads(l)["latency_ms"] for l in (run_dir / "latency.jsonl").read_text().splitlines() if l.strip()]
        runs.setdefault(metrics["replica_id"], {})[metrics["method"]] = {
            "metrics": metrics, "manifest": manifest, "latencies_ms": lat, "run_id": run_dir.name}
    replicas = sorted(runs)
    for rep in replicas:
        missing = set(METHODS) - set(runs[rep])
        if missing:
            raise SystemExit(f"{rep} is missing {missing}")
    return runs, replicas


def ci95(values):
    m = st.mean(values)
    if len(values) < 2:
        return m, m, m
    half = stats.t.ppf(0.975, len(values) - 1) * st.stdev(values) / math.sqrt(len(values))
    return m, m - half, m + half


def hepi_components(lat_he, lat_plain, auroc_he, auroc_plain, security=1.0):
    overhead = 1.0 / (1.0 + math.log10(max(1.0, lat_he / lat_plain)))
    utility = 1.0 - abs(auroc_plain - auroc_he) / auroc_plain
    return security, overhead, utility


def hepi(components, weights=WEIGHTS):
    return sum(w * c for w, c in zip(weights, components))


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

def write_csv(path, rows, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, width=0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figuras" / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n14", type=Path, default=None,
                        help="JSON written by slurm/n14_check.sbatch (optional)")
    args = parser.parse_args()

    runs, reps = load_campaign()
    (OUT / "tabelas").mkdir(parents=True, exist_ok=True)
    (OUT / "figuras").mkdir(parents=True, exist_ok=True)
    (OUT / "dados_dos_graficos").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK})

    m = lambda rep, meth, key: runs[rep][meth]["metrics"][key]  # noqa: E731
    lat = lambda rep, meth: st.mean(runs[rep][meth]["latencies_ms"])  # noqa: E731

    # ---------------- per-replica table
    per_rep = []
    for rep in reps:
        row = [rep, m(rep, "plaintext", "train_seed")]
        for meth in METHODS:
            row += [m(rep, meth, "auroc"), m(rep, meth, "accuracy"), m(rep, meth, "ece"), lat(rep, meth)]
        for meth in ("he_medinfer", "he_degree3"):
            comps = hepi_components(lat(rep, meth), lat(rep, "plaintext"), m(rep, meth, "auroc"), m(rep, "plaintext", "auroc"))
            row += [m(rep, meth, "cleartext_polynomial_auroc"), hepi(comps)]
        per_rep.append(row)
    write_csv(OUT / "tabelas/por_replica.csv", per_rep,
              ["replica", "train_seed",
               "plain_auroc", "plain_acc", "plain_ece", "plain_latency_ms_per_batch",
               "he7_auroc", "he7_acc", "he7_ece", "he7_latency_ms_per_batch",
               "he3_auroc", "he3_acc", "he3_ece", "he3_latency_ms_per_batch",
               "he7_cleartext_poly_auroc", "he7_hepi", "he3_cleartext_poly_auroc", "he3_hepi"])

    # ---------------- method summary
    summary = []
    for meth in METHODS:
        def stat(key, values):
            mean, lo, hi = ci95(values)
            summary.append([LABEL[meth], key, len(values), mean, st.stdev(values), lo, hi])
        stat("auroc", [m(r, meth, "auroc") for r in reps])
        stat("accuracy (validation threshold)", [m(r, meth, "accuracy") for r in reps])
        stat("ece", [m(r, meth, "ece") for r in reps])
        stat("latency_ms_per_batch_512", [lat(r, meth) for r in reps])
        if meth != "plaintext":
            stat("latency_ms_per_real_record", [m(r, meth, "latency_ms_per_real_record") for r in reps])
            stat("latency_ratio_vs_plaintext_same_node", [lat(r, meth) / lat(r, "plaintext") for r in reps])
            stat("hepi_default_weights", [hepi(hepi_components(lat(r, meth), lat(r, "plaintext"), m(r, meth, "auroc"), m(r, "plaintext", "auroc"))) for r in reps])
            stat("encrypt_records_per_s", [m(r, meth, "encrypt_records_per_s") for r in reps])
            stat("audit_commit_ms_mean", [st.mean(m(r, meth, "audit_commit_ms")) for r in reps])
            stat("cleartext_polynomial_auroc", [m(r, meth, "cleartext_polynomial_auroc") for r in reps])
            summary.append([LABEL[meth], "input_ciphertext_MB_per_feature", len(reps),
                            m(reps[0], meth, "input_ciphertext_bytes") / 1e6, 0, "", ""])
            summary.append([LABEL[meth], "audit_entries_total / all_chains_verified / all_tamper_detected", len(reps),
                            sum(m(r, meth, "audit_entries") for r in reps),
                            "", all(m(r, meth, "audit_chain_verified") for r in reps),
                            all(m(r, meth, "audit_tamper_detected") for r in reps)])
    dp_old = json.loads(DPSGD.read_text())
    dp_new = json.loads(DPSGD_NEW.read_text()) if DPSGD_NEW.exists() else None
    dp = dp_new or dp_old
    dp_label = ("DP-SGD (re-run, environment logged)" if dp_new
                else "DP-SGD (earlier run, hardware not logged)")
    dp_note = ("*DP-SGD: re-run of the unchanged pipeline on a logged CPU machine; not part of the cluster campaign."
               if dp_new else
               "*DP-SGD: earlier run of this pipeline (hardware not logged); not part of the replicated campaign.")
    dp_auroc = [r["auroc"] for r in dp["runs"]]
    dp_acc = [r["accuracy"] for r in dp["runs"]]
    sources = [(dp_label, dp)] + ([("DP-SGD (earlier run, hardware not logged)", dp_old)] if dp_new else [])
    for label, source in sources:
        for key, values in (("auroc", [r["auroc"] for r in source["runs"]]),
                            ("accuracy (validation threshold)", [r["accuracy"] for r in source["runs"]]),
                            ("epsilon_actual", [r["epsilon_actual"] for r in source["runs"]])):
            mean, lo, hi = ci95(values)
            summary.append([label, key, len(values), mean, st.stdev(values), lo, hi])
    write_csv(OUT / "tabelas/resumo_por_metodo.csv", summary,
              ["metodo", "metrica", "n", "media", "desvio_padrao", "ic95_inferior", "ic95_superior"])

    # ---------------- statistical tests
    def paired(name, a, b):
        diff = [x - y for x, y in zip(a, b)]
        t = stats.ttest_rel(a, b)
        w = stats.wilcoxon(a, b)
        mean, lo, hi = ci95(diff)
        return [name, len(diff), mean, st.stdev(diff), lo, hi, sum(d > 0 for d in diff),
                t.statistic, t.pvalue, w.statistic, w.pvalue]
    col = lambda meth, key: [m(r, meth, key) for r in reps]  # noqa: E731
    tests = [
        paired("AUROC: HE-MedInfer - Plaintext", col("he_medinfer", "auroc"), col("plaintext", "auroc")),
        paired("AUROC: Lee proxy - Plaintext", col("he_degree3", "auroc"), col("plaintext", "auroc")),
        paired("AUROC: HE-MedInfer - Lee proxy", col("he_medinfer", "auroc"), col("he_degree3", "auroc")),
        paired("AUROC: cleartext poly-7 - Plaintext (approximation effect)", col("he_medinfer", "cleartext_polynomial_auroc"), col("plaintext", "auroc")),
        paired("Accuracy: HE-MedInfer - Plaintext", col("he_medinfer", "accuracy"), col("plaintext", "accuracy")),
        paired("Latency/batch: Lee proxy - HE-MedInfer (ms)", [lat(r, "he_degree3") for r in reps], [lat(r, "he_medinfer") for r in reps]),
    ]
    write_csv(OUT / "tabelas/testes_estatisticos_pareados.csv", tests,
              ["comparacao", "n_pares", "diferenca_media", "dp_diferenca", "ic95_inf", "ic95_sup",
               "pares_positivos", "t_pareado", "p_t", "wilcoxon_W", "p_wilcoxon"])
    ckks_noise = max(abs(a - b) for meth in ("he_medinfer", "he_degree3")
                     for a, b in zip(col(meth, "auroc"), col(meth, "cleartext_polynomial_auroc")))
    mwu = stats.mannwhitneyu(col("plaintext", "auroc"), dp_auroc, alternative="two-sided")
    write_csv(OUT / "tabelas/testes_estatisticos_outros.csv", [
        ["Max |AUROC(HE) - AUROC(same polynomial network in cleartext)| (CKKS error)", ckks_noise, ""],
        [f"Mann-Whitney U: Plaintext (campaign) vs {dp_label}, AUROC", mwu.statistic, mwu.pvalue],
    ], ["teste", "estatistica", "p"])

    # ---------------- HEPI weight sensitivity (231 weightings, step 0.05)
    comps = {meth: [hepi_components(lat(r, meth), lat(r, "plaintext"), m(r, meth, "auroc"), m(r, "plaintext", "auroc")) for r in reps]
             for meth in ("he_medinfer", "he_degree3")}
    plain_mean = st.mean(col("plaintext", "auroc"))
    dp_comp = (0.0, 1.0, 1.0 - abs(plain_mean - st.mean(dp_auroc)) / plain_mean)
    sweep, wins7, ties7, dp_ge = [], 0, 0, 0
    for i in range(21):
        for j in range(21 - i):
            w = (i / 20, j / 20, (20 - i - j) / 20)
            h7 = st.mean(hepi(c, w) for c in comps["he_medinfer"])
            h3 = st.mean(hepi(c, w) for c in comps["he_degree3"])
            hdp = hepi(dp_comp, w)
            sweep.append([*w, h7, h3, hdp, h7 - h3])
            wins7 += h7 > h3 + 1e-12
            ties7 += abs(h7 - h3) <= 1e-12
            dp_ge += hdp >= h7
    write_csv(OUT / "tabelas/hepi_sensibilidade_pesos.csv", sweep,
              ["alpha", "beta", "gamma", "hepi_he_medinfer", "hepi_lee_proxy", "hepi_dpsgd", "he7_menos_lee"])
    margins = [r[-1] for r in sweep]
    sweep_summary = [["weightings", len(sweep)], ["HE-MedInfer > Lee proxy", wins7], ["ties", ties7],
                     ["HE-MedInfer < Lee proxy", len(sweep) - wins7 - ties7],
                     ["margin min", min(margins)], ["margin max", max(margins)],
                     ["DP-SGD >= HE-MedInfer", dp_ge],
                     ["HEPI DP-SGD at default weights", hepi(dp_comp)]]
    write_csv(OUT / "tabelas/hepi_sensibilidade_resumo.csv", sweep_summary, ["item", "valor"])

    # ---------------- CKKS parameter feasibility
    if PARAMS.exists():
        p = json.loads(PARAMS.read_text())
        rows = [[r["n"], r["chain"], r["chain_bits"], r["budget_128bit"], r["constructed"], r["error"] or ""]
                for r in p["context_construction"]]
        f = p["deg7_forward_on_n14"]
        rows.append([16384, "degree-7 network on the admissible 13-level chain", "", "", f["completed"],
                     f"{f['error']} (hidden layer {f['failed_at_hidden_layer']})"])
        if args.n14 and args.n14.exists():
            n14 = json.loads(args.n14.read_text())
            reference = m("replica-000", "he_degree3", "cleartext_polynomial_auroc")
            # Run on the author's laptop: AUROC is hardware-independent, latency is not
            # comparable with the cluster and is therefore not reported.
            rows.append([16384, "degree-3 network, full test set (n=%d), replica-000 model" % n14["n_test"],
                         "", "", True,
                         f"AUROC={n14['auroc']:.4f} vs {reference:.4f} for the same polynomial network "
                         f"in cleartext (run off-cluster; latency not comparable, not reported)"])
        write_csv(OUT / "tabelas/parametros_ckks.csv", rows,
                  ["n", "configuracao", "bits_da_cadeia", "orcamento_128bit", "construiu_ou_completou", "erro_ou_resultado"])

    # ---------------- provenance
    prov = []
    for rep in reps:
        for meth in METHODS:
            g = runs[rep][meth]["manifest"]
            h = g["host"]
            prov.append([rep, meth, g.get("job_id"), g.get("node"), h.get("cpu_model"), h.get("slurm_cpus"),
                         h.get("cpus_available"), h.get("scheduler_confines_cpus"), g.get("workers"),
                         round((h.get("slurm_memory_bytes") or 0) / 2 ** 30), h["versions"].get("python"),
                         h["versions"].get("tenseal"), h["versions"].get("torch"), runs[rep][meth]["run_id"]])
    write_csv(OUT / "tabelas/procedencia_execucoes.csv", prov,
              ["replica", "metodo", "slurm_job", "no", "cpu", "cpus_alocadas", "cpus_visiveis", "presas_as_cpus",
               "workers_he", "memoria_GiB", "python", "tenseal", "torch", "run_id"])

    # ======================= FIGURES =======================
    xs = {meth: i for i, meth in enumerate(METHODS)}

    # Fig 1: AUROC per replica + mean and 95% CI
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    data1 = []
    for meth in METHODS:
        vals = col(meth, "auroc")
        mean, lo, hi = ci95(vals)
        jitter = [(k - 4.5) * 0.025 for k in range(len(vals))]
        ax.scatter([xs[meth] + j for j in jitter], vals, s=14, color=COLOR[meth], alpha=0.55,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.errorbar(xs[meth] + 0.28, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=COLOR[meth],
                    markersize=5, capsize=3, linewidth=1.6, zorder=4)
        ax.annotate(f"{mean:.4f}", (xs[meth] + 0.36, mean), fontsize=7, color=INK2, va="center")
        data1 += [[LABEL[meth], r, v] for r, v in zip(reps, vals)]
    ax.set_xticks(range(3), ["Plaintext", "HE-MedInfer\n(degree 7)", "Lee proxy\n(degree 3)"])
    ax.set_ylabel("AUROC (test set, n = 4,228)")
    ax.set_xlim(-0.5, 2.85)
    style_axes(ax)
    ax.set_title("AUROC across 10 replicas (dots) with mean and 95% CI", fontsize=8, color=INK, loc="left")
    save(fig, "fig1_auroc_replicas")
    write_csv(OUT / "dados_dos_graficos/fig1_auroc_replicas.csv", data1, ["metodo", "replica", "auroc"])

    # Fig 2: paired difference decomposition
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    parts = [
        ("HE-MedInfer\n− Plaintext", [a - b for a, b in zip(col("he_medinfer", "auroc"), col("plaintext", "auroc"))]),
        ("Polynomial net\n(cleartext)\n− Plaintext", [a - b for a, b in zip(col("he_medinfer", "cleartext_polynomial_auroc"), col("plaintext", "auroc"))]),
        ("HE-MedInfer\n− polynomial net\n(CKKS error)", [a - b for a, b in zip(col("he_medinfer", "auroc"), col("he_medinfer", "cleartext_polynomial_auroc"))]),
    ]
    data2 = []
    ax.axhline(0, color=INK2, linewidth=0.8)
    for i, (name, diffs) in enumerate(parts):
        mean, lo, hi = ci95(diffs)
        jitter = [(k - 4.5) * 0.025 for k in range(len(diffs))]
        ax.scatter([i + j for j in jitter], diffs, s=14, color=COLOR["he_medinfer"], alpha=0.55,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.errorbar(i + 0.28, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=COLOR["he_medinfer"],
                    markersize=5, capsize=3, linewidth=1.6, zorder=4)
        text = f"{mean:+.4f}" if i < 2 else f"|max| = {max(abs(d) for d in diffs):.0e}"
        ax.annotate(text, (i + 0.36, mean + (0.00012 if i == 2 else 0)), fontsize=7, color=INK2, va="center")
        data2 += [[name.replace("\n", " "), r, d] for r, d in zip(reps, diffs)]
    ax.set_xticks(range(3), [p[0] for p in parts], fontsize=7)
    ax.set_ylabel("Paired AUROC difference")
    ax.set_xlim(-0.5, 2.85)
    style_axes(ax)
    ax.set_title("The AUROC change comes from the activation, not encryption", fontsize=8, color=INK, loc="left")
    save(fig, "fig2_auroc_decomposition")
    write_csv(OUT / "dados_dos_graficos/fig2_auroc_decomposition.csv", data2, ["componente", "replica", "diferenca_auroc"])

    # Fig 3: accuracy (replaces the paper's accuracy figure); dots, not truncated bars
    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    acc_rows = [(LABEL[k], col(k, "accuracy"), COLOR[k]) for k in METHODS] + [("DP-SGD*", dp_acc, "#6250d6")]
    data3 = []
    for i, (name, vals, color) in enumerate(acc_rows):
        pct = [v * 100 for v in vals]
        mean, lo, hi = ci95(pct)
        jitter = [(k - 4.5) * 0.025 for k in range(len(pct))]
        ax.scatter([i + j for j in jitter], pct, s=14, color=color, alpha=0.55,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.errorbar(i + 0.28, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=color,
                    markersize=5, capsize=3, linewidth=1.6, zorder=4)
        ax.annotate(f"{mean:.2f}%", (i + 0.34, mean), fontsize=7, color=INK2, va="center")
        data3.append([name, mean, lo, hi])
    ax.axhline(MAJORITY_ACC * 100, color=INK2, linestyle="--", linewidth=1)
    ax.annotate(f"majority-class baseline {MAJORITY_ACC * 100:.1f}%", (-0.45, MAJORITY_ACC * 100 + 0.015),
                fontsize=6.5, color=INK2, va="bottom")
    ax.set_ylim(MAJORITY_ACC * 100 - 0.15, None)
    ax.set_xticks(range(4), ["Plaintext", "HE-MedInfer\n(deg. 7)", "Lee proxy\n(deg. 3)", "DP-SGD*"], fontsize=7)
    ax.set_xlim(-0.5, 3.75)
    ax.set_ylabel("Accuracy (%)\nthreshold chosen on validation")
    style_axes(ax)
    ax.set_title("Accuracy over 10 runs (dots), mean and 95% CI", fontsize=8, color=INK, loc="left")
    fig.text(0.01, -0.06, dp_note, fontsize=6, color=INK2)
    save(fig, "fig3_accuracy")
    write_csv(OUT / "dados_dos_graficos/fig3_accuracy.csv", data3, ["metodo", "media_pct", "ic95_inf", "ic95_sup"])

    # Fig 4: HE latency per batch (all batches of all replicas)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    data4 = []
    for i, meth in enumerate(("he_medinfer", "he_degree3")):
        vals = [x / 1000 for r in reps for x in runs[r][meth]["latencies_ms"]]
        jitter = [((k % 15) - 7) * 0.018 for k in range(len(vals))]
        ax.scatter([i + j for j in jitter], vals, s=9, color=COLOR[meth], alpha=0.45, edgecolors="none", zorder=3)
        mean, lo, hi = ci95([lat(r, meth) / 1000 for r in reps])
        ax.errorbar(i + 0.3, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=COLOR[meth],
                    markersize=5, capsize=3, linewidth=1.6, zorder=4)
        ax.annotate(f"{mean:.0f} s", (i + 0.38, mean), fontsize=7, color=INK2, va="center")
        data4 += [[LABEL[meth], r, b, x / 1000] for r in reps for b, x in enumerate(runs[r][meth]["latencies_ms"])]
    plain = st.mean(lat(r, "plaintext") for r in reps)
    ax.set_xticks([0, 1], ["HE-MedInfer\n(degree 7)", "Lee proxy\n(degree 3)"])
    ax.set_ylabel("Latency per 512-record batch (s)")
    ax.set_xlim(-0.5, 1.75)
    ax.set_ylim(0, None)
    style_axes(ax)
    ax.set_title(f"CKKS batch latency (90 batches each); plaintext = {plain:.2f} ms", fontsize=8, color=INK, loc="left")
    save(fig, "fig4_he_latency")
    write_csv(OUT / "dados_dos_graficos/fig4_he_latency.csv", data4, ["metodo", "replica", "lote", "latencia_s"])

    # Fig 5: HEPI by method
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    hepi_rows = [(LABEL["he_medinfer"], [hepi(c) for c in comps["he_medinfer"]], COLOR["he_medinfer"]),
                 (LABEL["he_degree3"], [hepi(c) for c in comps["he_degree3"]], COLOR["he_degree3"]),
                 ("DP-SGD (S_sec = 0)", [hepi(dp_comp)], "#6250d6")]
    data5 = []
    for i, (name, vals, color) in enumerate(hepi_rows):
        mean, lo, hi = ci95(vals)
        ax.bar(i, mean, width=0.55, color=color, edgecolor="white", linewidth=1.5)
        if len(vals) > 1:
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], color=INK, capsize=3, linewidth=1)
        ax.annotate(f"{mean:.4f}", (i, mean + 0.015), ha="center", fontsize=7, color=INK2)
        data5.append([name, mean, lo, hi])
    ax.set_xticks(range(3), ["HE-MedInfer\n(deg. 7)", "Lee proxy\n(deg. 3)", "DP-SGD"], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("HEPI (α, β, γ) = (0.4, 0.2, 0.4)")
    style_axes(ax)
    ax.set_title("HEPI, mean and 95% CI over 10 replicas", fontsize=8, color=INK, loc="left")
    save(fig, "fig5_hepi")
    write_csv(OUT / "dados_dos_graficos/fig5_hepi.csv", data5, ["metodo", "media", "ic95_inf", "ic95_sup"])

    # Fig 6: derived latency vs batch size (log-log), anchored on measured B=512
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    sizes = [1, 8, 64, 512, 1024, 2048, 4096]
    data6 = []
    for meth in ("plaintext", "he_medinfer", "he_degree3"):
        anchor = st.mean(lat(r, meth) for r in reps)
        if meth == "plaintext":
            ys = [anchor * b / 512 for b in sizes]  # assumed linear in B
        else:
            ys = [anchor * math.ceil(b / 512) for b in sizes]  # one ciphertext per 512 slots
        ax.plot(sizes, [y / 1000 for y in ys], color=COLOR[meth], linewidth=2,
                linestyle="--" if meth == "he_degree3" else "-", label=LABEL[meth],
                marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.6)
        data6 += [[LABEL[meth], b, y / 1000] for b, y in zip(sizes, ys)]
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42))
    ax.annotate("HE degree 7 and degree 3 overlap\n(latencies differ by ~2%)", (1.1, 1.5), fontsize=6.5, color=INK2)
    ax.set_xlabel("Batch size B (records)")
    ax.set_ylabel("Latency (s), derived")
    style_axes(ax)
    ax.set_title("Derived from the measured B = 512 anchor (not measured)", fontsize=8, color=INK, loc="left")
    save(fig, "fig6_scalability_derived")
    write_csv(OUT / "dados_dos_graficos/fig6_scalability_derived.csv", data6, ["metodo", "lote_B", "latencia_s_derivada"])

    # ---------------- copy raw table and generator for traceability
    shutil.copy2(CAMPAIGN / "results_table.csv", OUT / "tabelas/results_table_cluster_original.csv")
    (OUT / "codigo").mkdir(exist_ok=True)
    shutil.copy2(__file__, OUT / "codigo/build_final_results.py")
    print(f"wrote {OUT}/ (tables, figures, figure data, provenance)")


if __name__ == "__main__":
    main()
