"""W3 (review stage 06): training/selection budget control and M1 initialization ablation.

Post-review, exploratory analysis in cleartext (no CKKS; the M1 campaign's CKKS outputs
matched the cleartext circuit within 2.5e-5, so networks are scored with
``run_m1.cleartext_polynomial_logits``). It does not touch H3 or the preserved results.

Per replica (train seed 42..51, campaign preprocessing ``load_and_preprocess`` with
split seed 42):

  ReLU referencia   the campaign reference network, loaded from its stored checkpoint
                    (M1_RAW_DIR/runs_m1/<plaintext run>/checkpoint.pt); its test AUROC
                    is checked against the campaign value;
  M1 g7             the run_m1 2x2 grid (init scratch/finetune x lambda 0/1e-2) retrained
                    here from that reference, validation AUROCs checked against the
                    campaign manifest; selected with run_m1.select_configuration;
  ReLU orcamento    the SAME grid, loop and selection rule with the ReLU activation
                    instead of the polynomial: "finetune" continues from the reference
                    with TRAIN_SETTINGS["finetune"], "scratch" is a second ReLU trained
                    from the seed with TRAIN_SETTINGS["scratch"]; lambda is the same
                    penalty on pre-activations outside [-5, 5]. The ReLU variant runs the
                    unmodified ``run_m1.train_aat`` with its model class and cleartext
                    forward temporarily replaced by ReLU versions (``relu_activation``).

Selections (validation only; the test split is never used to choose): M1 selected
(4 configs), M1 scratch-only and finetune-only (lambda chosen on validation), and the
same three for ReLU. Contrasts are paired by seed: mean, paired t 95% CI and exact
sign-flip permutation p.

    M1_RAW_DIR=... python3 scripts/controle_orcamento.py [--threads 3] [--seeds 42 ...]
"""
import argparse
import contextlib
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sensibilidade_preproc as sp  # noqa: E402  (also sets sys.path and the TenSEAL stand-in)
from src.datagen.preprocessing import load_and_preprocess  # noqa: E402
from src.experiments import run_m1  # noqa: E402
from src.experiments import run_replications as rr  # noqa: E402
from src.models import ClinicalMLP  # noqa: E402

OUT = sp.OUT
SEEDS = sp.SEEDS


class ReluGridMLP(ClinicalMLP):
    """ClinicalMLP (ReLU) with the interface train_aat expects from PolyMLP."""

    def __init__(self, coeffs=None, in_dim=48):
        super().__init__(in_dim=in_dim)

    def forward_with_preactivations(self, x):
        preacts = []
        for layer in (self.fc1, self.fc2, self.fc3):
            x = layer(x)
            preacts.append(x)
            x = self.act(x)
        return self.out(x).squeeze(-1), preacts


def relu_cleartext_logits(model, X, coeffs=None):
    """float64 ReLU forward pass, mirroring run_m1.cleartext_polynomial_logits."""
    layers = model.layer_weights()
    h = np.asarray(X, dtype=np.float64)
    max_abs_preact = 0.0
    for index, (W, b) in enumerate(layers):
        h = h @ W.T.astype(np.float64) + b.astype(np.float64)
        if index < len(layers) - 1:
            max_abs_preact = max(max_abs_preact, float(np.max(np.abs(h))))
            h = np.maximum(h, 0.0)
    return h[:, 0], max_abs_preact


@contextlib.contextmanager
def relu_activation():
    """Run run_m1.train_aat unchanged, but with the ReLU network instead of PolyMLP."""
    saved = run_m1.PolyMLP, run_m1.cleartext_polynomial_logits
    run_m1.PolyMLP, run_m1.cleartext_polynomial_logits = ReluGridMLP, relu_cleartext_logits
    try:
        yield
    finally:
        run_m1.PolyMLP, run_m1.cleartext_polynomial_logits = saved


def relu_grid(X_train, y_train, X_test, y_test, seed, reference_state):
    candidates, grid = [], []
    with relu_activation():
        for init in run_m1.INITS:
            for lam in run_m1.LAMBDAS:
                model, info = run_m1.train_aat(X_train, y_train, seed, None, init, lam,
                                               reference_state, sp.DEVICE)
                info = {k: v for k, v in info.items() if k != "train_wall_s"}
                if model is not None:
                    logits, _ = relu_cleartext_logits(model, X_test)
                    info["test_auroc_not_used_for_selection"] = float(
                        sp.roc_auc_score(y_test, sp.sigmoid(logits)))
                candidates.append((model, info))
                grid.append(info)
                print(f"  seed {seed} ReLU {init:8s} lambda={lam:<5g} val={info['val_auroc']}", flush=True)
    _, chosen, rule = run_m1.select_configuration(candidates)
    usable = [i for _, i in candidates if i.get("val_auroc") is not None]
    ignoring_domain = max(usable, key=lambda i: i["val_auroc"])
    selected = {"init": chosen["init"], "lambda": chosen["lambda"], "val_auroc": chosen["val_auroc"],
                "rule": rule, "test_auroc": chosen["test_auroc_not_used_for_selection"],
                "same_choice_without_domain_preference": (ignoring_domain["init"], ignoring_domain["lambda"])
                == (chosen["init"], chosen["lambda"])}
    return candidates, grid, selected


def run_seed(seed, campaign, coeffs, data_path):
    X_train, X_test, y_train, y_test, _ = load_and_preprocess(str(data_path), seed=rr.SPLIT_SEED)
    _, X_val, _, y_val = run_m1._split(X_train, y_train, seed)
    camp = campaign[seed]
    reference = ClinicalMLP(in_dim=X_train.shape[1])
    reference.load_state_dict(torch.load(camp["reference_checkpoint"], map_location="cpu"))
    reference.eval()
    reference_state = copy.deepcopy(reference.state_dict())
    ref_test = sp.relu_auroc(reference, X_test, y_test)
    swap_test = sp.poly_auroc(reference, X_test, y_test, coeffs)[0]

    m1_candidates, m1_grid, m1_sel = sp.m1_grid(X_train, y_train, X_test, y_test, seed, coeffs,
                                                reference_state)
    relu_candidates, relu_grid_info, relu_sel = relu_grid(X_train, y_train, X_test, y_test, seed,
                                                          reference_state)
    stored = {(g["init"], g["lambda"]): g["val_auroc"] for g in camp["grid7"]}
    val_diffs = [abs(g["val_auroc"] - stored[(g["init"], g["lambda"])]) for g in m1_grid]
    return {
        "seed": seed, "torch_threads": torch.get_num_threads(),
        "relu_reference": {"test_auroc": ref_test, "val_auroc": sp.relu_auroc(reference, X_val, y_val),
                           "source": "campaign checkpoint"},
        "swap7": {"test_auroc": swap_test},
        "m1_7": {"grid": m1_grid, "selected": m1_sel,
                 "scratch_only": sp.select_subset(m1_candidates, "scratch"),
                 "finetune_only": sp.select_subset(m1_candidates, "finetune")},
        "relu_budget": {"grid": relu_grid_info, "selected": relu_sel,
                        "scratch_only": sp.select_subset(relu_candidates, "scratch"),
                        "finetune_only": sp.select_subset(relu_candidates, "finetune")},
        "campaign_check": {
            "relu_reference_test_auroc_diff": ref_test - camp["auroc"]["plaintext"],
            "swap7_test_auroc_diff": swap_test - camp["auroc"]["relu_swap_poly7_cleartext"],
            "m1_selected_test_auroc_diff": m1_sel["test_auroc"] - camp["auroc"]["aat7_cleartext"],
            "m1_selected_test_auroc_diff_vs_he": m1_sel["test_auroc"] - camp["auroc"]["he_aat7"],
            "m1_grid_val_auroc_max_abs_diff": float(max(val_diffs)),
            "m1_same_selection": (m1_sel["init"], m1_sel["lambda"]) == (camp["selection7"]["init"],
                                                                         camp["selection7"]["lambda"]),
        },
    }


def aggregate(results, out, data_path):
    seeds = sorted(results)

    def col(f):
        return np.array([f(results[s]) for s in seeds])

    v = {
        "ReLU referencia": col(lambda r: r["relu_reference"]["test_auroc"]),
        "ReLU orcamento (selecionada)": col(lambda r: r["relu_budget"]["selected"]["test_auroc"]),
        "ReLU scratch (lambda na validacao)": col(lambda r: r["relu_budget"]["scratch_only"]["test_auroc"]),
        "ReLU finetune (lambda na validacao)": col(lambda r: r["relu_budget"]["finetune_only"]["test_auroc"]),
        "troca g7": col(lambda r: r["swap7"]["test_auroc"]),
        "M1 g7 selecionado": col(lambda r: r["m1_7"]["selected"]["test_auroc"]),
        "M1 g7 scratch": col(lambda r: r["m1_7"]["scratch_only"]["test_auroc"]),
        "M1 g7 finetune": col(lambda r: r["m1_7"]["finetune_only"]["test_auroc"]),
    }
    spec = (
        ("a) orcamento de treino da ReLU", "ReLU orcamento (selecionada)", "ReLU referencia"),
        ("a) orcamento de treino da ReLU", "ReLU scratch (lambda na validacao)", "ReLU referencia"),
        ("a) orcamento de treino da ReLU", "ReLU finetune (lambda na validacao)", "ReLU referencia"),
        ("M1 contra ReLU", "M1 g7 selecionado", "ReLU referencia"),
        ("M1 contra ReLU", "M1 g7 selecionado", "ReLU orcamento (selecionada)"),
        ("M1 contra ReLU (mesma inicializacao e orcamento)", "M1 g7 scratch", "ReLU scratch (lambda na validacao)"),
        ("M1 contra ReLU (mesma inicializacao e orcamento)", "M1 g7 finetune", "ReLU finetune (lambda na validacao)"),
        ("b) ablacao do M1 por inicializacao", "M1 g7 scratch", "M1 g7 finetune"),
        ("b) ablacao do M1 por inicializacao", "M1 g7 selecionado", "M1 g7 scratch"),
        ("b) ablacao do M1 por inicializacao", "M1 g7 selecionado", "M1 g7 finetune"),
        ("referencia: recuperacao (campanha)", "M1 g7 selecionado", "troca g7"),
    )
    rows = [{"group": g, "contrast": f"{a} - {b}", "stats": sp.contrast(v[a] - v[b])} for g, a, b in spec]
    checks = {k: [results[s]["campaign_check"][k] for s in seeds] for k in results[seeds[0]]["campaign_check"]}
    choice = {name: {str(s): [results[s][key][sub]["init"], results[s][key][sub]["lambda"]] for s in seeds}
              for name, key, sub in (("M1 g7 selecionado", "m1_7", "selected"),
                                     ("ReLU orcamento", "relu_budget", "selected"),
                                     ("M1 g7 scratch", "m1_7", "scratch_only"),
                                     ("M1 g7 finetune", "m1_7", "finetune_only"),
                                     ("ReLU scratch", "relu_budget", "scratch_only"),
                                     ("ReLU finetune", "relu_budget", "finetune_only"))}
    summary = {
        "analysis": "W3 pos-revisao, exploratoria: controle de orcamento de treino/selecao e ablacao do M1",
        "label": "medido (laptop, em claro; sem CKKS)", "seeds": seeds,
        "data_sha256": rr._file_sha256(str(data_path)),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "budget_per_method": {
            "ReLU referencia": "1 treino (train_one_run, campanha)",
            "M1 g7 selecionado": "referencia + 4 configuracoes (scratch/finetune x lambda 0/1e-2), escolha na validacao",
            "ReLU orcamento": "referencia + as mesmas 4 configuracoes com ReLU, escolha na validacao pela mesma regra",
        },
        "mean_auroc": {k: {"mean": float(x.mean()), "sd": float(x.std(ddof=1))} for k, x in v.items()},
        "contrasts": rows, "selections": choice, "campaign_check": checks,
        "lambda_penalty_inactive": {
            "M1 g7": {str(s): sp.lambda_inactive(results[s]["m1_7"]["grid"]) for s in seeds},
            "ReLU": {str(s): sp.lambda_inactive(results[s]["relu_budget"]["grid"]) for s in seeds}},
        "relu_choice_unchanged_without_domain_preference": [
            results[s]["relu_budget"]["selected"]["same_choice_without_domain_preference"] for s in seeds],
        "per_seed_auroc": {k: [float(x) for x in a] for k, a in v.items()},
    }
    sp.write_json(out / "controle_orcamento.json", summary)
    sp.write_contrast_csv(out / "controle_orcamento.csv", rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=sp.DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=3, help="torch threads (task limit: 6 in total)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    campaign = sp.load_campaign(sp.campaign_raw_dir())
    coeffs, _, _ = run_m1._coefficients(sp.DEGREE)
    results = {}
    for seed in args.seeds:
        path = args.out / "por_semente" / f"controle_orcamento_seed{seed}.json"
        if path.is_file():
            results[seed] = json.loads(path.read_text())
            continue
        results[seed] = run_seed(seed, campaign, coeffs, args.data)
        sp.write_json(path, results[seed])
        print(f"seed {seed} done: {results[seed]['campaign_check']}", flush=True)
    for seed in SEEDS:
        path = args.out / "por_semente" / f"controle_orcamento_seed{seed}.json"
        if seed not in results and path.is_file():
            results[seed] = json.loads(path.read_text())
    if len(results) == len(SEEDS):
        summary = aggregate(results, args.out, args.data)
        for r in summary["contrasts"]:
            c = r["stats"]
            print(f"{r['contrast']:70s} {c['mean']:+.4f} [{c['ci95_t'][0]:+.4f}; {c['ci95_t'][1]:+.4f}]"
                  f" p={c['p_signflip']:.3f}")


if __name__ == "__main__":
    main()
