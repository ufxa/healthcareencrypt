"""E4 (PROTOCOLO.md): aproximações alternativas da ReLU (grau 7) e domínio, em texto claro.

Partição 42, braço isolado, sementes 42-51. Variantes: Chebyshev mínimos quadrados em [-5,5] (campanha),
[-3,3] e [-8,8]; minimax em [-5,5] (programação linear na grade de 4.001 pontos); coeficientes treináveis
(iniciados no Chebyshev [-5,5], aprendidos com os pesos no M1, sem weight decay nos coeficientes).
Não executado em CKKS.

    OMP_NUM_THREADS=3 python3 experimentos_cmpb/e4_aproximacoes.py --seeds 42 43 --threads 3
"""
import argparse
import copy
import time

import comum as C

np = C.np
torch = C.torch
nn = torch.nn
OUT = C.RES / "e4"
DEGREE = 7
NPTS = 4001


def cheb_ls(a):
    x = np.linspace(-a, a, NPTS)
    cheb = np.polynomial.chebyshev.Chebyshev.fit(x, np.maximum(0, x), DEGREE, domain=[-a, a])
    return cheb.convert(kind=np.polynomial.Polynomial).coef


def minimax(a):
    from scipy.optimize import linprog
    x = np.linspace(-a, a, NPTS)
    y = np.maximum(0, x)
    T = np.polynomial.chebyshev.chebvander(x / a, DEGREE)
    n = DEGREE + 1
    ones = np.ones((NPTS, 1))
    A = np.vstack([np.hstack([T, -ones]), np.hstack([-T, -ones])])
    b = np.concatenate([y, -y])
    cost = np.zeros(n + 1)
    cost[-1] = 1.0
    res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * n + [(0, None)], method="highs")
    assert res.success, res.message
    cheb = np.polynomial.chebyshev.Chebyshev(res.x[:n], domain=[-a, a])
    return cheb.convert(kind=np.polynomial.Polynomial).coef


def approx_error(coeffs, a):
    x = np.linspace(-a, a, NPTS)
    err = np.polynomial.polynomial.polyval(x, coeffs) - np.maximum(0, x)
    return {"linf": float(np.max(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


class TrainablePoly(nn.Module):
    def __init__(self, coeffs):
        super().__init__()
        self.coeffs = nn.Parameter(torch.tensor(np.asarray(coeffs), dtype=torch.float32))

    def forward(self, x):
        out = torch.zeros_like(x) + self.coeffs[-1]
        for k in range(len(self.coeffs) - 2, -1, -1):
            out = out * x + self.coeffs[k]
        return out


def current_coeffs(model):
    return model.act.coeffs.detach().cpu().numpy().astype(np.float64)


def train_aat_trainable(X_train, y_train, seed, coeffs, init, lam, reference_state, device):
    """Cópia de run_m1.train_aat com os coeficientes do polinômio aprendidos junto com os pesos."""
    rm = C.run_m1
    settings = dict(rm.TRAIN_SETTINGS[init])
    bound = rm._domain_bound()
    torch.manual_seed(seed)
    X_tr, X_val, y_tr, y_val = rm._split(X_train, y_train, seed)
    model = rm.PolyMLP(coeffs, in_dim=X_tr.shape[1]).to(device)
    if init == "finetune":
        model.load_state_dict(reference_state)
    model.act = TrainablePoly(coeffs).to(device)
    weights = [p for name, p in model.named_parameters() if not name.startswith("act.")]
    opt = torch.optim.Adam([{"params": weights, "weight_decay": rm.WEIGHT_DECAY},
                            {"params": [model.act.coeffs], "weight_decay": 0.0}], lr=settings["lr"])
    pos_weight = torch.tensor([(1 - y_tr.mean()) / y_tr.mean()], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xtr_t, ytr_t = torch.tensor(X_tr, device=device), torch.tensor(y_tr, device=device)
    n = len(Xtr_t)
    best = {"val_auroc": -1.0, "state": None, "epoch": None}
    status, bad, epochs_run = "ok", 0, 0
    for epoch in range(settings["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        finite = True
        for i in range(0, n, rm.BATCH_SIZE_TRAIN):
            idx = perm[i:i + rm.BATCH_SIZE_TRAIN]
            opt.zero_grad()
            logits, preacts = model.forward_with_preactivations(Xtr_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            if lam > 0:
                loss = loss + lam * sum(torch.relu(z.abs() - bound).pow(2).mean() for z in preacts)
            if not torch.isfinite(loss):
                finite = False
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), rm.GRAD_CLIP)
            opt.step()
        epochs_run = epoch + 1
        if not finite:
            status = "diverged"
            break
        logits_val, _ = rm.cleartext_polynomial_logits(model, X_val, current_coeffs(model))
        if not np.all(np.isfinite(logits_val)):
            status = "diverged"
            break
        v = C.roc_auc_score(y_val, rm._sigmoid(logits_val))
        if v > best["val_auroc"]:
            best = {"val_auroc": float(v), "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= rm.PATIENCE:
                break
    info = {"init": init, "lambda": lam, "lr": settings["lr"], "max_epochs": settings["max_epochs"],
            "epochs_run": epochs_run, "status": status}
    if best["state"] is None:
        info.update(status="diverged", val_auroc=None)
        return None, info
    model.load_state_dict(best["state"])
    learned = current_coeffs(model)
    _, val_max = rm.cleartext_polynomial_logits(model, X_val, learned)
    model.learned_coeffs = learned
    info.update(val_auroc=best["val_auroc"], best_epoch=best["epoch"], val_max_abs_preactivation=val_max,
                val_in_domain=bool(val_max <= bound), learned_coeffs=[float(c) for c in learned])
    return model, info


def variants():
    a5 = cheb_ls(5.0)
    ref, _, _ = C.run_m1._coefficients(DEGREE)
    assert np.allclose(a5, ref, rtol=0, atol=1e-12), "Chebyshev [-5,5] difere do da campanha"
    return {"cheb_a5": (ref, 5.0, None), "cheb_a3": (cheb_ls(3.0), 3.0, None), "cheb_a8": (cheb_ls(8.0), 8.0, None),
            "minimax_a5": (minimax(5.0), 5.0, None), "treinavel_a5": (ref, 5.0, train_aat_trainable)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    V = variants()
    df, ext_X, y_ext = C.load_frames()
    for seed in args.seeds:
        jpath, npath = OUT / f"seed{seed}.json", OUT / f"seed{seed}.npz"
        if jpath.is_file() and npath.is_file():
            print(f"seed {seed}: já existe", flush=True)
            continue
        t0 = time.perf_counter()
        d = C.arm_arrays(df, ext_X, C.CAMPAIGN_SPLIT, seed, "isolado")
        X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
        X_val, y_val = X_tr[d["val_idx"]], y_tr[d["val_idx"]]
        reference, _ = C.train_one_run(X_tr, y_tr, X_te, y_te, C.DEVICE, seed)
        ref_state = copy.deepcopy(reference.state_dict())
        p_relu = [C.relu_probs(reference, X) for X in (X_val, X_te)]
        result = {"seed": seed, "versions": C.versions(), "relu": {
            "val_auroc": float(C.roc_auc_score(y_val, p_relu[0])), "test_auroc": float(C.roc_auc_score(y_te, p_relu[1]))},
            "variants": {}}
        arrays = {"y_val": y_val.astype(np.int8), "y_test": y_te.astype(np.int8),
                  "relu__val": p_relu[0], "relu__test": p_relu[1]}
        for name, (coeffs, a, trainer) in V.items():
            sw = [C.poly_probs(reference, X, coeffs) for X in (X_val, X_te)]
            m1, sel, grid = C.m1_grid(X_tr, y_tr, seed, coeffs, ref_state, bound=a, trainer=trainer)
            used = getattr(m1, "learned_coeffs", coeffs)
            mm = [C.poly_probs(m1, X, used) for X in (X_val, X_te)]
            result["variants"][name] = {
                "domain": a, "coeffs": [float(c) for c in coeffs], "approx_error": approx_error(coeffs, a),
                "swap": {"val_auroc": float(C.roc_auc_score(y_val, sw[0][0])),
                         "test_auroc": float(C.roc_auc_score(y_te, sw[1][0])),
                         "test_max_abs_preactivation": sw[1][1]},
                "m1": {"selected": sel, "grid": grid, "val_auroc": float(C.roc_auc_score(y_val, mm[0][0])),
                       "test_auroc": float(C.roc_auc_score(y_te, mm[1][0])), "test_max_abs_preactivation": mm[1][1],
                       "coeffs_used": [float(c) for c in used],
                       "approx_error_used": approx_error(used, a)}}
            arrays[f"{name}__swap__test"] = sw[1][0]
            arrays[f"{name}__m1__val"] = mm[0][0]
            arrays[f"{name}__m1__test"] = mm[1][0]
            r = result["variants"][name]
            print(f"seed {seed} {name}: swap {r['swap']['test_auroc']:.4f} m1 {r['m1']['test_auroc']:.4f} "
                  f"(relu {result['relu']['test_auroc']:.4f})", flush=True)
        result["wall_s"] = time.perf_counter() - t0
        C.save_npz(npath, **arrays)
        C.write_json(jpath, result)


if __name__ == "__main__":
    main()
