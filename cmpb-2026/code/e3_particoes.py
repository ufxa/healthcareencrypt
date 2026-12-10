"""E3 (PROTOCOLO.md): variância entre partições. 20 partições externas independentes (sementes 1000-1019),
semente de treino = semente da partição, braço isolado. Métodos: ReLU, troca g7, M1 g7, GBDT nativo.

    OMP_NUM_THREADS=3 python3 experimentos_cmpb/e3_particoes.py --splits 1000 1001 --threads 3
"""
import argparse
import copy
import time

import comum as C

np = C.np
torch = C.torch
OUT = C.RES / "e3"
SPLITS = tuple(range(1000, 1020))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, nargs="+", default=list(SPLITS))
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    coeffs, _, _ = C.run_m1._coefficients(7)
    df, ext_X, y_ext = C.load_frames()
    for s in args.splits:
        jpath, npath = OUT / f"split{s}.json", OUT / f"split{s}.npz"
        if jpath.is_file() and npath.is_file():
            print(f"split {s}: já existe", flush=True)
            continue
        t0 = time.perf_counter()
        d = C.arm_arrays(df, ext_X, s, s, "isolado")
        X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
        X_val, y_val = X_tr[d["val_idx"]], y_tr[d["val_idx"]]
        reference, _ = C.train_one_run(X_tr, y_tr, X_te, y_te, C.DEVICE, s)
        m1, sel, grid = C.m1_grid(X_tr, y_tr, s, coeffs, copy.deepcopy(reference.state_dict()))
        gbn, gsel, _ = C.gbdt_fit(d["raw"]["train"], y_tr, s)
        probs = {
            "relu": [C.relu_probs(reference, X) for X in (X_val, X_te)],
            "swap7": [C.poly_probs(reference, X, coeffs)[0] for X in (X_val, X_te)],
            "m1_7": [C.poly_probs(m1, X, coeffs)[0] for X in (X_val, X_te)],
            "gbdt_nativo": [C.gbdt_probs(gbn, X) for X in (d["raw"]["train"][d["val_idx"]], d["raw"]["test"])],
        }
        auroc = {m: {"val": float(C.roc_auc_score(y_val, p[0])), "test": float(C.roc_auc_score(y_te, p[1]))}
                 for m, p in probs.items()}
        arrays = {"y_val": y_val.astype(np.int8), "y_test": y_te.astype(np.int8)}
        for m, (pv, pt) in probs.items():
            arrays[f"{m}__val"], arrays[f"{m}__test"] = pv, pt
        C.save_npz(npath, **arrays)
        C.write_json(jpath, {"split_seed": s, "train_seed": s, "arm": "isolado", "versions": C.versions(),
                             "n_test": int(len(y_te)), "n_test_deaths": int(y_te.sum()),
                             "high_missing": d["high_missing"], "auroc": auroc,
                             "m1_selected": sel, "m1_grid": grid, "gbdt_nativo_selected": gsel,
                             "wall_s": time.perf_counter() - t0})
        print(f"split {s}: " + ", ".join(f"{m} {v['test']:.4f}" for m, v in auroc.items()), flush=True)


if __name__ == "__main__":
    main()
