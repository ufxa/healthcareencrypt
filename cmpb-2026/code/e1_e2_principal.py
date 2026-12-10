"""E1 + E2 (PROTOCOLO.md): pipeline sem vazamento também no eICU, e baseline GBDT em texto claro.

Partição externa da campanha (semente 42), sementes de treino 42-51, braços 'original' e 'isolado'.
Por braço: ReLU, troca pós-treino g7, M1 g7 (grade e seleção do run_m1), GBDT nas mesmas entradas e GBDT
nativo (variáveis brutas com ausentes). Guarda AUROC e probabilidades de validação, teste e eICU por semente.

    OMP_NUM_THREADS=3 python3 experimentos_cmpb/e1_e2_principal.py --seeds 42 43 --threads 3
"""
import argparse
import copy
import json
import time

import comum as C

np = C.np
torch = C.torch
OUT = C.RES / "e1_e2"
ARMS = ("original", "isolado")


def run_arm(d, seed, coeffs):
    t0 = time.perf_counter()
    X_tr, y_tr, X_te, y_te, X_ext = d["X_train"], d["y_train"], d["X_test"], d["y_test"], d["X_ext"]
    X_val, y_val = X_tr[d["val_idx"]], y_tr[d["val_idx"]]
    reference, ref_metrics = C.train_one_run(X_tr, y_tr, X_te, y_te, C.DEVICE, seed)
    m1, sel, grid = C.m1_grid(X_tr, y_tr, seed, coeffs, copy.deepcopy(reference.state_dict()))
    gb, gb_sel, gb_grid = C.gbdt_fit(X_tr, y_tr, seed)
    raw = d["raw"]
    gbn, gbn_sel, gbn_grid = C.gbdt_fit(raw["train"], y_tr, seed)
    raw_val = raw["train"][d["val_idx"]]
    probs, meta = {}, {}
    probs["relu"] = [C.relu_probs(reference, X) for X in (X_val, X_te, X_ext)]
    sw = [C.poly_probs(reference, X, coeffs) for X in (X_val, X_te, X_ext)]
    probs["swap7"] = [p for p, _ in sw]
    meta["swap7"] = {"max_abs_preactivation": {"val": sw[0][1], "test": sw[1][1], "ext": sw[2][1]}}
    mm = [C.poly_probs(m1, X, coeffs) for X in (X_val, X_te, X_ext)]
    probs["m1_7"] = [p for p, _ in mm]
    meta["m1_7"] = {"selected": sel, "grid": grid,
                    "max_abs_preactivation": {"val": mm[0][1], "test": mm[1][1], "ext": mm[2][1]}}
    probs["gbdt"] = [C.gbdt_probs(gb, X) for X in (X_val, X_te, X_ext)]
    meta["gbdt"] = {"selected": gb_sel, "grid": gb_grid}
    probs["gbdt_nativo"] = [C.gbdt_probs(gbn, X) for X in (raw_val, raw["test"], raw["ext"])]
    meta["gbdt_nativo"] = {"selected": gbn_sel, "grid": gbn_grid}
    meta["relu"] = {"best_epoch": ref_metrics.get("best_epoch")}
    auroc = {m: {"val": float(C.roc_auc_score(y_val, p[0])), "test": float(C.roc_auc_score(y_te, p[1])),
                 "ext": float(C.roc_auc_score(d["y_ext"], p[2]))} for m, p in probs.items()}
    return {"auroc": auroc, "meta": meta, "high_missing": d["high_missing"],
            "wall_s": time.perf_counter() - t0}, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    coeffs, linf, rmse = C.run_m1._coefficients(7)
    df, ext_X, y_ext = C.load_frames()
    for seed in args.seeds:
        jpath, npath = OUT / f"seed{seed}.json", OUT / f"seed{seed}.npz"
        if jpath.is_file() and npath.is_file():
            print(f"seed {seed}: já existe, pulando", flush=True)
            continue
        result = {"seed": seed, "split_seed": C.CAMPAIGN_SPLIT, "versions": C.versions(),
                  "chebyshev_a5_linf": linf, "chebyshev_a5_rmse": rmse, "torch_threads": args.threads,
                  "arms": {}}
        arrays = {}
        for arm in ARMS:
            d = C.arm_arrays(df, ext_X, C.CAMPAIGN_SPLIT, seed, arm)
            d["y_ext"] = y_ext
            if arm == "original":
                # controle: o braço original reproduz o pré-processamento da campanha bit a bit
                Xo_tr, Xo_te, yo_tr, yo_te, _ = C.sp.pp.load_and_preprocess(str(C.DATA), seed=C.CAMPAIGN_SPLIT)
                assert np.array_equal(Xo_tr, d["X_train"]) and np.array_equal(Xo_te, d["X_test"])
            print(f"seed {seed}: braço {arm}", flush=True)
            res, probs = run_arm(d, seed, coeffs)
            result["arms"][arm] = res
            for m, (pv, pt, pe) in probs.items():
                arrays[f"{arm}__{m}__val"] = pv
                arrays[f"{arm}__{m}__test"] = pt
                arrays[f"{arm}__{m}__ext"] = pe
            arrays[f"{arm}__y_val"] = d["y_train"][d["val_idx"]].astype(np.int8)
            print(f"seed {seed} {arm}: " + ", ".join(f"{m} {v['test']:.4f}/{v['ext']:.3f}"
                                                   for m, v in res["auroc"].items()), flush=True)
        arrays["y_test"] = d["y_test"].astype(np.int8)
        arrays["y_ext"] = y_ext.astype(np.int8)
        # controle de reprodução contra sensibilidade_preproc.py (mesma máquina de antes?)
        stored = C.A14 / f"data/results/m1_jbhi/pos_revisao/por_semente/sensibilidade_preproc_seed{seed}.json"
        if stored.is_file():
            s = json.loads(stored.read_text())
            chk = {}
            for arm in ARMS:
                a = s["arms"][arm]
                ref = {"relu": a["relu_reference"]["test_auroc"], "swap7": a["swap7"]["test_auroc"],
                       "m1_7": a["m1_7"]["selected"]["test_auroc"]}
                chk[arm] = {m: {"guardado": v, "agora": result["arms"][arm]["auroc"][m]["test"],
                                "dif": result["arms"][arm]["auroc"][m]["test"] - v} for m, v in ref.items()}
            result["controle_sensibilidade_preproc"] = chk
        C.save_npz(npath, **arrays)
        C.write_json(jpath, result)
        print(f"seed {seed}: pronto", flush=True)


if __name__ == "__main__":
    main()
