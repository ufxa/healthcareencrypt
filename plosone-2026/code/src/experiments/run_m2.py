"""M2 (JBHI): extra encrypted measurements on Apollo, one job.

--part slots : the M1 degree-7 network of replica 0 under CKKS (n=2^15) with larger
               batches. One ciphertext holds 16,384 slots; the campaign used 512.
               Batches: the whole PhysioNet test set (2,400 records, one batch) and a
               full-capacity batch (16,384 slots, real records + zero padding).
--part eicu  : the 10 M1 degree-7 networks under CKKS on the eICU-CRD Demo external
               cohort (one batch), preprocessing fitted on PhysioNet only.
--part c030  : a C030-inspired shallow network (48-16-1, x^2 activation, as in Haq et
               al. 2025) trained on PhysioNet (10 seeds) and evaluated under CKKS
               n=2^13 with our batch packing, on the same hardware. Inspired by, not a
               reproduction of, that work.
Every encrypted output is compared with the same network in cleartext.

    python -m src.experiments.run_m2 --part all --workers 16 --runs-dir runs_m1 --out m2_results
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src import he_inference as he
from src.datagen.external import DevelopmentPreprocessor
from src.experiments import run_replications as rr
from src.models import ClinicalMLP

SLOTS_N15 = 16384
# Shallow circuit: linear (1 level), x^2 as evaluated by he_inference (square + scalar
# coefficient, 2 levels), linear (1 level) = 4 levels; 184 of the 218 bits allowed for
# 128-bit security at n=2^13, scale 2^26.
he.PARAM_SETS[13] = dict(poly_modulus_degree=8192, coeff_mod_bit_sizes=[40, 26, 26, 26, 26, 40],
                         degree=2)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def _clear_logits(layers, X, coeffs):
    h = np.asarray(X, dtype=np.float64)
    for i, (W, b) in enumerate(layers):
        h = h @ W.T.astype(np.float64) + b.astype(np.float64)
        if i < len(layers) - 1:
            h = np.polynomial.polynomial.polyval(h, coeffs)
    return h[:, 0]


def _encrypted(engine, X, layers, batch):
    """One encrypted forward pass over X packed in a single batch of `batch` slots."""
    if len(X) > batch:
        raise ValueError("records exceed the batch")
    Xp = np.vstack([X, np.zeros((batch - len(X), X.shape[1]))]) if batch > len(X) else X
    t0 = time.perf_counter()
    out, info = engine.forward_batch(Xp, layers)
    logits = np.array(out.decrypt())[:len(X)]
    wall = time.perf_counter() - t0
    return logits, {"wall_s": wall, "encrypt_ms": info["encrypt_ms"],
                    "input_ciphertext_bytes": len(info["input_ciphertexts"][0])}


def _aat7_checkpoints(runs_dir):
    out = {}
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text())
        if m["method"] == "aat7_cleartext":
            out[m["replica_id"]] = path.parent / "checkpoint.pt"
    if len(out) != 10:
        raise SystemExit(f"expected 10 aat7 checkpoints in {runs_dir}, found {len(out)}")
    return dict(sorted(out.items()))


def _layers(ckpt):
    net = ClinicalMLP(in_dim=48)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return net.layer_weights()


def part_slots(dev, runs_dir, workers):
    from src.datagen.preprocessing import load_and_preprocess
    _, X_te, _, y_te, _ = load_and_preprocess(str(dev), seed=rr.SPLIT_SEED)
    coeffs = he.fit_chebyshev_relu(7)[0]
    layers = _layers(_aat7_checkpoints(runs_dir)["replica-000"])
    clear = _sigmoid(_clear_logits(layers, X_te, coeffs))
    engine = he.HEInferenceEngine(15, workers, coeffs)
    rows = []
    for batch in (len(X_te), SLOTS_N15):
        logits, info = _encrypted(engine, X_te, layers, batch)
        p = _sigmoid(logits)
        row = {"batch_slots": batch, "real_records": int(len(X_te)), **info,
               "ms_per_real_record": 1000 * info["wall_s"] / len(X_te),
               "ms_per_slot_at_capacity": 1000 * info["wall_s"] / batch,
               "auroc_he": float(roc_auc_score(y_te, p)),
               "auroc_clear": float(roc_auc_score(y_te, clear)),
               "max_abs_prob_diff": float(np.max(np.abs(p - clear)))}
        rows.append(row)
        print(f"slots batch={batch}: {info['wall_s']:.1f} s, {row['ms_per_real_record']:.1f} ms/real record, "
              f"{row['ms_per_slot_at_capacity']:.2f} ms/slot, AUROC {row['auroc_he']:.4f}, "
              f"max|dp| {row['max_abs_prob_diff']:.2e}", flush=True)
    return {"replica": "replica-000", "workers": workers, "runs": rows}


def part_eicu(dev, eicu_csv, runs_dir, workers):
    prep = DevelopmentPreprocessor(dev)
    ext = pd.read_csv(eicu_csv)
    y = ext["mortality"].to_numpy().astype(int)
    X = prep.transform(ext.drop(columns=["mortality"]))
    coeffs = he.fit_chebyshev_relu(7)[0]
    engine = he.HEInferenceEngine(15, workers, coeffs)
    rows = []
    for replica, ckpt in _aat7_checkpoints(runs_dir).items():
        layers = _layers(ckpt)
        clear = _sigmoid(_clear_logits(layers, X, coeffs))
        logits, info = _encrypted(engine, X, layers, SLOTS_N15)
        p = _sigmoid(logits)
        rows.append({"replica": replica, **info, "auroc_he": float(roc_auc_score(y, p)),
                     "auroc_clear": float(roc_auc_score(y, clear)),
                     "max_abs_prob_diff": float(np.max(np.abs(p - clear))),
                     "probabilities_he": p.tolist()})
        print(f"eicu {replica}: AUROC HE {rows[-1]['auroc_he']:.4f} clear {rows[-1]['auroc_clear']:.4f} "
              f"max|dp| {rows[-1]['max_abs_prob_diff']:.2e} {info['wall_s']:.0f}s", flush=True)
    return {"cohort": str(eicu_csv), "n": int(len(y)), "deaths": int(y.sum()),
            "cohort_sha256": rr._file_sha256(eicu_csv), "labels": y.tolist(), "runs": rows}


class SquareMLP(nn.Module):
    def __init__(self, in_dim=48, hidden=16):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.fc1(x)
        return self.out(h * h).squeeze(-1)

    def layer_weights(self):
        return [(l.weight.detach().numpy(), l.bias.detach().numpy()) for l in (self.fc1, self.out)]


def _train_square(X_tr_full, y_tr_full, seed, max_epochs=100, patience=10):
    torch.manual_seed(seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr_full, y_tr_full, test_size=0.10,
                                                random_state=seed, stratify=y_tr_full)
    net = SquareMLP(X_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - y_tr.mean()) / y_tr.mean()]))
    Xt, yt, Xv = torch.tensor(X_tr), torch.tensor(y_tr), torch.tensor(X_val)
    best, state, bad = -1.0, None, 0
    for _ in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(y_val, net(Xv).numpy())
        if auc > best:
            best, state, bad = auc, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net.eval(), best


def part_c030(dev, workers):
    from src.datagen.preprocessing import load_and_preprocess
    X_tr, X_te, y_tr, y_te, _ = load_and_preprocess(str(dev), seed=rr.SPLIT_SEED)
    coeffs = np.array([0.0, 0.0, 1.0])  # x^2
    engine = he.HEInferenceEngine(13, workers, coeffs)
    slots = he.PARAM_SETS[13]["poly_modulus_degree"] // 2
    rows = []
    for s in range(10):
        seed = 42 + s
        torch.set_num_threads(rr._cpus_available())
        net, val_auc = _train_square(X_tr, y_tr, seed)
        torch.set_num_threads(1)
        layers = net.layer_weights()
        clear = _sigmoid(_clear_logits(layers, X_te, coeffs))
        logits, info = _encrypted(engine, X_te, layers, slots)
        p = _sigmoid(logits)
        rows.append({"seed": seed, "val_auroc": float(val_auc), **info,
                     "ms_per_real_record": 1000 * info["wall_s"] / len(X_te),
                     "auroc_he": float(roc_auc_score(y_te, p)),
                     "auroc_clear": float(roc_auc_score(y_te, clear)),
                     "max_abs_prob_diff": float(np.max(np.abs(p - clear)))})
        print(f"c030-style seed {seed}: AUROC HE {rows[-1]['auroc_he']:.4f} clear {rows[-1]['auroc_clear']:.4f} "
              f"{info['wall_s']:.2f}s/batch max|dp| {rows[-1]['max_abs_prob_diff']:.2e}", flush=True)
    return {"architecture": "48-16-1, x^2 activation (C030-inspired)", "ckks": he.PARAM_SETS[13],
            "batch_slots": slots, "n_test": int(len(X_te)), "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("slots", "eicu", "c030", "all"), default="all")
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--dev", default="data/physionet2012.csv")
    parser.add_argument("--eicu", default="data/eicu_demo.csv")
    parser.add_argument("--runs-dir", default="runs_m1")
    parser.add_argument("--out", default="m2_results")
    args = parser.parse_args()
    slurm_cpus = rr._slurm_cpus()
    if slurm_cpus and rr._affinity_cpus() > slurm_cpus:
        raise RuntimeError("process is not pinned to its Slurm allocation")
    workers, _ = rr.resolve_workers(args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rr._GUARD = rr._MemoryGuard(rr._memory_limit_bytes())
    rr._GUARD.start()
    meta = {"host": rr._host_info(), "job": rr._job_info(),
            "dev_sha256": rr._file_sha256(args.dev)}
    try:
        parts = ("c030", "slots", "eicu") if args.part == "all" else (args.part,)
        for part in parts:
            t0 = time.time()
            if part == "slots":
                res = part_slots(args.dev, args.runs_dir, workers)
            elif part == "eicu":
                res = part_eicu(args.dev, args.eicu, args.runs_dir, workers)
            else:
                res = part_c030(args.dev, workers)
            res.update(meta, part_wall_s=time.time() - t0, memory=rr._memory_usage())
            (out / f"{part}.json").write_text(json.dumps(res, indent=1))
            print(f"part {part} done in {time.time() - t0:.0f}s -> {out / (part + '.json')}", flush=True)
    finally:
        rr._GUARD.stop()


if __name__ == "__main__":
    main()
