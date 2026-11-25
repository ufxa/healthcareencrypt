"""M1 campaign (JBHI): approximation-aware training evaluated under real CKKS.

The real-data campaign of 2026-11-17 showed that the encrypted network loses
~0.010 AUROC against plaintext and that the loss comes from swapping ReLU for
its Chebyshev polynomial after training, not from CKKS. M1 trains the network
with the polynomial the circuit computes (fixed Chebyshev coefficients from
``he_inference.fit_chebyshev_relu``; only the weights are learned), so the
cleartext model and the encrypted circuit compute the same function.

One replica (train seed 42 + index, split seed 42, same as the campaign) runs:

1. the ReLU reference network (``train_one_run``), timed in plaintext;
2. the same reference network with the polynomial swapped in (cleartext), the
   function the 2026-11-17 campaign encrypted;
3. for each degree in ``DEGREES``: a grid of approximation-aware trainings
   (initialization x domain-penalty weight). The configuration is chosen ONLY
   on the validation split of the replica's training seed; the test split is
   never used for any choice;
4. the chosen network of each degree evaluated in cleartext and under CKKS
   (n=2^15, same circuit, parameters and worker count as the campaign).

Executions are staged and moved into ``runs_dir`` only when the whole replica
finished, like ``run_replications``; a finished replica is skipped on
re-submission.
"""

import argparse
import copy
import json
import os
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.datagen.preprocessing import load_and_preprocess
from src.experiments import run_replications as rr
from src.models import ClinicalMLP
from src.train_plaintext import expected_calibration_error, train_one_run

DEGREES = (7, 3)
INITS = ("scratch", "finetune")
# Weight of the penalty that keeps pre-activations inside the polynomial's
# calibration domain. [SUPOSIÇÃO] grid; the value is chosen on validation.
LAMBDAS = (0.0, 1e-2)
# Optimizer settings. "scratch" repeats the ReLU reference settings; "finetune"
# starts from the reference weights with a smaller step. [SUPOSIÇÃO]
TRAIN_SETTINGS = {
    "scratch": dict(lr=5e-4, max_epochs=60),
    "finetune": dict(lr=1e-4, max_epochs=40),
}
WEIGHT_DECAY = 3e-3
BATCH_SIZE_TRAIN = 256
PATIENCE = 8
GRAD_CLIP = 5.0
DONE_MARKER = "m1_done.json"


def _coefficients(degree):
    from src.he_inference import fit_chebyshev_relu

    coeffs, linf, rmse = fit_chebyshev_relu(degree)
    return np.asarray(coeffs, dtype=np.float64), linf, rmse


def _domain_bound():
    from src.he_inference import RELU_DOMAIN

    return float(RELU_DOMAIN[1])


class PolyActivation(nn.Module):
    """Fixed power-basis polynomial, evaluated with Horner's rule.

    The coefficients are a non-persistent buffer, so a trained network's
    state_dict has exactly the ClinicalMLP keys and loads into the HE path
    (``he_inference.run_he_eval``) unchanged.
    """

    def __init__(self, coeffs):
        super().__init__()
        self.register_buffer("coeffs", torch.tensor(np.asarray(coeffs), dtype=torch.float32),
                             persistent=False)

    def forward(self, x):
        out = torch.zeros_like(x) + self.coeffs[-1]
        for k in range(len(self.coeffs) - 2, -1, -1):
            out = out * x + self.coeffs[k]
        return out


class PolyMLP(ClinicalMLP):
    def __init__(self, coeffs, in_dim=48):
        super().__init__(in_dim=in_dim)
        self.act = PolyActivation(coeffs)

    def forward_with_preactivations(self, x):
        preacts = []
        for layer in (self.fc1, self.fc2, self.fc3):
            x = layer(x)
            preacts.append(x)
            x = self.act(x)
        return self.out(x).squeeze(-1), preacts


def cleartext_polynomial_logits(model, X, coeffs):
    """float64 forward pass with the polynomial: what the CKKS circuit computes."""
    layers = model.layer_weights()
    h = np.asarray(X, dtype=np.float64)
    max_abs_preact = 0.0
    for index, (W, b) in enumerate(layers):
        h = h @ W.T.astype(np.float64) + b.astype(np.float64)
        if index < len(layers) - 1:
            max_abs_preact = max(max_abs_preact, float(np.max(np.abs(h))))
            h = np.polynomial.polynomial.polyval(h, coeffs)
    return h[:, 0], max_abs_preact


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _split(X_train, y_train, seed):
    """The exact train/validation split train_one_run uses for this seed."""
    return train_test_split(X_train, y_train, test_size=rr.VALIDATION_FRACTION,
                            random_state=seed, stratify=y_train)


def train_aat(X_train, y_train, seed, coeffs, init, lam, reference_state, device,
              max_epochs=None, lr=None):
    """Approximation-aware training of one configuration.

    Early stopping and the reported score use the validation AUROC of the
    polynomial network. A configuration whose loss stops being finite is
    reported as diverged and never selected.
    """
    settings = dict(TRAIN_SETTINGS[init])
    if max_epochs is not None:
        settings["max_epochs"] = max_epochs
    if lr is not None:
        settings["lr"] = lr
    bound = _domain_bound()
    torch.manual_seed(seed)
    X_tr, X_val, y_tr, y_val = _split(X_train, y_train, seed)

    model = PolyMLP(coeffs, in_dim=X_tr.shape[1]).to(device)
    if init == "finetune":
        model.load_state_dict(reference_state)
    opt = torch.optim.Adam(model.parameters(), lr=settings["lr"], weight_decay=WEIGHT_DECAY)
    pos_weight = torch.tensor([(1 - y_tr.mean()) / y_tr.mean()], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xtr_t = torch.tensor(X_tr, device=device)
    ytr_t = torch.tensor(y_tr, device=device)
    n = len(Xtr_t)

    best = {"val_auroc": -1.0, "state": None, "epoch": None}
    status, bad_epochs, epochs_run = "ok", 0, 0
    started = time.perf_counter()
    for epoch in range(settings["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        finite = True
        for i in range(0, n, BATCH_SIZE_TRAIN):
            idx = perm[i:i + BATCH_SIZE_TRAIN]
            opt.zero_grad()
            logits, preacts = model.forward_with_preactivations(Xtr_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            if lam > 0:
                loss = loss + lam * sum(
                    torch.relu(z.abs() - bound).pow(2).mean() for z in preacts)
            if not torch.isfinite(loss):
                finite = False
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        epochs_run = epoch + 1
        if not finite:
            status = "diverged"
            break
        logits_val, _ = cleartext_polynomial_logits(model, X_val, coeffs)
        if not np.all(np.isfinite(logits_val)):
            status = "diverged"
            break
        val_auroc = roc_auc_score(y_val, _sigmoid(logits_val))
        if val_auroc > best["val_auroc"]:
            best = {"val_auroc": float(val_auroc), "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    info = {"init": init, "lambda": lam, "lr": settings["lr"],
            "max_epochs": settings["max_epochs"], "epochs_run": epochs_run,
            "status": status, "train_wall_s": time.perf_counter() - started}
    if best["state"] is None:
        info.update(status="diverged", val_auroc=None)
        return None, info
    model.load_state_dict(best["state"])
    logits_val, val_max = cleartext_polynomial_logits(model, X_val, coeffs)
    info.update(val_auroc=best["val_auroc"], best_epoch=best["epoch"],
                val_max_abs_preactivation=val_max,
                val_in_domain=bool(val_max <= bound))
    return model, info


def select_configuration(candidates):
    """Pick the best validation AUROC, preferring networks whose validation
    pre-activations stay inside the polynomial's domain. ``candidates`` is a
    list of (model, info); returns (model, info, rule)."""
    usable = [(m, i) for m, i in candidates if m is not None and i["val_auroc"] is not None]
    if not usable:
        raise RuntimeError("every approximation-aware configuration diverged")
    in_domain = [(m, i) for m, i in usable if i["val_in_domain"]]
    pool, rule = (in_domain, "best validation AUROC, in-domain") if in_domain else (
        usable, "best validation AUROC; no configuration stayed in-domain")
    model, info = max(pool, key=lambda pair: pair[1]["val_auroc"])
    return model, info, rule


def _timed_cleartext(model, X, coeffs, batch_size=rr.BATCH_SIZE):
    latencies, logits = [], []
    max_abs = 0.0
    for start in range(0, len(X), batch_size):
        started = time.perf_counter()
        z, batch_max = cleartext_polynomial_logits(model, X[start:start + batch_size], coeffs)
        latencies.append((time.perf_counter() - started) * 1000)
        logits.append(z)
        max_abs = max(max_abs, batch_max)
    return np.concatenate(logits), latencies, max_abs


def _record_cleartext(staging, method, model, coeffs, degree, X_val, y_val, X_test, y_test,
                      replica_id, machine_id, train_seed, evidence, common, checkpoint=None,
                      **extra):
    threshold = rr._threshold_from(_sigmoid(cleartext_polynomial_logits(model, X_val, coeffs)[0]),
                                   y_val)
    logits, latencies, test_max = _timed_cleartext(model, X_test, coeffs)
    probs = _sigmoid(logits)
    auroc = float(roc_auc_score(y_test, probs))
    rr._fill_execution(
        rr._new_run_dir(staging),
        rr._metrics(method, False, False, replica_id, machine_id, auroc, train_seed,
                    evidence_eligible=evidence, polynomial_degree=degree,
                    accuracy=float(accuracy_score(y_test, (probs >= threshold).astype(int))),
                    ece=expected_calibration_error(y_test, probs), threshold=threshold,
                    threshold_source="validation", test_max_abs_preactivation=test_max,
                    **extra),
        latencies, dict(common, method=method, polynomial_degree=degree),
        checkpoint_path=checkpoint, labels=y_test, probabilities=probs,
    )
    return auroc, threshold, probs


def run_m1_replica(data_path, index, runs_dir, state_dir, workers, worker_policy, device,
                   ckks_n=15, degrees=DEGREES, max_test=None, quick=False,
                   machine_id=None, platform_label=None, job=None):
    mode = "full" if (max_test is None and not quick) else "check"
    evidence = mode == "full"
    replica_id = rr._replica_id(index, "full" if evidence else "check")
    replica_state = Path(state_dir) / replica_id
    if (replica_state / DONE_MARKER).is_file():
        print(f"{replica_id}: already complete; skipping")
        return []
    train_seed = 42 + index
    machine_id = machine_id or socket.gethostname()
    platform_label = platform_label or os.environ.get("HEMED_PLATFORM", "unspecified")
    job = job or rr._job_info()

    X_train, X_test, y_train, y_test, _ = load_and_preprocess(data_path, seed=rr.SPLIT_SEED)
    if max_test is not None:
        X_test, y_test = X_test[:max_test], y_test[:max_test]
    _, X_val, _, y_val = _split(X_train, y_train, train_seed)

    replica_state.mkdir(parents=True, exist_ok=True)
    staging = replica_state / "staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(rr._cpus_available())
    try:
        # 1. ReLU reference network (same routine and seed as the campaign).
        started = time.perf_counter()
        reference, ref_metrics = train_one_run(
            X_train, y_train, X_test, y_test, device, train_seed,
            max_epochs=2 if quick else 60)
        reference_wall = time.perf_counter() - started
        reference_state = copy.deepcopy(reference.state_dict())
        ref_ckpt = replica_state / "reference_checkpoint.pt"
        torch.save(reference_state, ref_ckpt)

        # 3. Approximation-aware grid per degree (validation-only selection).
        chosen, grids = {}, {}
        for degree in degrees:
            coeffs, linf, rmse = _coefficients(degree)
            candidates = []
            lambdas = LAMBDAS[:2] if quick else LAMBDAS
            for init in INITS:
                for lam in lambdas:
                    model, info = train_aat(
                        X_train, y_train, train_seed, coeffs, init, lam, reference_state,
                        device, max_epochs=2 if quick else None)
                    print(f"{replica_id} deg{degree} {init:8s} lambda={lam:<6g} "
                          f"status={info['status']} val_auroc={info['val_auroc']} "
                          f"val_max|z|={info.get('val_max_abs_preactivation')}", flush=True)
                    candidates.append((model, info))
            model, info, rule = select_configuration(candidates)
            ckpt = replica_state / f"aat{degree}_checkpoint.pt"
            torch.save(model.state_dict(), ckpt)
            chosen[degree] = (model, info, rule, ckpt, coeffs, linf, rmse)
            grids[degree] = [i for _, i in candidates]
    finally:
        torch.set_num_threads(previous_threads)

    rr._write_json(replica_state / "manifest.json", rr._manifest(
        "train", replica_id, machine_id, job, mode, platform_label,
        input_dim=int(X_train.shape[1]), train_seed=train_seed, split_seed=rr.SPLIT_SEED,
        device=str(device), reference_train_wall_s=reference_wall,
        reference_training_metrics=ref_metrics,
        aat_grid={str(d): grids[d] for d in degrees},
        aat_selection={str(d): {"rule": chosen[d][2], **chosen[d][1]} for d in degrees},
        settings={"lambdas": list(LAMBDAS), "inits": list(INITS),
                  "train_settings": TRAIN_SETTINGS, "weight_decay": WEIGHT_DECAY,
                  "batch_size": BATCH_SIZE_TRAIN, "patience": PATIENCE,
                  "grad_clip": GRAD_CLIP, "domain_bound": _domain_bound(), "quick": quick},
    ))

    common = rr._manifest("inference", replica_id, machine_id, job, mode, platform_label,
                          ckks_n=ckks_n, workers=workers, worker_policy=worker_policy,
                          plaintext_device=str(device), n_test=int(len(y_test)))

    # 1b. Reference network in plaintext (timed like the campaign).
    auroc_plain, plain_lat, plain_probs = rr._evaluate_plaintext(reference, X_test, y_test, device)
    plain_threshold = rr._threshold_from(rr._predict_probabilities(reference, X_val, device), y_val)
    rr._fill_execution(
        rr._new_run_dir(staging),
        rr._metrics("plaintext", False, True, replica_id, machine_id, auroc_plain, train_seed,
                    evidence_eligible=evidence,
                    accuracy=float(accuracy_score(y_test, (plain_probs >= plain_threshold).astype(int))),
                    ece=expected_calibration_error(y_test, plain_probs),
                    threshold=plain_threshold, threshold_source="validation"),
        plain_lat, dict(common, method="plaintext"), checkpoint_path=ref_ckpt,
        labels=y_test, probabilities=plain_probs,
    )

    for degree in degrees:
        model, info, rule, ckpt, coeffs, linf, rmse = chosen[degree]
        # 2. Reference weights with the polynomial swapped in (post-training swap).
        _record_cleartext(staging, f"relu_swap_poly{degree}_cleartext", reference, coeffs,
                          degree, X_val, y_val, X_test, y_test, replica_id, machine_id,
                          train_seed, evidence, common)
        # 4a. Chosen approximation-aware network, cleartext.
        clear_auroc, threshold, clear_probs = _record_cleartext(
            staging, f"aat{degree}_cleartext", model, coeffs, degree, X_val, y_val,
            X_test, y_test, replica_id, machine_id, train_seed, evidence, common,
            checkpoint=ckpt, selection=dict(info, rule=rule))
        # 4b. Same network under CKKS.
        run_dir = rr._new_run_dir(staging)
        result = rr._run_he(ckpt, data_path, ckks_n, workers, degree=degree,
                            max_test=max_test, decision_threshold=threshold,
                            audit_log_path=run_dir / "audit_log.jsonl")
        latencies = result.get("batch_latencies_ms")
        if not isinstance(latencies, list) or not latencies:
            raise RuntimeError(f"he_aat{degree} returned no batch latencies")
        he_labels = result.get("test_labels")
        if list(map(int, he_labels)) != list(map(int, y_test)):
            raise RuntimeError(f"he_aat{degree} scored a different test set")
        he_probs = np.asarray(result["test_probabilities"])
        details = {key: result[key] for key in rr.HE_DETAIL_KEYS if key in result}
        rr._fill_execution(
            run_dir,
            rr._metrics(f"he_aat{degree}", True, False, replica_id, machine_id,
                        result["auroc"], train_seed, evidence_eligible=evidence,
                        polynomial_degree=degree, cleartext_polynomial_auroc=clear_auroc,
                        max_abs_probability_diff_vs_cleartext=float(
                            np.max(np.abs(he_probs - clear_probs))),
                        selection=dict(info, rule=rule), **details),
            latencies, dict(common, method=f"he_aat{degree}", polynomial_degree=degree),
            labels=he_labels, probabilities=he_probs,
        )

    runs_dir = Path(runs_dir) if evidence else Path(runs_dir).with_name(
        Path(runs_dir).name + "_check")
    committed = rr._commit_staged(staging, runs_dir)
    rr._write_json(replica_state / DONE_MARKER, {
        "replica_id": replica_id, "runs": [p.name for p in committed],
        "job_id": job["job_id"], "finished_at": time.time()})
    return committed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--replica-index", type=int, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs_m1"))
    parser.add_argument("--state-dir", type=Path, default=Path("m1_state"))
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--ckks-n", type=int, choices=(14, 15), default=15)
    parser.add_argument("--degrees", type=int, nargs="+", default=list(DEGREES))
    parser.add_argument("--max-test", type=int, default=None,
                        help="check only: limit the encrypted test records (not evidence)")
    parser.add_argument("--quick", action="store_true",
                        help="check only: 2 epochs and 2 penalty values (not evidence)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    slurm_cpus = rr._slurm_cpus()
    if slurm_cpus and rr._affinity_cpus() > slurm_cpus:
        raise RuntimeError("process is not pinned to its Slurm allocation; "
                           "run through slurm/m1_replica.sbatch (resource lock)")
    if args.ckks_n == 14 and 7 in args.degrees:
        raise ValueError("n=2^14 only fits the degree-3 circuit")
    workers, policy = rr.resolve_workers(args.workers)
    rr._DATASET.update(data_path=str(args.data), data_sha256=rr._file_sha256(args.data))
    device = torch.device("cpu")
    rr._GUARD = rr._MemoryGuard(rr._memory_limit_bytes())
    rr._GUARD.start()
    try:
        created = run_m1_replica(args.data, args.replica_index, args.runs_dir, args.state_dir,
                                 workers, policy, device, ckks_n=args.ckks_n,
                                 degrees=tuple(args.degrees), max_test=args.max_test,
                                 quick=args.quick)
    finally:
        rr._GUARD.stop()
    print(f"replica {args.replica_index}: {len(created)} executions committed")


if __name__ == "__main__":
    main()
