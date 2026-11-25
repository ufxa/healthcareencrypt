"""Homomorphic logistic-regression baseline for HE-MedInfer (Article 14).

Answers the reviewer question "why an MLP?": the synthetic outcome is drawn
from a logistic model over the severity scores (src/datagen/cohort_generator.py),
so a logistic regression is the natural baseline, and its encrypted circuit is
a single ciphertext-plaintext weighted sum.

Circuit and parameters
  - logit = sum_i w_i * Enc(x_i) + b, evaluated on the same batch-in-slots
    layout as the MLP (one ciphertext per feature, 512 records per ciphertext).
  - The sigmoid is applied by the Data Owner after decryption. AUROC is
    invariant to this monotonic map, and accuracy/ECE are computed on the
    decrypted probabilities, exactly as for the MLP (whose output layer is
    also a logit).
  - Depth 1 -> n = 2^13 with coeff_mod_bit_sizes [60, 40, 60] (160 bits, under
    the ~218-bit 128-bit-security budget for this ring degree), scale 2^40.
    No Galois keys (no rotations); TenSEAL generates relinearization keys by
    default, although this circuit never multiplies two ciphertexts.

Training uses the paper's split (seed 42) and the validation split of
replica 0 (seed 42, 10% of train) for the decision threshold, so results pair
with the campaign's replica-000 plaintext/HE runs. Logistic regression with
lbfgs is deterministic, so repetitions vary latency only; AUROC is reported
once (and checked to be stable across repetitions).

Unlike the campaign's latency (encrypt + evaluate + decrypt under one timer),
each stage is timed separately here, and the total is also reported under the
campaign's definition for comparability. The evaluation is single-process.

    python -m src.he_logreg --data data/cohort.csv --repeats 10 \
        --out logreg_he/he_logreg.json --audit-log logreg_he/audit.jsonl
"""
import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import tenseal as ts
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.datagen.preprocessing import load_and_preprocess
from src.experiments.run_replications import (
    THRESHOLD_GRID, VALIDATION_FRACTION, _memory_usage, _package_versions)
from src.metrics.hepi import compute_hepi
from src.train_plaintext import expected_calibration_error

POLY_MODULUS_DEGREE = 8192
COEFF_MOD_BIT_SIZES = [60, 40, 60]
GLOBAL_SCALE = 2 ** 40
MODULUS_BUDGET_128 = 218  # HomomorphicEncryption.org / SEAL table, n = 2^13
LAMBDA_BITS = 128
BATCH_SIZE = 512
SPLIT_SEED = 42


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _threshold_from(probabilities, labels):
    # Same grid and rule as run_replications._threshold_from.
    accuracies = [accuracy_score(labels, (probabilities >= t).astype(int)) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(accuracies))])


def _check_cpu_allocation():
    """Inside Slurm, refuse to run if this process can use more CPUs than allocated."""
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated is None:
        return
    usable = len(os.sched_getaffinity(0))
    if usable > int(allocated):
        raise SystemExit(f"can use {usable} CPUs but only {allocated} allocated; refusing to run")


def build_context():
    assert sum(COEFF_MOD_BIT_SIZES) <= MODULUS_BUDGET_128
    started = time.perf_counter()
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=POLY_MODULUS_DEGREE,
                     coeff_mod_bit_sizes=COEFF_MOD_BIT_SIZES)
    ctx.global_scale = GLOBAL_SCALE
    keygen_ms = (time.perf_counter() - started) * 1000
    keys = {
        "keygen_ms": keygen_ms,
        "public_context_bytes": len(ctx.serialize(save_secret_key=False)),
        "has_relin_keys": ctx.has_relin_keys(),
        "has_galois_keys": ctx.has_galois_keys(),
    }
    return ctx, keys


def train_logreg(X_train, y_train):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_FRACTION,
        random_state=SPLIT_SEED, stratify=y_train)
    clf = LogisticRegression(max_iter=5000).fit(X_fit, y_fit)
    threshold = _threshold_from(clf.predict_proba(X_val)[:, 1], y_val)
    return clf, threshold


def _batches(n):
    for start in range(0, n, BATCH_SIZE):
        yield start, min(start + BATCH_SIZE, n)


def _padded(X, start, end):
    Xb = X[start:end]
    pad = BATCH_SIZE - len(Xb)
    return np.vstack([Xb, np.zeros((pad, Xb.shape[1]), dtype=Xb.dtype)]) if pad else Xb


def plaintext_pass(X, w, b):
    """Cleartext logits and per-batch latency (same padding as the HE pass)."""
    logits = np.zeros(len(X))
    latencies_ms = []
    for start, end in _batches(len(X)):
        Xb = _padded(X, start, end)
        started = time.perf_counter()
        z = Xb @ w + b
        latencies_ms.append((time.perf_counter() - started) * 1000)
        logits[start:end] = z[:end - start]
    return logits, latencies_ms


def he_pass(ctx, X, w, b, audit_log=None):
    logits = np.zeros(len(X))
    per_batch = []
    for start, end in _batches(len(X)):
        Xb = _padded(X, start, end)
        t0 = time.perf_counter()
        enc = [ts.ckks_vector(ctx, Xb[:, i].tolist()) for i in range(Xb.shape[1])]
        t1 = time.perf_counter()
        acc = enc[0] * float(w[0])
        for i in range(1, len(enc)):
            acc += enc[i] * float(w[i])
        acc += float(b)
        t2 = time.perf_counter()
        z = np.array(acc.decrypt())
        t3 = time.perf_counter()
        logits[start:end] = z[:end - start]
        record = {
            "batch_start": start, "batch_records": end - start,
            "encrypt_ms": (t1 - t0) * 1000, "evaluate_ms": (t2 - t1) * 1000,
            "decrypt_ms": (t3 - t2) * 1000, "total_ms": (t3 - t0) * 1000,
        }
        input_cts = [ct.serialize() for ct in enc]
        output_ct = acc.serialize()
        record["input_bytes"] = sum(len(c) for c in input_cts)
        record["output_bytes"] = len(output_ct)
        if audit_log is not None:
            _, record["audit_commit_ms"] = audit_log.append(
                input_cts, [output_ct], batch_start=start, batch_records=end - start)
        per_batch.append(record)
    return logits, per_batch


def _cpu_model():
    # Campaign runs record the CPU model; jobs here may land on another node.
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _mean(values):
    return float(np.mean(values)) if values else None


def run(data_path, repeats, out_path, audit_log_path=None, max_test=None):
    _check_cpu_allocation()
    X_tr, X_te, y_tr, y_te, _ = load_and_preprocess(data_path, seed=SPLIT_SEED)
    if max_test:
        X_te, y_te = X_te[:max_test], y_te[:max_test]
    X_tr = X_tr.astype(np.float64)
    X_te = X_te.astype(np.float64)
    clf, threshold = train_logreg(X_tr, y_tr)
    w, b = clf.coef_[0], float(clf.intercept_[0])

    audit_log = None
    if audit_log_path is not None:
        from src.agents.audit_agent import AuditLog
        Path(audit_log_path).unlink(missing_ok=True)
        audit_log = AuditLog(audit_log_path)

    ctx, keys = build_context()
    repetitions = []
    he_aurocs = []
    he_logits = None
    for r in range(repeats):
        plain_logits, plain_ms = plaintext_pass(X_te, w, b)
        he_logits, he_batches = he_pass(ctx, X_te, w, b, audit_log)
        he_aurocs.append(roc_auc_score(y_te, he_logits))
        total = [rec["total_ms"] for rec in he_batches]
        repetitions.append({
            "repeat": r,
            "plain_latency_ms_per_batch": _mean(plain_ms),
            "he_latency_ms_per_batch": _mean(total),
            "he_latency_ms_per_real_record": float(np.sum(total) / len(X_te)),
            "latency_ratio_vs_plaintext": _mean(total) / _mean(plain_ms),
            "batches": he_batches,
        })
        print(f"repeat {r}: HE {_mean(total):.1f} ms/batch "
              f"(enc {_mean([x['encrypt_ms'] for x in he_batches]):.1f}, "
              f"eval {_mean([x['evaluate_ms'] for x in he_batches]):.1f}, "
              f"dec {_mean([x['decrypt_ms'] for x in he_batches]):.1f}); "
              f"plain {_mean(plain_ms):.4f} ms/batch", flush=True)

    clear_logits = clf.decision_function(X_te)
    clear_auroc = roc_auc_score(y_te, clear_logits)
    he_auroc = he_aurocs[-1]
    he_probs = _sigmoid(he_logits)
    all_batches = [rec for rep in repetitions for rec in rep["batches"]]
    he_ms = _mean([rep["he_latency_ms_per_batch"] for rep in repetitions])
    plain_ms = _mean([rep["plain_latency_ms_per_batch"] for rep in repetitions])

    result = {
        "method": "he_logreg",
        "evidence_eligible": max_test is None,
        "ckks": {"poly_modulus_degree": POLY_MODULUS_DEGREE,
                 "coeff_mod_bit_sizes": COEFF_MOD_BIT_SIZES,
                 "modulus_bits": sum(COEFF_MOD_BIT_SIZES),
                 "modulus_budget_128": MODULUS_BUDGET_128,
                 "global_scale_bits": int(np.log2(GLOBAL_SCALE)),
                 "lambda_bits": LAMBDA_BITS, **keys},
        "model": {"type": "LogisticRegression(lbfgs, C=1.0)", "n_features": int(len(w)),
                  "split_seed": SPLIT_SEED, "validation_fraction": VALIDATION_FRACTION},
        "n_test": int(len(X_te)), "batch_size": BATCH_SIZE, "repeats": repeats,
        "auroc_he": float(he_auroc),
        "auroc_cleartext": float(clear_auroc),
        "auroc_ckks_error": float(abs(he_auroc - clear_auroc)),
        "auroc_spread_across_repeats": float(np.ptp(he_aurocs)),
        "max_abs_logit_error": float(np.max(np.abs(he_logits - clear_logits))),
        "threshold": threshold, "threshold_source": "validation",
        "accuracy_he": float(accuracy_score(y_te, (he_probs >= threshold).astype(int))),
        "ece_he": expected_calibration_error(y_te, he_probs),
        "latency_ms_per_batch_mean": he_ms,
        "latency_ms_per_real_record_mean": _mean([rep["he_latency_ms_per_real_record"] for rep in repetitions]),
        "encrypt_ms_per_batch_mean": _mean([x["encrypt_ms"] for x in all_batches]),
        "evaluate_ms_per_batch_mean": _mean([x["evaluate_ms"] for x in all_batches]),
        "decrypt_ms_per_batch_mean": _mean([x["decrypt_ms"] for x in all_batches]),
        "plain_latency_ms_per_batch_mean": plain_ms,
        "latency_ratio_vs_plaintext_mean": _mean([rep["latency_ratio_vs_plaintext"] for rep in repetitions]),
        "input_bytes_per_batch": all_batches[0]["input_bytes"],
        "output_bytes_per_batch": all_batches[0]["output_bytes"],
        "hepi_default_weights": compute_hepi(LAMBDA_BITS, he_ms, plain_ms, clear_auroc, he_auroc),
        "repetitions": repetitions,
        "host": {"hostname": socket.gethostname(), "machine": platform.machine(),
                 "cpu_model": _cpu_model(),
                 "cpus_usable": len(os.sched_getaffinity(0)),
                 "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                 "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                 "platform_tag": os.environ.get("HEMED_PLATFORM")},
        "versions": _package_versions(),
        "memory": _memory_usage(),
    }
    if audit_log is not None:
        from src.agents.audit_agent import verify_log_consistency
        result["audit_entries"] = audit_log.count
        result["audit_chain_verified"] = verify_log_consistency(audit_log.path)
        result["audit_commit_ms_mean"] = _mean([x["audit_commit_ms"] for x in all_batches])

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=1))
    print(f"AUROC HE={he_auroc:.6f} cleartext={clear_auroc:.6f} "
          f"max|logit err|={result['max_abs_logit_error']:.2e}; "
          f"HE {he_ms:.1f} ms/batch, ratio {result['latency_ratio_vs_plaintext_mean']:.3g}; "
          f"HEPI {result['hepi_default_weights']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/cohort.csv")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", default="logreg_he/he_logreg.json")
    parser.add_argument("--audit-log", default=None)
    parser.add_argument("--max-test", type=int, default=None,
                        help="smoke test only; results are marked evidence_eligible=false")
    args = parser.parse_args()
    run(args.data, args.repeats, args.out, args.audit_log, args.max_test)


if __name__ == "__main__":
    main()
