"""Run traceable plaintext and CKKS replications on Slurm, OpenPBS or a plain host.

Training state is stored outside ``runs/`` so the strict result aggregator sees
only complete execution directories. Production inference measures plaintext
and HE on the same CPU node, preserving the HEPI pairing contract.

Each replica's executions are staged under ``<state-dir>/<replica>/staging``
and moved into ``runs/`` only after all three (plaintext, degree 7, degree 3)
finish, so an interrupted job never leaves a half-paired replica behind. A
completed replica is skipped on re-submission, which makes array jobs and
preemptible hosts (e.g. Vast.ai) safe to restart.

Decision thresholds are always chosen on the validation split of the
replica's own training seed, never on the test labels. For HE, the threshold
comes from the same network evaluated in cleartext with the same polynomial
activation, which is the function the CKKS circuit approximates.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import signal
import socket
import sys
import threading
import time
import uuid
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.datagen.preprocessing import load_and_preprocess
from src.models import ClinicalMLP
from src.train_plaintext import expected_calibration_error, train_one_run


SPLIT_SEED = 42
LAMBDA_BITS = 128
BATCH_SIZE = 512
SMOKE_TRAIN_SIZE = 256
SMOKE_TEST_SIZE = 512
PILOT_TEST_SIZE = 512
VALIDATION_FRACTION = 0.10  # must match train_one_run
THRESHOLD_GRID = np.linspace(0.01, 0.99, 197)  # same grid as train_plaintext.py
DONE_MARKER = "inference_done.json"
# Per-worker RAM at n=2^15, extrapolated from a measured 1.9 GB/worker at
# n=2^14 (ciphertexts ~2.7x larger at n=2^15).
# This is an estimate; run --pilot once and adjust --gb-per-worker from the
# measured cgroup peak recorded in the pilot manifest.
DEFAULT_GB_PER_WORKER = 5.0
RESERVED_GB = 6.0
HE_DETAIL_KEYS = (
    "accuracy", "ece", "threshold", "threshold_source", "n_test", "n_workers",
    "latency_ms_per_record", "latency_ms_per_real_record", "batch_records",
    "encrypt_ms_per_batch", "encrypt_records_per_s", "input_ciphertext_bytes",
    "input_bytes_per_batch", "chebyshev_linf", "chebyshev_rmse", "audit_entries",
    "audit_commit_ms", "audit_chain_verified", "audit_tamper_detected",
)


# --------------------------------------------------------------------------
# Host and scheduler introspection (recorded, never assumed)
# --------------------------------------------------------------------------

def _job_info(explicit_job_id=None):
    env = os.environ
    if env.get("SLURM_JOB_ID"):
        job_id = env["SLURM_JOB_ID"]
        if env.get("SLURM_ARRAY_JOB_ID") and env.get("SLURM_ARRAY_TASK_ID"):
            job_id = f"{env['SLURM_ARRAY_JOB_ID']}_{env['SLURM_ARRAY_TASK_ID']}"
        info = {
            "scheduler": "slurm",
            "job_id": job_id,
            "array_index": env.get("SLURM_ARRAY_TASK_ID"),
            "partition": env.get("SLURM_JOB_PARTITION"),
            "node": env.get("SLURMD_NODENAME"),
            "cpus_requested": env.get("SLURM_CPUS_PER_TASK"),
            "mem_requested_mb": env.get("SLURM_MEM_PER_NODE"),
        }
    elif env.get("PBS_JOBID"):
        info = {
            "scheduler": "openpbs",
            "job_id": env["PBS_JOBID"],
            "array_index": env.get("PBS_ARRAY_INDEX"),
            "partition": env.get("PBS_QUEUE"),
            "node": None,
        }
    else:
        info = {"scheduler": None, "job_id": None, "array_index": None,
                "partition": None, "node": None}
    if explicit_job_id:
        info["job_id"] = explicit_job_id
    return info


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _cgroup_file(controller, name):
    """Path of a cgroup control file for this process (v2 first, then v1)."""
    entries = _read_text("/proc/self/cgroup")
    if not entries:
        return None
    for line in entries.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel = parts
        if controllers == "":
            candidate = Path("/sys/fs/cgroup") / rel.lstrip("/") / name
        elif controller in controllers.split(","):
            candidate = Path("/sys/fs/cgroup") / controllers / rel.lstrip("/") / name
        else:
            continue
        if candidate.exists():
            return candidate
    return None


def _cpu_model():
    text = _read_text("/proc/cpuinfo") or ""
    for line in text.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _slurm_cpus():
    """CPUs Slurm allocated to this job (None outside Slurm)."""
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        value = os.environ.get(var, "")
        if value.isdigit():
            return int(value)
    return None


def _slurm_memory_bytes():
    """Memory Slurm allocated to this job (None outside Slurm). Values are MB."""
    per_node = os.environ.get("SLURM_MEM_PER_NODE", "")
    if per_node.isdigit():
        return int(per_node) * 1024 ** 2
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU", "")
    cpus = _slurm_cpus()
    if per_cpu.isdigit() and cpus:
        return int(per_cpu) * 1024 ** 2 * cpus
    return None


def _affinity_cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def _cpus_available():
    # Some clusters (e.g. CENAPAD-UFC Apollo) do not confine jobs with cgroups:
    # the process then sees the whole node. Never use more than Slurm allocated.
    cpus = _affinity_cpus()
    slurm = _slurm_cpus()
    if slurm:
        cpus = min(cpus, slurm)
    quota_file = _cgroup_file("cpu", "cpu.max")
    if quota_file:
        quota, period = (_read_text(quota_file) or "max 100000").split()
        if quota != "max":
            cpus = min(cpus, max(1, int(int(quota) / int(period))))
    else:
        quota = _read_text(_cgroup_file("cpu", "cpu.cfs_quota_us") or "/nonexistent")
        period = _read_text(_cgroup_file("cpu", "cpu.cfs_period_us") or "/nonexistent")
        if quota and period and int(quota) > 0:
            cpus = min(cpus, max(1, int(int(quota) / int(period))))
    return cpus


def _physical_cores_available():
    """Distinct physical cores behind the CPUs this process may use (SMT-aware)."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    slurm = _slurm_cpus()
    if slurm and _affinity_cpus() > slurm:
        return None  # unconfined job: affinity is the whole node, not our share
    cores = set()
    for cpu in os.sched_getaffinity(0):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = _read_text(topology / "physical_package_id")
        core = _read_text(topology / "core_id")
        if package is None or core is None:
            return None
        cores.add((package, core))
    return len(cores)


def _memory_limit_bytes():
    limits = []
    meminfo = _read_text("/proc/meminfo") or ""
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            limits.append(int(line.split()[1]) * 1024)
    for name in ("memory.max", "memory.limit_in_bytes"):
        path = _cgroup_file("memory", name)
        value = _read_text(path) if path else None
        if value and value != "max" and int(value) < 2 ** 60:
            limits.append(int(value))
    slurm = _slurm_memory_bytes()
    if slurm:
        limits.append(slurm)
    return min(limits) if limits else None


def _process_tree_pss_bytes(root_pid):
    """Proportional set size of root_pid and all descendants (shared pages split)."""
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        stat = _read_text(f"/proc/{entry}/stat")
        if not stat:
            continue
        try:
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    total, stack = 0, [root_pid]
    while stack:
        pid = stack.pop()
        stack.extend(children.get(pid, []))
        rollup = _read_text(f"/proc/{pid}/smaps_rollup") or ""
        for line in rollup.splitlines():
            if line.startswith("Pss:"):
                total += int(line.split()[1]) * 1024
                break
    return total


class _MemoryGuard(threading.Thread):
    """Samples the job's memory and stops the job before it exceeds its allocation.

    Needed where the scheduler does not enforce memory limits: exceeding the
    requested --mem would take memory from other users on a shared node.
    """

    def __init__(self, limit_bytes, interval_s=2.0, fraction=0.90):
        super().__init__(daemon=True)
        self.limit_bytes = limit_bytes
        self.interval_s = interval_s
        self.fraction = fraction
        self.peak_bytes = 0
        self._stop_event = threading.Event()

    def run(self):
        pid = os.getpid()
        while not self._stop_event.wait(self.interval_s):
            current = _process_tree_pss_bytes(pid)
            self.peak_bytes = max(self.peak_bytes, current)
            if self.limit_bytes and current > self.fraction * self.limit_bytes:
                print(f"MemoryGuard: job memory {current / 1e9:.1f} GB exceeds "
                      f"{self.fraction:.0%} of the {self.limit_bytes / 1e9:.1f} GB "
                      "allocation; stopping the job to stay within it.",
                      file=sys.stderr, flush=True)
                os.killpg(os.getpgid(0), signal.SIGTERM)
                return

    def stop(self):
        self._stop_event.set()


_GUARD = None


def _memory_usage():
    """Peak memory as observable from inside the job (bytes; None if unknown)."""
    peak_path = _cgroup_file("memory", "memory.peak") or _cgroup_file(
        "memory", "memory.max_usage_in_bytes")
    peak = _read_text(peak_path) if peak_path else None
    return {
        # Sum of PSS over this process and all workers, sampled every few seconds.
        "process_tree_pss_peak_bytes": _GUARD.peak_bytes if _GUARD else None,
        # Whole cgroup (job or container) since its creation; includes all workers.
        # Meaningless where the scheduler does not create a job cgroup.
        "cgroup_memory_peak_bytes": int(peak) if peak and peak.isdigit() else None,
        # Largest single process (Linux reports KiB).
        "max_rss_self_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "max_rss_largest_child_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
    }


def _package_versions():
    versions = {"python": platform.python_version()}
    for package in ("torch", "tenseal", "numpy", "scikit-learn", "scipy", "pandas"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _host_info():
    return {
        "hostname": socket.gethostname(),
        "cpu_model": _cpu_model(),
        "cpus_available": _cpus_available(),
        # With SMT on, Slurm CPUs are hardware threads; report the cores too.
        "physical_cores_available": _physical_cores_available(),
        "slurm_cpus": _slurm_cpus(),
        "slurm_memory_bytes": _slurm_memory_bytes(),
        "scheduler_confines_cpus": (_affinity_cpus() <= _slurm_cpus()) if _slurm_cpus() else None,
        "memory_limit_bytes": _memory_limit_bytes(),
        "torch_threads": torch.get_num_threads(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "kernel": platform.release(),
        "versions": _package_versions(),
    }


def resolve_workers(requested, gb_per_worker=DEFAULT_GB_PER_WORKER):
    """Return (workers, policy). 'auto' caps CPU count by the RAM estimate."""
    if str(requested) != "auto":
        workers = int(requested)
        if workers <= 0:
            raise ValueError("workers must be positive")
        cpus = _cpus_available()
        if workers > cpus:
            raise ValueError(
                f"workers={workers} exceeds the {cpus} CPUs allocated to this job; "
                "refusing to oversubscribe")
        return workers, {"policy": "explicit"}
    cpus = _cpus_available()
    memory = _memory_limit_bytes()
    by_memory = cpus
    if memory:
        by_memory = max(1, int((memory / 1e9 - RESERVED_GB) // gb_per_worker))
    workers = max(1, min(cpus, by_memory))
    return workers, {
        "policy": "auto",
        "cpus_available": cpus,
        "memory_limit_bytes": memory,
        "gb_per_worker_estimate": gb_per_worker,
        "reserved_gb": RESERVED_GB,
    }


# --------------------------------------------------------------------------
# Artifact writing
# --------------------------------------------------------------------------

def _write_json(path, payload):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)


def _write_latencies(path, latencies):
    if not latencies:
        raise RuntimeError("A real execution produced no latency samples")
    with path.open("w", encoding="utf-8") as stream:
        for batch_index, latency_ms in enumerate(latencies):
            stream.write(json.dumps({
                "batch_index": batch_index,
                "latency_ms": float(latency_ms),
            }) + "\n")


def _write_predictions(path, labels, probabilities):
    with path.open("w", encoding="utf-8") as stream:
        stream.write("test_index,label,probability\n")
        for index, (label, probability) in enumerate(zip(labels, probabilities)):
            stream.write(f"{index},{int(label)},{float(probability):.10f}\n")


def _new_run_dir(root):
    run_dir = Path(root) / str(uuid.uuid4())
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _fill_execution(run_dir, metrics, latencies, manifest, checkpoint_path=None,
                    labels=None, probabilities=None):
    manifest = dict(manifest, finished_at=time.time(), memory=_memory_usage())
    _write_json(run_dir / "metrics.json", metrics)
    _write_latencies(run_dir / "latency.jsonl", latencies)
    _write_json(run_dir / "manifest.json", manifest)
    if probabilities is not None:
        _write_predictions(run_dir / "predictions.csv", labels, probabilities)
    if checkpoint_path is not None:
        shutil.copy2(checkpoint_path, run_dir / "checkpoint.pt")
    return run_dir


def _commit_staged(staging, runs_dir):
    """Move every staged execution into runs/ only once all of them exist."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    committed = []
    for run_dir in sorted(path for path in staging.iterdir() if path.is_dir()):
        target = runs_dir / run_dir.name
        shutil.move(str(run_dir), str(target))
        committed.append(target)
    shutil.rmtree(staging)
    return committed


# Input cohort of the current run (path + SHA-256), recorded in every manifest so
# synthetic and real-data (PhysioNet 2012) executions can never be confused.
_DATASET = {"data_path": None, "data_sha256": None}


def _file_sha256(path):
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _manifest(step, replica_id, machine_id, job, mode, platform_label, **extra):
    payload = {
        "dataset": dict(_DATASET),
        "platform": platform_label,
        "host": _host_info(),
        "scheduler": job["scheduler"],
        "job_id": job["job_id"],
        "array_index": job["array_index"],
        "partition": job["partition"],
        "node": job["node"],
        "step": step,
        "replica_id": replica_id,
        "machine_id": machine_id,
        "mode": mode,
        "smoke_test": mode == "smoke",
        "evidence_eligible": mode == "full",
    }
    payload.update(extra)
    return payload


def _metrics(method, is_he, is_plaintext, replica_id, machine_id, auroc,
             train_seed, evidence_eligible, **extra):
    payload = {
        "method": method,
        "is_he": is_he,
        "is_plaintext": is_plaintext,
        "replica_id": replica_id,
        "machine_id": machine_id,
        "auroc": float(auroc),
        "lambda_bits": LAMBDA_BITS,
        "train_seed": train_seed,
        "split_seed": SPLIT_SEED,
        "evidence_eligible": evidence_eligible,
    }
    payload.update(extra)
    return payload


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def _validation_split(X_train, y_train, train_seed):
    """Reproduce the exact validation split train_one_run used for this seed."""
    _, X_val, _, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_FRACTION,
        random_state=train_seed, stratify=y_train,
    )
    return X_val, y_val


def _threshold_from(probabilities, labels):
    accuracies = [accuracy_score(labels, (probabilities >= t).astype(int)) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(accuracies))])


def _predict_probabilities(model, X, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, device=device))
    return torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)


def _polynomial_probabilities(model, X, degree):
    """Cleartext forward pass with the Chebyshev activation the CKKS circuit uses."""
    from src.he_inference import fit_chebyshev_relu

    coeffs, _, _ = fit_chebyshev_relu(degree)
    layers = model.layer_weights()
    h = np.asarray(X, dtype=np.float64)
    for index, (W, b) in enumerate(layers):
        h = h @ W.T.astype(np.float64) + b.astype(np.float64)
        if index < len(layers) - 1:
            h = np.polynomial.polynomial.polyval(h, coeffs)
    return 1.0 / (1.0 + np.exp(-h[:, 0]))


def _evaluate_plaintext(model, X_test, y_test, device, batch_size=BATCH_SIZE):
    """Measure plaintext batches; return AUROC, per-batch latency and probabilities."""
    model.eval()
    probabilities = []
    latencies = []
    with torch.no_grad():
        for start in range(0, len(X_test), batch_size):
            batch = torch.tensor(X_test[start:start + batch_size], device=device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            logits = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000)
            probabilities.append(torch.sigmoid(logits).detach().cpu().numpy().reshape(-1))
    probabilities = np.concatenate(probabilities)
    return float(roc_auc_score(y_test, probabilities)), latencies, probabilities


def _run_he(model_path, data_path, ckks_n, workers, degree, max_test=None, **he_kwargs):
    """Create a fresh CKKS context/key pair and execute one HE configuration."""
    try:
        if degree == 7:
            from src.he_inference import run_he_eval

            return run_he_eval(model_path, data_path, ckks_n, workers, max_test, None, **he_kwargs)
        if degree == 3:
            from src.lee_baseline_he import run_lee_proxy

            return run_lee_proxy(model_path, data_path, ckks_n, workers, max_test, None, **he_kwargs)
    except ModuleNotFoundError as error:
        if error.name == "tenseal":
            raise RuntimeError(
                "TenSEAL is required for real CKKS runs; install requirements.txt first"
            ) from error
        raise
    raise ValueError(f"Unsupported HE polynomial degree: {degree}")


def _run_ckks_io_smoke(probabilities, labels):
    """Exercise real, shallow CKKS I/O at n=2^13; not full-network inference."""
    try:
        import tenseal as ts
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "TenSEAL is required for the CKKS smoke test; install requirements.txt first"
        ) from error

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[40, 20, 40],
    )
    context.global_scale = 2 ** 20
    started = time.perf_counter()
    encrypted = ts.ckks_vector(context, probabilities.tolist())
    decrypted = np.asarray((encrypted * 1.0).decrypt())[:len(probabilities)]
    latency_ms = (time.perf_counter() - started) * 1000
    return {
        "auroc": float(roc_auc_score(labels, decrypted)),
        "batch_latencies_ms": [latency_ms],
    }


# --------------------------------------------------------------------------
# Replica orchestration
# --------------------------------------------------------------------------

def _mode(smoke_test, pilot):
    if smoke_test and pilot:
        raise ValueError("--smoke-test and --pilot are mutually exclusive")
    return "smoke" if smoke_test else "pilot" if pilot else "full"


def _replica_id(index, mode):
    prefix = "" if mode == "full" else f"{mode}-"
    return f"{prefix}replica-{index:03d}"


def _replica_indices(n_runs, replica_index, mode):
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")
    if mode != "full":
        return [0]
    if replica_index is not None:
        if replica_index < 0 or replica_index >= n_runs:
            raise ValueError("replica_index must be in the range [0, n_runs)")
        return [replica_index]
    return list(range(n_runs))


def _smoke_slice(X_train, X_test, y_train, y_test):
    X_train = X_train[:SMOKE_TRAIN_SIZE]
    y_train = y_train[:SMOKE_TRAIN_SIZE]
    X_test = X_test[:SMOKE_TEST_SIZE]
    y_test = y_test[:SMOKE_TEST_SIZE]
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise RuntimeError("Smoke-test slices must contain both outcome classes")
    return X_train, X_test, y_train, y_test


def _train_replica(X_train, X_test, y_train, y_test, state_dir, index, device,
                   machine_id, job, mode, platform_label):
    train_seed = 42 + index
    replica_id = _replica_id(index, mode)
    max_epochs = 1 if mode == "smoke" else 60
    # Use every allocated core while training (HPC CPU-efficiency policy), then
    # restore the single-thread setting used for the plaintext latency timing.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(_cpus_available())
    started = time.perf_counter()
    try:
        model, train_metrics = train_one_run(
            X_train, y_train, X_test, y_test, device, train_seed,
            max_epochs=max_epochs,
        )
    finally:
        torch.set_num_threads(previous_threads)
    replica_state = state_dir / replica_id
    replica_state.mkdir(parents=True, exist_ok=True)
    checkpoint_path = replica_state / "checkpoint.pt"
    torch.save(model.state_dict(), checkpoint_path)
    _write_json(
        replica_state / "manifest.json",
        _manifest(
            "train", replica_id, machine_id, job, mode, platform_label,
            input_dim=int(X_train.shape[1]),
            train_seed=train_seed,
            split_seed=SPLIT_SEED,
            max_epochs=max_epochs,
            device=str(device),
            train_wall_s=time.perf_counter() - started,
            training_metrics=train_metrics,
        ),
    )
    return model, checkpoint_path, replica_id, train_seed


def _load_replica(state_dir, index, device, mode):
    replica_id = _replica_id(index, mode)
    replica_state = state_dir / replica_id
    checkpoint_path = replica_state / "checkpoint.pt"
    manifest_path = replica_state / "manifest.json"
    if not checkpoint_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing trained state for {replica_id}; run --step train before inference"
        )
    with manifest_path.open(encoding="utf-8") as stream:
        training_manifest = json.load(stream)
    model = ClinicalMLP(in_dim=int(training_manifest["input_dim"]))
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model, checkpoint_path, replica_id, 42 + index


def _run_inference_replica(model, checkpoint_path, replica_id, train_seed,
                           X_train, y_train, X_test, y_test, data_path, runs_dir,
                           state_dir, device, ckks_n, workers, worker_policy,
                           machine_id, job, mode, platform_label):
    replica_state = state_dir / replica_id
    staging = replica_state / "staging"
    if staging.exists():
        shutil.rmtree(staging)  # leftovers of an interrupted attempt
    staging.mkdir(parents=True)

    max_test = PILOT_TEST_SIZE if mode == "pilot" else None
    if max_test is not None:
        X_test, y_test = X_test[:max_test], y_test[:max_test]
    X_val, y_val = _validation_split(X_train, y_train, train_seed)
    evidence = mode == "full"

    auroc_plain, plaintext_latencies, plain_probs = _evaluate_plaintext(
        model, X_test, y_test, device, batch_size=BATCH_SIZE
    )
    plain_threshold = _threshold_from(_predict_probabilities(model, X_val, device), y_val)
    common_manifest = _manifest(
        "inference", replica_id, machine_id, job, mode, platform_label,
        ckks_n=13 if mode == "smoke" else ckks_n,
        workers=workers,
        worker_policy=worker_policy,
        plaintext_device=str(device),
        n_test=int(len(y_test)),
    )
    plain_method = "smoke_plaintext" if mode == "smoke" else "plaintext"
    _fill_execution(
        _new_run_dir(staging),
        _metrics(
            plain_method, False, True, replica_id, machine_id, auroc_plain, train_seed,
            evidence_eligible=evidence,
            accuracy=float(accuracy_score(y_test, (plain_probs >= plain_threshold).astype(int))),
            ece=expected_calibration_error(y_test, plain_probs),
            threshold=plain_threshold,
            threshold_source="validation",
        ),
        plaintext_latencies,
        dict(common_manifest, method=plain_method),
        checkpoint_path=checkpoint_path,
        labels=y_test, probabilities=plain_probs,
    )

    if mode == "smoke":
        result = _run_ckks_io_smoke(plain_probs, y_test)
        scope = "CKKS I/O smoke only; not full-network HE inference"
        _fill_execution(
            _new_run_dir(staging),
            _metrics(
                "smoke_ckks_io", True, False, replica_id, machine_id,
                result["auroc"], train_seed, evidence_eligible=False,
            ),
            result["batch_latencies_ms"],
            dict(common_manifest, method="smoke_ckks_io", scope=scope),
        )
    else:
        for method, degree in (("he_medinfer", 7), ("he_degree3", 3)):
            # n=2^14 only fits the degree-3 circuit (he_inference.PARAM_SETS), so
            # the cleartext surrogate must use the degree the circuit really runs.
            circuit_degree = 3 if ckks_n == 14 else degree
            threshold = _threshold_from(
                _polynomial_probabilities(model, X_val, circuit_degree), y_val)
            cleartext_poly_auroc = float(roc_auc_score(
                y_test, _polynomial_probabilities(model, X_test, circuit_degree)))
            run_dir = _new_run_dir(staging)
            result = _run_he(
                checkpoint_path, data_path, ckks_n, workers,
                degree=degree, max_test=max_test,
                decision_threshold=threshold,
                audit_log_path=run_dir / "audit_log.jsonl",
            )
            latencies = result.get("batch_latencies_ms")
            if not isinstance(latencies, list) or not latencies:
                raise RuntimeError(f"{method} returned no real batch latencies")
            he_labels = result.get("test_labels")
            if he_labels is not None and list(map(int, he_labels)) != list(map(int, y_test)):
                raise RuntimeError(f"{method} scored a different test set than plaintext")
            details = {key: result[key] for key in HE_DETAIL_KEYS if key in result}
            _fill_execution(
                run_dir,
                _metrics(
                    method, True, False, replica_id, machine_id,
                    result["auroc"], train_seed, evidence_eligible=evidence,
                    polynomial_degree=circuit_degree,
                    cleartext_polynomial_auroc=cleartext_poly_auroc,
                    **details,
                ),
                latencies,
                dict(common_manifest, method=method, polynomial_degree=circuit_degree),
                labels=he_labels, probabilities=result.get("test_probabilities"),
            )

    committed = _commit_staged(staging, runs_dir)
    _write_json(replica_state / DONE_MARKER, {
        "replica_id": replica_id,
        "runs": [path.name for path in committed],
        "job_id": job["job_id"],
        "finished_at": time.time(),
    })
    return committed


def run_replications(data_path, runs_dir, n_runs=10, device="cuda:0", ckks_n=15,
                     workers=8, machine_id=None, state_dir=Path("replication_state"),
                     step="all", replica_index=None, smoke_test=False, job_id=None,
                     pilot=False, platform_label=None, skip_completed=True,
                     gb_per_worker=DEFAULT_GB_PER_WORKER):
    """Train and/or infer traceable replicas according to the selected phase."""
    slurm_cpus = _slurm_cpus()
    if slurm_cpus and _affinity_cpus() > slurm_cpus:
        # Apollo does not confine jobs; slurm/_resource_lock.sh must have pinned
        # this process to its allocation before Python starts.
        raise RuntimeError(
            f"job can use {_affinity_cpus()} CPUs but Slurm allocated {slurm_cpus}; "
            "run through the slurm/*.sbatch scripts (resource lock) instead")

    if step not in {"all", "train", "inference"}:
        raise ValueError("step must be one of: all, train, inference")
    if ckks_n not in (14, 15):
        raise ValueError("ckks_n must be 14 or 15 for full-network inference")
    mode = _mode(smoke_test, pilot)
    indices = _replica_indices(n_runs, replica_index, mode)
    workers, worker_policy = resolve_workers(workers, gb_per_worker)

    runs_dir = Path(runs_dir)
    state_dir = Path(state_dir)
    _DATASET.update(data_path=str(data_path), data_sha256=_file_sha256(data_path))
    machine_id = machine_id or socket.gethostname()
    platform_label = platform_label or os.environ.get("HEMED_PLATFORM", "unspecified")
    job = _job_info(job_id)
    torch_device = torch.device(
        device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    X_train, X_test, y_train, y_test, _ = load_and_preprocess(
        data_path, seed=SPLIT_SEED
    )
    if mode == "smoke":
        X_train, X_test, y_train, y_test = _smoke_slice(
            X_train, X_test, y_train, y_test
        )

    global _GUARD
    _GUARD = _MemoryGuard(_memory_limit_bytes())
    _GUARD.start()
    created = []
    try:
        for index in indices:
            replica_id = _replica_id(index, mode)
            done = state_dir / replica_id / DONE_MARKER
            if step != "train" and skip_completed and done.is_file():
                print(f"{replica_id}: already complete ({done}); skipping")
                continue

            checkpoint = state_dir / replica_id / "checkpoint.pt"
            if step == "train" or (step == "all" and not checkpoint.is_file()):
                model, checkpoint_path, replica_id, train_seed = _train_replica(
                    X_train, X_test, y_train, y_test, state_dir, index,
                    torch_device, machine_id, job, mode, platform_label,
                )
            else:
                model, checkpoint_path, replica_id, train_seed = _load_replica(
                    state_dir, index, torch_device, mode
                )

            if step in {"all", "inference"}:
                created.extend(_run_inference_replica(
                    model, checkpoint_path, replica_id, train_seed,
                    X_train, y_train, X_test, y_test, data_path, runs_dir, state_dir,
                    torch_device, ckks_n, workers, worker_policy, machine_id, job,
                    mode, platform_label,
                ))
    finally:
        _GUARD.stop()
    return created


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run modular, traceable plaintext and CKKS replications."
    )
    parser.add_argument("--data", default="data/cohort.csv")
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--replica-index", type=int, default=None)
    parser.add_argument("--step", choices=("all", "train", "inference"), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test", action="store_true",
                      help="environment check: 1 epoch, shallow CKKS I/O at n=2^13")
    mode.add_argument("--pilot", action="store_true",
                      help="sizing run: 1 replica, full n=2^15 network on 512 test records")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ckks-n", type=int, choices=(14, 15), default=15)
    parser.add_argument("--workers", default="auto",
                        help="worker processes for HE, or 'auto' (CPU count capped by RAM)")
    parser.add_argument("--gb-per-worker", type=float, default=DEFAULT_GB_PER_WORKER)
    parser.add_argument("--machine-id", default=None)
    parser.add_argument("--platform", default=None,
                        help="free-text label stored in manifests, e.g. cenapad-cpuq or vast.ai")
    parser.add_argument("--no-skip-completed", action="store_true",
                        help="re-run replicas that already have an inference_done marker")
    return parser.parse_args()


def main():
    args = _parse_args()
    mode = _mode(args.smoke_test, args.pilot)
    default_runs = {"smoke": "smoke_runs", "pilot": "pilot_runs", "full": "runs"}[mode]
    default_state = {"smoke": "smoke_replication_state", "pilot": "pilot_replication_state",
                     "full": "replication_state"}[mode]
    created = run_replications(
        args.data,
        args.runs_dir or Path(default_runs),
        n_runs=args.n_runs,
        device=args.device,
        ckks_n=args.ckks_n,
        workers=args.workers,
        machine_id=args.machine_id,
        state_dir=args.state_dir or Path(default_state),
        step=args.step,
        replica_index=args.replica_index,
        smoke_test=args.smoke_test,
        pilot=args.pilot,
        platform_label=args.platform,
        skip_completed=not args.no_skip_completed,
        gb_per_worker=args.gb_per_worker,
    )
    print(
        f"Step {args.step} ({mode}) completed; created {len(created)} execution "
        f"directories in {args.runs_dir or default_runs}"
    )


if __name__ == "__main__":
    main()
