"""
Audit Agent (AA) — HE-MedInfer
Maintains an append-only, hash-chained audit log of inference events using
cryptographic commitments. Supports HIPAA 45 CFR 164.312(b) audit controls.

Each record commits to the input and output ciphertexts and to the hash of
the previous record, so mutating, deleting, or reordering any past entry
breaks every later link and is detected by ``verify_log_consistency``.
"""
import copy
import hashlib
import json
import random
import time
from pathlib import Path


AUDIT_LOG_PATH = Path("data/results/audit_log.jsonl")
GENESIS_HASH = "0" * 64


def commitment(chunks, timestamp: float) -> str:
    """SHA-256 over one bytes object or an iterable of bytes chunks."""
    h = hashlib.sha256()
    if isinstance(chunks, (bytes, bytearray)):
        chunks = [chunks]
    for chunk in chunks:
        h.update(chunk)
    h.update(str(timestamp).encode())
    return h.hexdigest()


def _entry_hash(record: dict) -> str:
    body = {key: value for key, value in record.items() if key != "entry_hash"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _read_records(log_path: Path):
    with Path(log_path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class AuditLog:
    """Append-only hash chain stored as JSON lines."""

    def __init__(self, log_path: Path = AUDIT_LOG_PATH):
        self.path = Path(log_path)
        self.prev_hash = GENESIS_HASH
        self.count = 0
        if self.path.exists():
            records = _read_records(self.path)
            if records:
                self.prev_hash = records[-1]["entry_hash"]
                self.count = len(records)

    def append(self, ct_chunks, result_chunks, timestamp: float = None, **metadata):
        """Commit one inference event; returns the record and its commit latency (ms)."""
        started = time.perf_counter()
        if timestamp is None:
            timestamp = time.time()
        record = {
            "index": self.count,
            "timestamp": timestamp,
            "input_commitment": commitment(ct_chunks, timestamp),
            "output_commitment": commitment(result_chunks, timestamp),
            "prev_hash": self.prev_hash,
            **metadata,
        }
        record["entry_hash"] = _entry_hash(record)
        commit_ms = (time.perf_counter() - started) * 1000
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        self.prev_hash = record["entry_hash"]
        self.count += 1
        return record, commit_ms


def append_audit_record(ct_bytes: bytes, result_bytes: bytes, timestamp: float = None,
                        log_path: Path = AUDIT_LOG_PATH):
    record, _ = AuditLog(log_path).append(ct_bytes, result_bytes, timestamp)
    return record


def verify_records(records) -> bool:
    """True only if every entry hash is correct and links to its predecessor."""
    prev = GENESIS_HASH
    for index, record in enumerate(records):
        if record.get("index") != index or record.get("prev_hash") != prev:
            return False
        if record.get("entry_hash") != _entry_hash(record):
            return False
        prev = record["entry_hash"]
    return True


def verify_log_consistency(log_path: Path = AUDIT_LOG_PATH) -> bool:
    """Return True if the log exists, is non-empty, and its hash chain is intact."""
    log_path = Path(log_path)
    if not log_path.exists():
        return False
    records = _read_records(log_path)
    return bool(records) and verify_records(records)


def tamper_injection_detected(log_path: Path = AUDIT_LOG_PATH, seed: int = 0) -> bool:
    """Mutate one randomly chosen past entry in memory; True if the chain catches it.

    The log on disk is never modified.
    """
    records = _read_records(log_path)
    if not records:
        return False
    tampered = copy.deepcopy(records)
    victim = random.Random(seed).randrange(len(tampered))
    tampered[victim]["output_commitment"] = hashlib.sha256(b"tampered").hexdigest()
    return not verify_records(tampered)
