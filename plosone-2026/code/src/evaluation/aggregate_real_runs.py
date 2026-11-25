"""Aggregate article tables from traceable, real pipeline executions only.

Expected layout::

    runs/<run-id>/metrics.json
    runs/<run-id>/latency.jsonl

``metrics.json`` must contain ``method``, ``is_he``, ``is_plaintext``,
``replica_id``, ``machine_id`` and ``auroc``. HE runs additionally require
``lambda_bits``.
Every non-empty line in ``latency.jsonl`` must be a JSON object with a
positive ``latency_ms`` value. A HE run is accepted only when exactly one
plaintext run has the same ``replica_id`` and ``machine_id``; that paired
execution supplies the HEPI latency denominator and plaintext AUROC.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from scipy.stats import t


DEFAULT_WEIGHTS = (0.4, 0.2, 0.4)


class RealRunError(RuntimeError):
    """Raised when the real-run evidence is incomplete or inconsistent."""


def _read_json(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise RealRunError(f"Cannot read real metrics file {path}: {error}") from error


def _read_latency(path):
    samples = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    value = float(record["latency_ms"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    raise RealRunError(
                        f"Invalid latency record in {path}:{line_number}; expected positive latency_ms"
                    ) from error
                if not math.isfinite(value) or value <= 0:
                    raise RealRunError(f"Invalid latency_ms in {path}:{line_number}")
                samples.append(value)
    except OSError as error:
        raise RealRunError(f"Cannot read real latency log {path}: {error}") from error
    if not samples:
        raise RealRunError(f"Real latency log {path} has no measurements")
    return fmean(samples)


def _required(metrics, field, run_dir):
    if field not in metrics:
        raise RealRunError(f"{run_dir}/metrics.json is missing required field '{field}'")
    return metrics[field]


def _confidence_interval(values):
    mean = fmean(values)
    if len(values) == 1:
        return mean, mean
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = t.ppf(0.975, len(values) - 1) * math.sqrt(variance / len(values))
    return mean - margin, mean + margin


def _hepi(lambda_bits, latency_he, latency_plain, auroc_he, auroc_plain, weights):
    alpha, beta, gamma = weights
    security = min(1.0, lambda_bits / 128.0)
    overhead = 1.0 / (1.0 + math.log10(max(1.0, latency_he / latency_plain)))
    utility = 1.0 - abs(auroc_plain - auroc_he) / auroc_plain
    return alpha * security + beta * overhead + gamma * utility


def _load_runs(runs_dir):
    if not runs_dir.is_dir():
        raise RealRunError(f"Runs directory does not exist: {runs_dir}")
    run_dirs = sorted(path for path in runs_dir.iterdir() if path.is_dir())
    if not run_dirs:
        raise RealRunError(f"No real executions found in {runs_dir}")

    executions = []
    for run_dir in run_dirs:
        metrics_path = run_dir / "metrics.json"
        latency_path = run_dir / "latency.jsonl"
        if not metrics_path.is_file() or not latency_path.is_file():
            raise RealRunError(
                f"Incomplete real run {run_dir}: metrics.json and latency.jsonl are both required"
            )
        metrics = _read_json(metrics_path)
        method = str(_required(metrics, "method", run_dir))
        is_he = _required(metrics, "is_he", run_dir)
        is_plaintext = _required(metrics, "is_plaintext", run_dir)
        if not isinstance(is_he, bool) or not isinstance(is_plaintext, bool):
            raise RealRunError(f"{run_dir}/metrics.json fields 'is_he' and 'is_plaintext' must be boolean")
        if is_he and is_plaintext:
            raise RealRunError(f"{run_dir}/metrics.json cannot be both HE and plaintext")
        replica_id = str(_required(metrics, "replica_id", run_dir))
        machine_id = str(_required(metrics, "machine_id", run_dir))
        try:
            auroc = float(_required(metrics, "auroc", run_dir))
        except (TypeError, ValueError) as error:
            raise RealRunError(f"{run_dir}/metrics.json field 'auroc' must be numeric") from error
        if not 0.0 < auroc <= 1.0:
            raise RealRunError(f"{run_dir}/metrics.json has invalid AUROC {auroc}")
        executions.append({
            "run_id": run_dir.name,
            "method": method,
            "is_he": is_he,
            "is_plaintext": is_plaintext,
            "replica_id": replica_id,
            "machine_id": machine_id,
            "auroc": auroc,
            "latency_ms": _read_latency(latency_path),
            "metrics": metrics,
        })
    return executions


def aggregate_runs(runs_dir=Path("runs"), output_path=Path("results_table.csv"), weights=DEFAULT_WEIGHTS):
    """Create a method-level table from complete, real run artifacts."""
    if len(weights) != 3 or not math.isclose(sum(weights), 1.0) or min(weights) < 0:
        raise RealRunError("HEPI weights must be three non-negative values that sum to 1")
    executions = _load_runs(Path(runs_dir))

    plaintext_pairs = {}
    for execution in executions:
        if execution["is_plaintext"]:
            key = (execution["replica_id"], execution["machine_id"])
            if key in plaintext_pairs:
                raise RealRunError(f"Multiple plaintext runs found for paired key {key}")
            plaintext_pairs[key] = execution

    for execution in executions:
        if not execution["is_he"]:
            execution["hepi"] = None
            continue
        key = (execution["replica_id"], execution["machine_id"])
        paired_plaintext = plaintext_pairs.get(key)
        if paired_plaintext is None:
            raise RealRunError(
                f"HE run {execution['run_id']} has no plaintext pair with replica_id={key[0]} and machine_id={key[1]}"
            )
        try:
            lambda_bits = float(_required(execution["metrics"], "lambda_bits", execution["run_id"]))
        except (TypeError, ValueError) as error:
            raise RealRunError(f"HE run {execution['run_id']} has invalid lambda_bits") from error
        if lambda_bits < 0:
            raise RealRunError(f"HE run {execution['run_id']} has invalid lambda_bits")
        execution["hepi"] = _hepi(
            lambda_bits,
            execution["latency_ms"],
            paired_plaintext["latency_ms"],
            execution["auroc"],
            paired_plaintext["auroc"],
            weights,
        )

    rows = []
    by_method = defaultdict(list)
    for execution in executions:
        by_method[execution["method"]].append(execution)
    for method in sorted(by_method):
        group = by_method[method]
        aurocs = [item["auroc"] for item in group]
        latencies = [item["latency_ms"] for item in group]
        hepis = [item["hepi"] for item in group if item["hepi"] is not None]
        auroc_low, auroc_high = _confidence_interval(aurocs)
        latency_low, latency_high = _confidence_interval(latencies)
        row = {
            "method": method,
            "n_runs": len(group),
            "auroc_mean": fmean(aurocs),
            "auroc_ci95_low": auroc_low,
            "auroc_ci95_high": auroc_high,
            "latency_ms_mean": fmean(latencies),
            "latency_ms_ci95_low": latency_low,
            "latency_ms_ci95_high": latency_high,
            "hepi_mean": "",
            "hepi_ci95_low": "",
            "hepi_ci95_high": "",
        }
        if hepis:
            hepi_low, hepi_high = _confidence_interval(hepis)
            row.update({
                "hepi_mean": fmean(hepis),
                "hepi_ci95_low": hepi_low,
                "hepi_ci95_high": hepi_high,
            })
        rows.append(row)

    fieldnames = list(rows[0])
    with Path(output_path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Aggregate traceable real pipeline runs into an article table.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results_table.csv"))
    args = parser.parse_args()
    try:
        rows = aggregate_runs(args.runs_dir, args.output)
    except RealRunError as error:
        parser.error(str(error))
    print(f"Wrote {len(rows)} method rows from real runs to {args.output}")


if __name__ == "__main__":
    main()
