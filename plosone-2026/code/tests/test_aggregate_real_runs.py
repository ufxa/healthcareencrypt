import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.aggregate_real_runs import RealRunError, aggregate_runs


def write_run(root, name, metrics, latencies):
    run_dir = root / name
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / "latency.jsonl").write_text(
        "".join(json.dumps({"latency_ms": value}) + "\n" for value in latencies),
        encoding="utf-8",
    )


class AggregateRealRunsTests(unittest.TestCase):
    def test_aggregates_real_pairs_and_uses_matched_plaintext_latency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            root.mkdir()
            write_run(root, "plain-r1", {
                "method": "plaintext", "is_he": False, "is_plaintext": True, "replica_id": "r1",
                "machine_id": "node-a", "auroc": 0.80,
            }, [10.0, 14.0])
            write_run(root, "he-r1", {
                "method": "he_medinfer", "is_he": True, "is_plaintext": False, "replica_id": "r1",
                "machine_id": "node-a", "auroc": 0.79, "lambda_bits": 128,
            }, [120.0, 140.0])
            write_run(root, "plain-r2", {
                "method": "plaintext", "is_he": False, "is_plaintext": True, "replica_id": "r2",
                "machine_id": "node-b", "auroc": 0.82,
            }, [20.0, 24.0])
            write_run(root, "he-r2", {
                "method": "he_medinfer", "is_he": True, "is_plaintext": False, "replica_id": "r2",
                "machine_id": "node-b", "auroc": 0.81, "lambda_bits": 128,
            }, [220.0, 260.0])

            output = Path(tmp) / "results_table.csv"
            rows = aggregate_runs(root, output)

            self.assertEqual([row["method"] for row in rows], ["he_medinfer", "plaintext"])
            he_row = rows[0]
            self.assertEqual(he_row["n_runs"], 2)
            self.assertAlmostEqual(he_row["auroc_mean"], 0.80)
            self.assertAlmostEqual(he_row["latency_ms_mean"], 185.0)
            self.assertAlmostEqual(he_row["hepi_mean"], 0.8932795746, places=7)

            with output.open(newline="", encoding="utf-8") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(csv_rows[0]["method"], "he_medinfer")
            self.assertEqual(csv_rows[1]["hepi_mean"], "")

    def test_fails_when_a_real_run_is_missing_latency_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            run_dir = root / "plain-r1"
            run_dir.mkdir(parents=True)
            (run_dir / "metrics.json").write_text(json.dumps({
                "method": "plaintext", "is_he": False, "is_plaintext": True, "replica_id": "r1",
                "machine_id": "node-a", "auroc": 0.80,
            }), encoding="utf-8")

            with self.assertRaisesRegex(RealRunError, "latency.jsonl"):
                aggregate_runs(root, Path(tmp) / "results_table.csv")

    def test_fails_when_runs_directory_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            root.mkdir()

            with self.assertRaisesRegex(RealRunError, "No real executions"):
                aggregate_runs(root, Path(tmp) / "results_table.csv")

    def test_rejects_he_run_without_same_machine_plaintext_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            root.mkdir()
            write_run(root, "plain-r1", {
                "method": "plaintext", "is_he": False, "is_plaintext": True, "replica_id": "r1",
                "machine_id": "node-a", "auroc": 0.80,
            }, [10.0])
            write_run(root, "he-r1", {
                "method": "he_medinfer", "is_he": True, "is_plaintext": False, "replica_id": "r1",
                "machine_id": "node-b", "auroc": 0.79, "lambda_bits": 128,
            }, [100.0])

            with self.assertRaisesRegex(RealRunError, "no plaintext pair"):
                aggregate_runs(root, Path(tmp) / "results_table.csv")


if __name__ == "__main__":
    unittest.main()
