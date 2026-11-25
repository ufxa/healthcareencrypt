import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.experiments import run_replications as rr
from src.experiments.run_replications import run_replications


class DummyModel:
    def state_dict(self):
        return {"weight": torch.tensor([1.0])}


DATASET = (
    np.zeros((512, 48), dtype=np.float32),
    np.zeros((512, 48), dtype=np.float32),
    np.tile(np.array([0.0, 1.0], dtype=np.float32), 256),
    np.tile(np.array([0.0, 1.0], dtype=np.float32), 256),
    {},
)


def _isolate_from_host(test_case, cpus=64):
    """Tests must not inherit the Slurm job (or CPU pin) they happen to run in."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env_patch = patch.dict(os.environ, env, clear=True)
    env_patch.start()
    test_case.addCleanup(env_patch.stop)
    for name in ("_affinity_cpus", "_cpus_available"):
        cpu_patch = patch.object(rr, name, return_value=cpus)
        cpu_patch.start()
        test_case.addCleanup(cpu_patch.stop)


def _plaintext_eval(auroc, latencies):
    def evaluate(model, X_test, y_test, device, batch_size=512):
        return auroc, latencies, np.linspace(0.0, 1.0, len(X_test))
    return evaluate


def _probabilities(model, X, *_):
    return np.linspace(0.0, 1.0, len(X))


@patch("src.experiments.run_replications._polynomial_probabilities", side_effect=_probabilities)
@patch("src.experiments.run_replications._predict_probabilities", side_effect=_probabilities)
class RunReplicationsTests(unittest.TestCase):
    def setUp(self):
        _isolate_from_host(self)

    @patch("src.experiments.run_replications._evaluate_plaintext")
    @patch("src.experiments.run_replications._run_he")
    @patch("src.experiments.run_replications.train_one_run")
    @patch("src.experiments.run_replications.load_and_preprocess")
    def test_all_step_trains_then_writes_paired_real_artifacts(
        self, load_data, train, run_he, evaluate_plaintext, *_
    ):
        load_data.return_value = DATASET
        train.return_value = (DummyModel(), {"auroc": 0.81})
        evaluate_plaintext.side_effect = _plaintext_eval(0.81, [5.0, 7.0])
        run_he.side_effect = [
            {"auroc": 0.80, "batch_latencies_ms": [100.0, 120.0], "accuracy": 0.9},
            {"auroc": 0.79, "batch_latencies_ms": [90.0, 110.0], "accuracy": 0.9},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"SLURM_JOB_ID": "1234", "SLURM_JOB_PARTITION": "cpuq"}):
                run_dirs = run_replications(
                    data_path="data/cohort.csv",
                    runs_dir=root / "runs",
                    state_dir=root / "state",
                    n_runs=1,
                    step="all",
                    device="cpu",
                    ckks_n=15,
                    workers=2,
                    machine_id="node-a",
                    platform_label="cenapad-cpuq",
                )

            self.assertEqual(len(run_dirs), 3)
            self.assertTrue((root / "state/replica-000/checkpoint.pt").is_file())
            self.assertTrue((root / "state/replica-000/inference_done.json").is_file())
            self.assertFalse((root / "state/replica-000/staging").exists())
            self.assertEqual(train.call_args.kwargs["max_epochs"], 60)
            self.assertEqual(train.call_args.args[-1], 42)
            self.assertEqual(load_data.call_args.kwargs["seed"], 42)
            self.assertEqual([call.kwargs["degree"] for call in run_he.call_args_list], [7, 3])
            for call in run_he.call_args_list:
                self.assertIn("decision_threshold", call.kwargs)
                self.assertEqual(call.kwargs["audit_log_path"].name, "audit_log.jsonl")
                self.assertIsNone(call.kwargs["max_test"])

            for run_dir in run_dirs:
                self.assertEqual(run_dir.parent, root / "runs")
                self.assertTrue((run_dir / "metrics.json").is_file())
                self.assertTrue((run_dir / "latency.jsonl").is_file())
                self.assertTrue((run_dir / "manifest.json").is_file())
            metrics = [json.loads((path / "metrics.json").read_text()) for path in run_dirs]
            self.assertEqual({row["method"] for row in metrics}, {"plaintext", "he_medinfer", "he_degree3"})
            self.assertTrue(all(row["machine_id"] == "node-a" for row in metrics))
            self.assertTrue(all(row["lambda_bits"] == 128 for row in metrics))
            self.assertTrue(all(row["evidence_eligible"] for row in metrics))
            plaintext = next(row for row in metrics if row["method"] == "plaintext")
            self.assertEqual(plaintext["threshold_source"], "validation")
            manifests = [json.loads((path / "manifest.json").read_text()) for path in run_dirs]
            self.assertTrue(all(row["scheduler"] == "slurm" for row in manifests))
            self.assertTrue(all(row["job_id"] == "1234" for row in manifests))
            self.assertTrue(all(row["partition"] == "cpuq" for row in manifests))
            self.assertTrue(all(row["platform"] == "cenapad-cpuq" for row in manifests))
            self.assertTrue(all("cpu_model" in row["host"] for row in manifests))
            self.assertTrue(all("memory" in row for row in manifests))
            plaintext_dir = next(p for p in run_dirs
                                 if json.loads((p / "metrics.json").read_text())["method"] == "plaintext")
            self.assertTrue((plaintext_dir / "predictions.csv").is_file())

    @patch("src.experiments.run_replications._evaluate_plaintext")
    @patch("src.experiments.run_replications._run_he")
    @patch("src.experiments.run_replications.train_one_run")
    @patch("src.experiments.run_replications.load_and_preprocess")
    def test_completed_replica_is_skipped_on_resubmission(
        self, load_data, train, run_he, evaluate_plaintext, *_
    ):
        load_data.return_value = DATASET
        train.return_value = (DummyModel(), {"auroc": 0.81})
        evaluate_plaintext.side_effect = _plaintext_eval(0.81, [5.0])
        run_he.side_effect = lambda *a, **k: {"auroc": 0.8, "batch_latencies_ms": [1.0]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kwargs = dict(n_runs=1, step="all", device="cpu", workers=1,
                          machine_id="m", state_dir=root / "state")
            first = run_replications("data/cohort.csv", root / "runs", **kwargs)
            second = run_replications("data/cohort.csv", root / "runs", **kwargs)

            self.assertEqual(len(first), 3)
            self.assertEqual(second, [])
            self.assertEqual(len(list((root / "runs").iterdir())), 3)
            self.assertEqual(train.call_count, 1)

    @patch("src.experiments.run_replications._evaluate_plaintext")
    @patch("src.experiments.run_replications._run_he")
    @patch("src.experiments.run_replications.train_one_run")
    @patch("src.experiments.run_replications.load_and_preprocess")
    def test_interrupted_replica_leaves_runs_dir_untouched(
        self, load_data, train, run_he, evaluate_plaintext, *_
    ):
        load_data.return_value = DATASET
        train.return_value = (DummyModel(), {"auroc": 0.81})
        evaluate_plaintext.side_effect = _plaintext_eval(0.81, [5.0])
        run_he.side_effect = [
            {"auroc": 0.8, "batch_latencies_ms": [1.0]},
            RuntimeError("node lost"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(RuntimeError):
                run_replications("data/cohort.csv", root / "runs", n_runs=1, step="all",
                                 device="cpu", workers=1, machine_id="m",
                                 state_dir=root / "state")

            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "state/replica-000/inference_done.json").exists())

    @patch("src.experiments.run_replications.load_and_preprocess")
    @patch("src.experiments.run_replications.train_one_run")
    def test_train_step_only_creates_checkpoint_state(self, train, load_data, *_):
        load_data.return_value = DATASET
        train.return_value = (DummyModel(), {"auroc": 0.81})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created = run_replications(
                "data/cohort.csv", root / "runs", state_dir=root / "state",
                n_runs=2, step="train", device="cpu", workers=1, machine_id="m",
            )

            self.assertEqual(created, [])
            self.assertFalse((root / "runs").exists())
            self.assertTrue((root / "state/replica-000/checkpoint.pt").is_file())
            self.assertTrue((root / "state/replica-001/checkpoint.pt").is_file())
            self.assertEqual([call.args[-1] for call in train.call_args_list], [42, 43])

    @patch("src.experiments.run_replications._evaluate_plaintext")
    @patch("src.experiments.run_replications._run_he")
    @patch("src.experiments.run_replications.load_and_preprocess")
    def test_inference_array_index_loads_only_its_checkpoint(
        self, load_data, run_he, evaluate_plaintext, *_
    ):
        load_data.return_value = DATASET
        evaluate_plaintext.side_effect = _plaintext_eval(0.82, [4.0])
        run_he.side_effect = [
            {"auroc": 0.81, "batch_latencies_ms": [80.0]},
            {"auroc": 0.80, "batch_latencies_ms": [70.0]},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replica_state = root / "state/replica-004"
            replica_state.mkdir(parents=True)
            torch.save(DummyModel().state_dict(), replica_state / "checkpoint.pt")
            (replica_state / "manifest.json").write_text(json.dumps({"input_dim": 48}))

            with patch("src.experiments.run_replications.ClinicalMLP") as model_type:
                model_type.return_value = DummyModel()
                model_type.return_value.load_state_dict = Mock()
                model_type.return_value.eval = Mock()
                env = {"SLURM_JOB_ID": "77", "SLURM_ARRAY_JOB_ID": "77",
                       "SLURM_ARRAY_TASK_ID": "4"}
                with patch.dict(os.environ, env):
                    created = run_replications(
                        "data/cohort.csv", root / "runs", state_dir=root / "state",
                        n_runs=10, replica_index=4, step="inference", device="cpu",
                        workers=1, machine_id="node-b",
                    )

            self.assertEqual(len(created), 3)
            self.assertEqual({json.loads((path / "metrics.json").read_text())["replica_id"] for path in created}, {"replica-004"})
            self.assertTrue(any((path / "checkpoint.pt").is_file() for path in created))
            manifests = [json.loads((path / "manifest.json").read_text()) for path in created]
            self.assertTrue(all(row["array_index"] == "4" for row in manifests))
            self.assertTrue(all(row["job_id"] == "77_4" for row in manifests))

    @patch("src.experiments.run_replications._evaluate_plaintext")
    @patch("src.experiments.run_replications._run_he")
    @patch("src.experiments.run_replications.train_one_run")
    @patch("src.experiments.run_replications.load_and_preprocess")
    def test_pilot_runs_full_network_on_one_batch_without_evidence(
        self, load_data, train, run_he, evaluate_plaintext, *_
    ):
        load_data.return_value = DATASET
        train.return_value = (DummyModel(), {"auroc": 0.81})
        evaluate_plaintext.side_effect = _plaintext_eval(0.81, [5.0])
        run_he.side_effect = lambda *a, **k: {"auroc": 0.8, "batch_latencies_ms": [1.0]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created = run_replications(
                "data/cohort.csv", root / "pilot_runs", state_dir=root / "pilot_state",
                n_runs=10, step="all", pilot=True, device="cpu", workers=4, machine_id="m",
            )

            self.assertEqual(len(created), 3)
            self.assertEqual(train.call_args.kwargs["max_epochs"], 60)
            self.assertTrue(all(call.kwargs["max_test"] == 512 for call in run_he.call_args_list))
            metrics = [json.loads((path / "metrics.json").read_text()) for path in created]
            self.assertTrue(all(not row["evidence_eligible"] for row in metrics))
            self.assertEqual({row["replica_id"] for row in metrics}, {"pilot-replica-000"})

    @patch("src.experiments.run_replications._run_ckks_io_smoke")
    @patch("src.experiments.run_replications._evaluate_plaintext")
    @patch("src.experiments.run_replications.train_one_run")
    @patch("src.experiments.run_replications.load_and_preprocess")
    def test_smoke_mode_forces_one_epoch_one_batch_and_non_evidence_outputs(
        self, load_data, train, evaluate_plaintext, smoke_ckks, *_
    ):
        load_data.return_value = DATASET
        train.return_value = (DummyModel(), {"auroc": 0.75})
        evaluate_plaintext.side_effect = _plaintext_eval(0.75, [1.0])
        smoke_ckks.return_value = {"auroc": 0.75, "batch_latencies_ms": [2.0]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created = run_replications(
                "data/cohort.csv", root / "smoke_runs", state_dir=root / "smoke_state",
                n_runs=99, step="all", smoke_test=True, device="cpu",
                workers=1, machine_id="m",
            )

            self.assertEqual(len(created), 2)
            self.assertEqual(train.call_args.kwargs["max_epochs"], 1)
            self.assertLessEqual(len(train.call_args.args[0]), 256)
            self.assertLessEqual(len(train.call_args.args[2]), 512)
            metrics = [json.loads((path / "metrics.json").read_text()) for path in created]
            self.assertTrue(all(not row["evidence_eligible"] for row in metrics))
            self.assertEqual({row["replica_id"] for row in metrics}, {"smoke-replica-000"})
            manifests = [json.loads((path / "manifest.json").read_text()) for path in created]
            smoke_manifest = next(row for row in manifests if row["method"] == "smoke_ckks_io")
            self.assertEqual(smoke_manifest["scope"], "CKKS I/O smoke only; not full-network HE inference")
            self.assertEqual(smoke_manifest["ckks_n"], 13)

    def test_rejects_non_positive_replica_count(self, *_):
        with self.assertRaisesRegex(ValueError, "n_runs"):
            run_replications("data/cohort.csv", Path("runs"), n_runs=0)


class HelperTests(unittest.TestCase):
    def setUp(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
        env_patch = patch.dict(os.environ, env, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_reads_pbs_job_id_from_environment(self):
        with patch.dict(os.environ, {"PBS_JOBID": "9876.ada"}, clear=True):
            self.assertEqual(rr._job_info()["job_id"], "9876.ada")
            self.assertEqual(rr._job_info()["scheduler"], "openpbs")

    def test_auto_workers_are_capped_by_memory(self):
        with patch.object(rr, "_cpus_available", return_value=24), \
             patch.object(rr, "_memory_limit_bytes", return_value=64 * 10 ** 9):
            workers, policy = rr.resolve_workers("auto", gb_per_worker=2.5)
        self.assertEqual(workers, 23)  # (64 - 6) // 2.5
        self.assertEqual(policy["policy"], "auto")

    def test_explicit_workers_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "workers"):
            rr.resolve_workers(0)

    def test_slurm_allocation_caps_cpus_and_memory_on_unconfined_nodes(self):
        env = {"SLURM_CPUS_PER_TASK": "16", "SLURM_MEM_PER_NODE": str(96 * 1024)}
        with patch.dict(os.environ, env), patch.object(rr, "_affinity_cpus", return_value=256):
            self.assertEqual(rr._cpus_available(), 16)
            self.assertLessEqual(rr._memory_limit_bytes(), 96 * 1024 ** 3)
            self.assertIsNone(rr._physical_cores_available())
            with patch.object(rr, "_memory_limit_bytes", return_value=96 * 1024 ** 3):
                workers, _ = rr.resolve_workers("auto", gb_per_worker=5.0)
        self.assertEqual(workers, 16)  # min(16 CPUs, (103 GB - 6) // 5 = 19)

    def test_process_tree_pss_is_positive_for_this_process(self):
        self.assertGreater(rr._process_tree_pss_bytes(os.getpid()), 0)

    def test_explicit_workers_above_allocation_are_refused(self):
        with patch.object(rr, "_cpus_available", return_value=16):
            with self.assertRaisesRegex(ValueError, "exceeds the 16 CPUs"):
                rr.resolve_workers(106)
            self.assertEqual(rr.resolve_workers(16)[0], 16)

    def test_unpinned_slurm_job_refuses_to_run(self):
        env = {"SLURM_CPUS_PER_TASK": "16"}
        with patch.dict(os.environ, env), patch.object(rr, "_affinity_cpus", return_value=256):
            with self.assertRaisesRegex(RuntimeError, "resource lock"):
                rr.run_replications("data/cohort.csv", Path("runs"), n_runs=1, workers=1)

    def test_validation_split_matches_training_split(self):
        from sklearn.model_selection import train_test_split

        X = np.arange(400, dtype=np.float32).reshape(200, 2)
        y = np.tile([0, 1], 100)
        _, expected_X, _, _ = train_test_split(X, y, test_size=0.10, random_state=45, stratify=y)
        X_val, _ = rr._validation_split(X, y, 45)
        np.testing.assert_array_equal(X_val, expected_X)


if __name__ == "__main__":
    unittest.main()
