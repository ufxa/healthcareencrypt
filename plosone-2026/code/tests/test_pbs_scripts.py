import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PBS_FILES = ("submit_smoke_test.pbs", "submit_train.pbs", "submit_inference.pbs")


# These OpenPBS jobs target CENAPAD-SP Lovelace and are not shipped in the
# CENAPAD-UFC (Slurm) bundle, so the checks only apply where the files exist.
@unittest.skipUnless(all((ROOT / name).is_file() for name in PBS_FILES),
                     "OpenPBS (Lovelace) scripts not present in this checkout")
class PbsScriptsTests(unittest.TestCase):
    def test_smoke_job_has_hard_walltime_and_sequential_all_step(self):
        text = (ROOT / "submit_smoke_test.pbs").read_text()
        self.assertIn("#PBS -q testegpu", text)
        self.assertIn("#PBS -l walltime=00:25:00", text)
        self.assertIn("#PBS -l nodes=1:ppn=8", text)
        self.assertIn("--smoke-test", text)
        self.assertIn("--step all", text)
        self.assertIn("--runs-dir smoke_runs", text)

    def test_train_job_uses_mig_and_train_only(self):
        text = (ROOT / "submit_train.pbs").read_text()
        self.assertIn("#PBS -q miggpu", text)
        self.assertIn("#PBS -l nodes=1:ppn=8", text)
        self.assertIn("--step train", text)
        self.assertNotIn("--step inference", text)

    def test_inference_job_uses_cpu_queue_and_bounded_array(self):
        text = (ROOT / "submit_inference.pbs").read_text()
        self.assertIn("#PBS -q par128", text)
        self.assertIn("#PBS -l nodes=1:ppn=128", text)
        self.assertIn("#PBS -J 0-9%2", text)
        self.assertIn("--step inference", text)
        self.assertIn('--replica-index "${PBS_ARRAY_INDEX}"', text)
        self.assertIn("--device cpu", text)
        self.assertIn("--workers 128", text)
        self.assertNotIn("duasgpus", text)


if __name__ == "__main__":
    unittest.main()
