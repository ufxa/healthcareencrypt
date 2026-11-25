import json
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class HeLogregJobTest(unittest.TestCase):
    def test_job_requests_bounded_resources_and_uses_the_lock(self):
        text = (ROOT / "slurm" / "he_logreg.sbatch").read_text()
        self.assertRegex(text, r"#SBATCH --time=\d\d:\d\d:\d\d")
        self.assertIn("#SBATCH --cpus-per-task=1", text)
        self.assertRegex(text, r"#SBATCH --mem=\d+G")
        self.assertIn("source slurm/_resource_lock.sh", text)
        self.assertNotRegex(text, r"^#SBATCH --exclusive", re.MULTILINE)

    def test_submit_script_applies_cenapad_gate(self):
        text = (ROOT / "slurm" / "submit_logreg.sh").read_text()
        for check in ("ensure_not_on_compute_node", "confirm_project_scope", "ensure_no_active_hemed_jobs"):
            self.assertIn(check, text)


class HeLogregSmokeTest(unittest.TestCase):
    def test_encrypted_logits_match_cleartext(self):
        try:
            import tenseal  # noqa: F401
        except ImportError:
            self.skipTest("tenseal not installed")
        from src.he_logreg import COEFF_MOD_BIT_SIZES, MODULUS_BUDGET_128, run

        self.assertLessEqual(sum(COEFF_MOD_BIT_SIZES), MODULUS_BUDGET_128)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "he_logreg.json"
            result = run(str(ROOT / "data" / "cohort.csv"), repeats=1, out_path=str(out),
                         audit_log_path=str(Path(tmp) / "audit.jsonl"), max_test=600)
            self.assertEqual(json.loads(out.read_text())["method"], "he_logreg")
        self.assertFalse(result["evidence_eligible"])
        self.assertLess(result["max_abs_logit_error"], 1e-4)
        self.assertLess(result["auroc_ckks_error"], 1e-6)
        self.assertFalse(result["ckks"]["has_galois_keys"])
        self.assertTrue(result["audit_chain_verified"])
        self.assertEqual(result["audit_entries"], 2)  # 600 records -> 2 batches


if __name__ == "__main__":
    unittest.main()
