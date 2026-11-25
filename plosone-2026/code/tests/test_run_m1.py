import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.experiments import run_m1
from src.models import ClinicalMLP


class PolynomialNetworkTests(unittest.TestCase):
    def setUp(self):
        self.coeffs = run_m1._coefficients(7)[0]

    def test_activation_matches_numpy_polynomial(self):
        x = np.linspace(-5, 5, 101)
        act = run_m1.PolyActivation(self.coeffs)
        torch_out = act(torch.tensor(x, dtype=torch.float32)).numpy()
        np_out = np.polynomial.polynomial.polyval(x, self.coeffs)
        np.testing.assert_allclose(torch_out, np_out, atol=1e-4)

    def test_state_dict_loads_into_he_architecture(self):
        poly = run_m1.PolyMLP(self.coeffs, in_dim=48)
        plain = ClinicalMLP(in_dim=48)
        plain.load_state_dict(poly.state_dict())  # strict: same keys, no coeff buffer
        self.assertEqual(set(poly.state_dict()), set(plain.state_dict()))

    def test_torch_forward_equals_cleartext_circuit(self):
        torch.manual_seed(0)
        poly = run_m1.PolyMLP(self.coeffs, in_dim=48).eval()
        X = np.random.default_rng(0).uniform(-1, 1, (64, 48)).astype(np.float32)
        with torch.no_grad():
            torch_logits, _ = poly.forward_with_preactivations(torch.tensor(X))
        clear_logits, _ = run_m1.cleartext_polynomial_logits(poly, X, self.coeffs)
        np.testing.assert_allclose(torch_logits.numpy(), clear_logits, atol=1e-3)

    def test_matches_campaign_surrogate(self):
        from src.experiments.run_replications import _polynomial_probabilities

        torch.manual_seed(1)
        model = ClinicalMLP(in_dim=48).eval()
        X = np.random.default_rng(1).uniform(-1, 1, (32, 48))
        ours = run_m1._sigmoid(run_m1.cleartext_polynomial_logits(model, X, self.coeffs)[0])
        np.testing.assert_allclose(ours, _polynomial_probabilities(model, X, 7), atol=1e-12)


class SelectionTests(unittest.TestCase):
    def test_prefers_in_domain_then_best_validation(self):
        cands = [
            ("a", {"val_auroc": 0.90, "val_in_domain": False}),
            ("b", {"val_auroc": 0.85, "val_in_domain": True}),
            ("c", {"val_auroc": 0.86, "val_in_domain": True}),
            (None, {"val_auroc": None, "val_in_domain": False}),
        ]
        model, info, rule = run_m1.select_configuration(cands)
        self.assertEqual(model, "c")
        self.assertIn("in-domain", rule)

    def test_falls_back_when_nothing_in_domain(self):
        cands = [("a", {"val_auroc": 0.80, "val_in_domain": False}),
                 ("b", {"val_auroc": 0.82, "val_in_domain": False})]
        model, _, rule = run_m1.select_configuration(cands)
        self.assertEqual(model, "b")
        self.assertIn("no configuration", rule)

    def test_all_diverged_raises(self):
        with self.assertRaises(RuntimeError):
            run_m1.select_configuration([(None, {"val_auroc": None, "val_in_domain": False})])


class SummaryTests(unittest.TestCase):
    def test_paired_difference_and_h3_flags(self):
        from src.evaluation.summarize_m1 import summarize

        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(3)
            for r in range(5):
                base = 0.83 + rng.normal(0, 0.002)
                for method, auroc in (("plaintext", base), ("he_aat7", base - 0.002),
                                      ("relu_swap_poly7_cleartext", base - 0.010)):
                    d = Path(tmp) / f"{method}-{r}"
                    d.mkdir()
                    (d / "metrics.json").write_text(json.dumps({
                        "method": method, "replica_id": f"replica-{r:03d}", "auroc": auroc,
                        "evidence_eligible": True}))
                    (d / "manifest.json").write_text(json.dumps({"dataset": {"data_sha256": "x"}}))
                    (d / "latency.jsonl").write_text(json.dumps({"latency_ms": 1.0}) + "\n")
            summary = summarize(tmp)
        h3 = next(p for p in summary["paired_auroc"] if p["a"] == "he_aat7" and p["b"] == "plaintext")
        self.assertAlmostEqual(h3["diff_mean"], -0.002, places=9)
        self.assertTrue(h3["h3"]["ci_entirely_above_threshold"])
        self.assertFalse(h3["h3"]["refuted_ci_entirely_below_threshold"])


if __name__ == "__main__":
    unittest.main()
