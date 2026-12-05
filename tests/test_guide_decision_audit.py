import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "guide_decision_audit", Path(__file__).resolve().parents[1] / "analysis/guide_decision_audit.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class DecisionAuditTest(unittest.TestCase):
    def test_checked_in_attrition_denominators(self):
        import json
        path = Path(__file__).resolve().parents[1] / "results/cohort60_validation/cohort_summary.json"
        result = mod.summary(json.loads(path.read_text()))
        self.assertEqual(result["source_eligibility"]["full"]["candidate"], 682)
        self.assertEqual(result["source_eligibility"]["clip"]["candidate"], 1268)
        self.assertEqual(result["help_label_eligibility"]["0"]["candidate"], 169)
        self.assertEqual(result["help_label_eligibility"]["1"]["candidate"], 286)
        self.assertFalse(result["support_gates_passed"])

    def test_ask_nonresponse_uses_predicted_fallback(self):
        costs = dict(c_fp=2, c_fn=1, c_q=.25, rho=.8)
        self.assertAlmostEqual(mod.realised_cost("ask", 1, costs, .5), .45)
        self.assertAlmostEqual(mod.realised_cost("ask", 0, costs, .8), .65)

    def test_train_selected_baseline_and_recording_bootstrap(self):
        costs = dict(c_fp=2, c_fn=1, c_q=.25, rho=.8)
        rows = [dict(recording_id="a", label=0, probability=.05),
                dict(recording_id="b", label=1, probability=.95)]
        result = mod.audit(rows, costs, baseline_prevalence=.5, draws=100)
        self.assertEqual(result["constant_action"], "ask")
        self.assertEqual(result["recordings"], 2)
        self.assertGreater(result["paired_gain"], 0)


if __name__ == "__main__":
    unittest.main()
