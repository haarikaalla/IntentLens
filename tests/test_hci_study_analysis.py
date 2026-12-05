import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "hci_study_analysis", Path(__file__).resolve().parents[1] / "analysis/hci_study_analysis.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class StudyAnalysisTest(unittest.TestCase):
    def test_paired_participant_estimate(self):
        rows = []
        for pid in ("a", "b", "c"):
            for condition, progress in (("silent", .2), ("fixed", .4), ("budgeted", .7)):
                rows.append(dict(participant_id=pid, trial_id=condition,
                                 condition=condition, assigned_probability="0.333",
                                 task_progress=str(progress), unwanted_interruption="0"))
        result = mod.analyse(rows, draws=100)
        self.assertAlmostEqual(result["comparisons"]["budgeted_vs_fixed"]["metrics"]["task_progress"]["mean_difference"], .3)
        self.assertEqual(result["comparisons"]["budgeted_vs_silent"]["paired_participants"], 3)


if __name__ == "__main__":
    unittest.main()
