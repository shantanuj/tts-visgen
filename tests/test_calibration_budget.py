import json
import tempfile
import unittest
from pathlib import Path

from tt_eval_main.tt_eval.comparison import plan


class CalibrationBudgetTests(unittest.TestCase):
    def make_plan(self, points, limits):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            path.write_text(json.dumps({"execution_signature": "same", "points": points}))
            config = {
                "strategies": ["parallel_sampling"], "budgets": [4], "seeds": [42],
                "limits": limits, "execution_signature": "same", "calibration_report": str(path),
            }
            return plan(config, [{"prompt_id": "p", "prompt": "target", "questions": ["q"]}])

    def point(self, judge, latency=10, flops=20, matched=2):
        return {
            "strategy": "parallel_sampling", "budget": 4, "judge": judge,
            "latency_p95_sec": latency, "estimated_tflops": flops, "matched_outputs": matched,
        }

    def test_admission_does_not_depend_on_judge_order(self):
        points = [self.point("complete", latency=100, flops=200), self.point("fast_subset", latency=10, flops=20, matched=1)]
        for limits in ({"latency_sec": 50}, {"estimated_tflops": 100}):
            for order in (points, list(reversed(points))):
                with self.subTest(limits=limits, first=order[0]["judge"]):
                    result = self.make_plan(order, limits)
                    self.assertEqual(result["cells"], [])
                    self.assertEqual(len(result["skipped"]), 1)
                    estimate = result["calibration"]["estimates"][0]
                    self.assertEqual(estimate["latency_p95_sec"], 100)
                    self.assertEqual(estimate["estimated_tflops"], 200)
        accepted = self.make_plan(points, {"latency_sec": 100, "estimated_tflops": 200})
        self.assertEqual(len(accepted["cells"]), 1)
        self.assertEqual(accepted["cells"][0]["estimated_latency_sec"], 100)

    def test_unknown_or_empty_calibration_cohort_cannot_silently_admit(self):
        for point in (
            self.point("empty", matched=0),
            self.point("unknown", latency=None),
            self.point("invalid", latency=float("nan")),
            self.point("invalid", latency=-1),
            self.point("invalid", latency=True),
        ):
            for order in ([point, self.point("complete")], [self.point("complete"), point]):
                result = self.make_plan(order, {"latency_sec": 1000})
                self.assertEqual(result["cells"], [])
                self.assertIsNone(result["calibration"]["estimates"][0]["latency_p95_sec"])
        result = self.make_plan([self.point("unknown", flops=None), self.point("complete")], {"estimated_tflops": 1000})
        self.assertEqual(result["cells"], [])
        self.assertIsNone(result["calibration"]["estimates"][0]["estimated_tflops"])

    def test_calibration_source_and_aggregation_are_auditable(self):
        result = self.make_plan([self.point("a")], {"image_calls": 4})
        self.assertEqual(len(result["calibration"]["source"]["sha256"]), 64)
        self.assertIn("maximum_cost_across_matched_judge_cohorts", result["calibration"]["method"])
        self.assertEqual(result["calibration"]["estimates"][0]["judge_cohorts"], [{"judge": "a", "matched_outputs": 2}])


if __name__ == "__main__":
    unittest.main()
