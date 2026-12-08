import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tt_eval_main.evaluate_outputs import evaluate
from tt_eval_main.tt_eval.comparison import _retry_judgments
from tt_eval_main.tt_eval.telemetry import summarize


class RetryAccountingTests(unittest.TestCase):
    def test_standalone_rejudge_resets_cumulative_pass_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "image.png"
            image.write_bytes(b"immutable selected image")
            source = root / "source.json"
            source.write_text(json.dumps({
                "prompt": "target", "questions": ["q"], "setup_seconds": 2,
                "strategies": [{
                    "strategy": "parallel_sampling", "final_image": str(image), "final_score": 0,
                    "elapsed_sec": 100, "evaluation_pass_count": 3, "evaluation_pass_seconds": 30,
                    "evaluation_seconds": 90, "evaluation_timing_scope": "old cumulative timing",
                }],
            }))
            spec = {"name": "j", "provider": "local_openai", "model": "j"}
            panel = Mock(specs=[spec], primary="j", verifiers={"j": SimpleNamespace(vlm=Mock())})
            panel.evaluate.return_value = {"j": {"status": "ok", "mean_score": 1, "satisfied": True}}
            result = evaluate(source, panel, root / "rejudge")
            item = result["strategies"][0]
            self.assertEqual(item["evaluation_pass_count"], 1)
            self.assertEqual(item["evaluation_pass_seconds"], item["evaluation_seconds"])
            self.assertEqual(item["evaluation_timing_scope"], "this evaluation pass only")
            self.assertEqual(item["end_to_end_seconds"], 102 + item["evaluation_seconds"])

    def test_repeated_judge_recovery_retains_all_spent_work(self):
        def event(role, seconds, status):
            return {"role": "judge:" + role, "model": role, "seconds": seconds, "status": status}

        profile = {
            "label": "unit fixture", "scope": "per call",
            "components": {"judge:" + name: {"model": name, "tflops_per_call": 5} for name in ("good", "retry")},
        }
        initial_events = [event("good", 10, "ok"), event("retry", 20, "error")]
        initial_item = {
            "strategy": "parallel_sampling", "elapsed_sec": 100, "evaluation_seconds": 30,
            "evaluation_telemetry": summarize(initial_events, profile), "end_to_end_seconds": 132,
        }
        source = {
            "setup_seconds": 2, "cost_profile": profile, "primary_judge": "good",
            "resolved_models": {"judges": [{"name": name, "provider": "local_openai", "model": name} for name in ("good", "retry")]},
            "strategies": [initial_item], "evaluation_status": "partial_error",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "initial" / "summary.json"
            original.parent.mkdir()
            original.write_text(json.dumps(source))
            original_bytes = original.read_bytes()
            prior = {"cell_id": "test", "summary_path": str(original), "summary": initial_item, "status": "judge_error"}
            attempted = []

            def evaluate(summary_path, panel, destination):
                # Standalone rejudging deliberately reports only this pass.
                # Comparison recovery must restore cumulative accounting.
                attempted.append(summary_path)
                result = copy.deepcopy(json.loads(summary_path.read_text()))
                seconds, status = (3, "error") if len(attempted) == 1 else (4, "ok")
                item = result["strategies"][0]
                item.update(evaluation_seconds=seconds, evaluation_telemetry=summarize([event("retry", seconds, status)], profile))
                result.update(source_summary=str(summary_path), evaluation_status="ok" if status == "ok" else "partial_error")
                return result

            with patch("tt_eval_main.evaluate_outputs.evaluate", side_effect=evaluate), patch("tt_eval_main.tt_eval.evaluation.JudgePanel"):
                first = _retry_judgments(prior, root)
                second = _retry_judgments(first, root)

            self.assertEqual(first["status"], "judge_error")
            self.assertEqual(first["summary"]["evaluation_seconds"], 33)
            self.assertEqual(first["summary"]["evaluation_pass_count"], 2)
            self.assertEqual(second["status"], "ok")
            final = second["summary"]
            self.assertEqual(final["evaluation_seconds"], 37)
            self.assertEqual(final["evaluation_pass_seconds"], 4)
            self.assertEqual(final["evaluation_pass_count"], 3)
            self.assertEqual(final["end_to_end_seconds"], 139)
            self.assertEqual(final["evaluation_telemetry"]["calls"], {"judge:good": 1, "judge:retry": 3})
            self.assertEqual(final["evaluation_telemetry"]["service_seconds_by_role"], {"judge:good": 10, "judge:retry": 27})
            self.assertIsNone(final["evaluation_telemetry"]["estimated_tflops"])
            self.assertEqual(final["evaluation_telemetry"]["unestimated_calls"], 2)
            self.assertEqual(second["generation_summary_path"], str(original))
            persisted = json.loads(Path(second["summary_path"]).read_text())
            self.assertEqual(persisted["strategies"][0], final)
            self.assertIn("every recovery attempt", persisted["end_to_end_scope"])
            self.assertEqual(original.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
