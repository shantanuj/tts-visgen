"""Question preparation must resume before image collection begins."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from allocation_trainer import workflow


class WorkflowCollectionTests(unittest.TestCase):
    def test_checkpoint_throughput_uses_total_wall_time(self):
        from allocation_trainer.router_train import summarize_validation

        profile = {"objective": {"metric": "throughput_per_hour", "direction": "max"}}

        def predictions(rates):
            return [
                {
                    "evaluation": {
                        "feasible": True,
                        "violation_count": 0,
                        "objective_value": rate,
                        "objective_utility": rate,
                    },
                    "selected_metrics": {"latency_sec": 3600 / rate},
                }
                for rate in rates
            ]

        uneven, metrics = summarize_validation(predictions([100, 10]), profile)
        steady, _ = summarize_validation(predictions([20, 20]), profile)
        self.assertGreater(steady, uneven)
        self.assertAlmostEqual(metrics["validation_aggregate_objective"], 2 / (1 / 100 + 1 / 10))
        self.assertEqual(metrics["validation_mean_objective"], 55)

    def setup_config(self, root):
        prompts = [{"prompt_id": str(i), "prompt": f"Scene {i}"} for i in range(3)]
        workflow.write_jsonl(root / "prompts.jsonl", prompts)
        workflow.write_json(root / "question.json", {"model": "fixture", "provider": "local_openai"})
        workflow.write_json(
            root / "config.json",
            {
                "source": {
                    "kind": "prompts",
                    "path": "prompts.jsonl",
                    "question_model_config": "question.json",
                },
                "actions": {"sample": {"strategy": "parallel_sampling", "budget": 1}},
                "judge": "final_verifier",
                "deployment": {"budgets": {"image_calls": 1}},
            },
        )
        return workflow.load_config(root / "config.json")

    def test_question_cache_survives_interruption_and_plan_calls_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.setup_config(root)
            out = root / "collection"
            with patch("tt_eval_main.tt_eval.components.QuestionGenerator.generate") as generate:
                result = workflow.collect(config, out, plan_only=True)
                self.assertEqual(result["cells"], 3)
                generate.assert_not_called()
                generate.side_effect = [
                    {"questions": ["Question one?"], "raw_response": "first"},
                    RuntimeError("interrupted"),
                ]
                with patch("tt_eval_main.tt_eval.evaluation.client_from_spec", return_value=object()):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        workflow.prepare_collection(config, out, generate_questions=True)
                    first_cache = list((out / "question-cache").glob("*.json"))
                    self.assertEqual(len(first_cache), 1)
                    first_bytes = first_cache[0].read_bytes()
                    generate.reset_mock()
                    generate.side_effect = [
                        {"questions": [f"Question {i}?"], "raw_response": str(i)} for i in range(2)
                    ]
                    plan = workflow.prepare_collection(config, out, generate_questions=True)
                    self.assertEqual(generate.call_count, 2)
                    self.assertEqual(first_cache[0].read_bytes(), first_bytes)
                    generate.reset_mock()
                    replay = workflow.prepare_collection(config, out, generate_questions=True)
                    generate.assert_not_called()
                    self.assertEqual(plan["fingerprint"], replay["fingerprint"])

    def test_missing_judge_rejected_before_question_or_image_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.setup_config(root)
            config["judge"] = "wrong-judge"
            with patch("tt_eval_main.tt_eval.components.QuestionGenerator.generate") as generate:
                with self.assertRaisesRegex(ValueError, "final judges"):
                    workflow.collect(config, root / "collection")
                generate.assert_not_called()

    def test_changed_config_does_not_mutate_frozen_collection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.setup_config(root)
            output = root / "collection"
            workflow.collect(config, output, plan_only=True)
            before = {p.name: p.read_bytes() for p in output.glob("*.json")}
            config["collection"]["seeds"] = [99]
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                workflow.collect(config, output, plan_only=True)
            after = {p.name: p.read_bytes() for p in output.glob("*.json")}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
