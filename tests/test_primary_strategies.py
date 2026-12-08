"""Construction selection and sampler-depth budgets through the comparison runner."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_strategies import FakeImages, FakeVerifier

from tt_eval_main.tt_eval.comparison import load_config, make_report, plan, run_plan
from tt_eval_main.tt_eval.runner import _parse_strategies
from tt_eval_main.tt_eval.strategies import StrategyConfig, StrategyContext, run_strategy
from tt_eval_main.tt_eval.strategy_names import display_name
from tt_eval_main.tt_eval.telemetry import Recorder, summarize


class PrimaryStrategyTests(unittest.TestCase):
    def context(self, images, **settings):
        planner = Mock()
        planner.plan.side_effect = lambda prompt, n: {"steps": [f"stage {i}" for i in range(n)]}
        planner.plan_exact.side_effect = planner.plan.side_effect
        return StrategyContext(
            "A scene", ["A scene?"], images, Mock(wraps=FakeVerifier()),
            Mock(), planner, Mock(), StrategyConfig(verbose=False, **settings),
        )

    def config(self, root, **settings):
        path = root / "config.json"
        path.write_text(json.dumps({"strategies": ["sampler_depth"], "runner_args": ["--quiet"], **settings}))
        return load_config(path)

    def test_noverifier_construction_returns_last_state_without_search_or_critique(self):
        self.assertEqual(_parse_strategies("step-by-step-noverifier"), ["step_by_step_noverifier"])
        self.assertEqual(display_name("step_by_step_noverifier"), "step_by_step_noverifier")
        for budget in (1, 4, 16):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as tmp:
                images = FakeImages()
                ctx = self.context(images, budget=budget)
                result = run_strategy("step_by_step_noverifier", ctx, Path(tmp))
                self.assertEqual(len(images.calls), budget)
                self.assertEqual([role for role, _ in images.calls], ["t2i"] + ["i2i"] * (budget - 1))
                for previous, current in zip(images.calls, images.calls[1:]):
                    self.assertEqual(current[1]["input_image_path"], previous[1]["output_path"])
                self.assertEqual(Path(result["final_image"]).read_bytes(), str(budget).encode())
                self.assertEqual(result["selected_state_index"], budget - 1)
                self.assertIsNone(result["final_score"])
                ctx.tt_verifier.verify.assert_not_called()
                ctx.feedback_provider.propose.assert_not_called()
                ctx.final_verifier.verify.assert_not_called()
                self.assertEqual(result["call_counts"]["verifier"], 0)
                self.assertEqual(result["call_counts"]["critic"], 0)
                ctx.planner.plan_exact.assert_called_once_with(ctx.prompt, budget)

    def test_verified_construction_still_selects_earliest_best_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(FakeImages(), budget=4)
            result = run_strategy("step_by_step", ctx, Path(tmp))
            self.assertEqual(Path(result["final_image"]).read_bytes(), b"1")
            self.assertEqual(ctx.tt_verifier.verify.call_count, 4)

    def test_sampler_depth_generates_once_and_costs_only_requested_steps(self):
        for depth in (1, 50, 100, 200):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                images, recorder = FakeImages(), Recorder()
                ctx = self.context(
                    recorder.wrap(images, "image", "generator"), sampler_depth_steps=depth, budget=16,
                )
                result = run_strategy("sampler_depth", ctx, Path(tmp))
                self.assertEqual(len(images.calls), 1)
                self.assertEqual(images.calls[0][1]["steps"], depth)
                self.assertEqual(result["budget"], 1)
                self.assertEqual(result["sampler_depth_steps"], depth)
                costs = summarize(recorder.events, {
                    "label": "synthetic test profile", "scope": "test only",
                    "components": {"t2i": {"model": "generator", "size": ctx.config.size, "tflops_per_step": 2}},
                })
                self.assertEqual(costs["visual_calls"], 1)
                self.assertEqual(costs["estimated_tflops"], 2 * depth)

    def test_sampler_depth_rejects_unsupported_backends_and_invalid_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for grid in ([], [0], [-1], [True], [50.0], [50, 50], "50"):
                with self.subTest(grid=grid), self.assertRaisesRegex(ValueError, "unique positive integers"):
                    self.config(root, sampler_depth_steps=grid)
            for provider in ("gpt-image", "gemini-image", "qwen-image-2.1-turbo"):
                with self.subTest(provider=provider), self.assertRaisesRegex(ValueError, "step controls"):
                    self.config(root, runner_args=["--image-preset", provider])
            images = FakeImages()
            images.supports_step_controls = False
            with self.assertRaisesRegex(ValueError, "step controls"):
                run_strategy("sampler_depth", self.context(images), root)
            self.assertEqual(images.calls, [])

    def test_depth_specific_calibration_limits_and_plan_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.config(root, sampler_depth_steps=[50, 100, 200], budgets=[4, 16])
            prompts = [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}]
            original = plan(config, prompts)
            self.assertEqual(len(original["cells"]), 3)
            self.assertEqual(len({c["cell_id"] for c in original["cells"]}), 3)
            self.assertTrue(all(c["budget"] == c["execution_budget"] == 1 for c in original["cells"]))
            calibration = root / "calibration.json"
            calibration.write_text(json.dumps({
                "execution_signature": config["execution_signature"],
                "points": [{
                    "strategy": "sampler_depth", "budget": 1, "sampler_depth_steps": n,
                    "judge": "judge", "matched_outputs": 1, "latency_p95_sec": n,
                    "estimated_tflops": 2 * n,
                } for n in (50, 100)],
            }))
            for limit in ({"latency_sec": 75}, {"estimated_tflops": 150}):
                constrained = plan({**config, "calibration_report": str(calibration), "limits": limit}, prompts)
                self.assertEqual([c["sampler_depth_steps"] for c in constrained["cells"]], [50])
                self.assertEqual({c["sampler_depth_steps"] for c in constrained["skipped"]}, {100, 200})
            blocked = plan({**config, "limits": {"image_calls": 0.5}}, prompts)
            self.assertEqual(blocked["cells"], [])
            changed = plan({**config, "sampler_depth_steps": [50, 100]}, prompts)
            self.assertNotEqual(original["fingerprint"], changed["fingerprint"])

    def test_mixed_comparison_final_judging_separate_depths_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.config(
                root, strategies=["parallel", "step_by_step", "step_by_step_noverifier", "sampler_depth"],
                budgets=[4, 16], sampler_depth_steps=[50, 100], seeds=[42],
            )
            prompts = [{"prompt_id": p, "prompt": p, "questions": ["q"]} for p in ("p1", "p2")]
            manifest = plan(config, prompts)
            images, judge_client = FakeImages(), Mock(last_call={})
            judge_client.chat.return_value = '{"q0000":"yes"}'
            with (
                patch("tt_eval_main.tt_eval.runner.build_image_backend", return_value=images),
                patch("tt_eval_main.tt_eval.runner.client_from_spec", return_value=Mock(last_call={})),
                patch("tt_eval_main.tt_eval.evaluation.client_from_spec", return_value=judge_client),
                patch("tt_eval_main.tt_eval.runner.StructuredQuestionVerifier", return_value=FakeVerifier()),
                patch("tt_eval_main.tt_eval.components.Planner.plan_exact", side_effect=lambda p, n: {"steps": ["stage"] * n}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                first = run_plan(manifest, root / "run")
                self.assertEqual(first["failed_cells"], 0)
                self.assertEqual(len(first["points"]), 8)
                self.assertTrue(all(p["matched_outputs"] == p["planned_outputs"] == 2 for p in first["points"]))
                self.assertEqual(judge_client.chat.call_count, 16)
                self.assertEqual(len(images.calls), 124)
                depth_points = [p for p in first["points"] if p["strategy"] == "sampler_depth"]
                self.assertEqual({p["sampler_depth_steps"] for p in depth_points}, {50, 100})
                self.assertTrue(all(p["visual_calls"] == 1 for p in depth_points))
                for row in first["records"]:
                    if row["strategy"] == "step_by_step_noverifier":
                        self.assertIsNone(row["summary"]["selection_score"])
                        self.assertEqual(row["summary"]["final_score"], 1)
                second = run_plan(manifest, root / "run")
                self.assertEqual(first["points"], second["points"])
                self.assertEqual(len(images.calls), 124)
                self.assertEqual(judge_client.chat.call_count, 16)
                subset = [r for r in first["records"] if not (r.get("sampler_depth_steps") == 100 and r["prompt_id"] == "p2")]
                partial = make_report(manifest, subset)
                self.assertTrue(all(p["matched_outputs"] == 1 for p in partial["points"]))
                changed = plan({**config, "sampler_depth_steps": [50]}, prompts)
                with self.assertRaises(ValueError):
                    run_plan(changed, root / "run")


if __name__ == "__main__":
    unittest.main()
