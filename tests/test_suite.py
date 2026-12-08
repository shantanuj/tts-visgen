import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from test_strategies import FakeImages, FakeVerifier

from allocation_trainer.router import DEFAULT_BUNDLE, ROUTER_REVISION, verify_bundle
from allocation_trainer.router_data import export_rollouts
from tt_eval_main.tt_eval.comparison import digest, make_report, pareto_indices, plan
from tt_eval_main.tt_eval.router_contract import ACTION_IDS, action_shape, routing_text
from tt_eval_main.tt_eval.strategies import StrategyConfig, StrategyContext, run_strategy
from tt_eval_main.tt_eval.telemetry import summarize

ROOT = Path(__file__).resolve().parents[1]


class SuiteTests(unittest.TestCase):
    def test_full_comparison_and_resume(self):
        import contextlib
        import io
        from unittest.mock import patch

        from tt_eval_main.tt_eval.comparison import load_config, run_plan

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = root / "comparison.json"
            config_path.write_text(
                json.dumps(
                    {
                        "strategies": ["parallel_sampling", "P-IR", "P-SS", "SS-IR", "P-SS-IR", "DoB"],
                        "budgets": [4],
                        "seeds": [1],
                        "runner_args": ["--quiet"],
                    }
                )
            )
            manifest = plan(load_config(config_path), [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
            images = FakeImages()

            def client(spec, timeout):
                obj = Mock(last_call={})
                obj.chat.return_value = '{"q0000":"yes"}'
                return obj

            with (
                patch("tt_eval_main.tt_eval.runner.build_image_backend", return_value=images),
                patch("tt_eval_main.tt_eval.runner.client_from_spec", side_effect=client),
                patch("tt_eval_main.tt_eval.evaluation.client_from_spec", side_effect=client),
                patch("tt_eval_main.tt_eval.runner.StructuredQuestionVerifier", return_value=FakeVerifier()),
                patch(
                    "tt_eval_main.tt_eval.components.Planner.plan_exact",
                    side_effect=lambda p, n: {"steps": ["stage"] * n},
                ),
                patch(
                    "tt_eval_main.tt_eval.components.FeedbackProvider.propose",
                    return_value={"action": "STOP"},
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                first = run_plan(manifest, root / "run")
                self.assertEqual(first["failed_cells"], 0)
                self.assertEqual(len(images.calls), 24)
                self.assertEqual(len(first["points"]), 6)
                self.assertTrue(all(p["matched_outputs"] == 1 for p in first["points"]))
                second = run_plan(manifest, root / "run")
                self.assertEqual(len(images.calls), 24)
                self.assertEqual(first["points"], second["points"])
                self.assertTrue((root / "run/comparison.html").is_file())

    def test_pretrained_bundle_hashes(self):
        self.assertRegex(ROUTER_REVISION, r"^[0-9a-f]{40}$")  # downloads are pinned to one Hub commit
        bundle = ROOT / DEFAULT_BUNDLE
        if not (bundle / "manifest.json").exists():
            self.skipTest("released router not downloaded (tts-router download)")
        manifest = verify_bundle(bundle)
        self.assertEqual([m["path"] for m in manifest["members"]], ["seed7402", "seed7412"])

    def test_frozen_input_text(self):
        import hashlib

        values = {str(b): routing_text("__FROZEN_ROUTER_TEXT_CONTRACT_PROBE__", b) for b in (4, 8, 16)}
        raw = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(
            hashlib.sha256(raw.encode()).hexdigest(),
            "3ae725f0f2606829eb65d560f08e0e932a06c58a2a495ee8aaa145fc2fa73362",
        )

    def test_router_action_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            for action in ACTION_IDS:
                budget, roots, depth = action_shape(action)
                backend = FakeImages()
                feedback = Mock()
                feedback.propose.return_value = {"action": "FRESH_START", "edit_prompt": "fix"}
                context = StrategyContext(
                    "p",
                    ["q"],
                    backend,
                    FakeVerifier(),
                    feedback,
                    Mock(),
                    FakeVerifier(),
                    StrategyConfig(verbose=False),
                )
                result = run_strategy(action, context, Path(temp))
                self.assertEqual(result["call_counts"]["t2i"], roots)
                self.assertEqual(result["call_counts"]["i2i"], roots * depth)
                self.assertEqual(len(backend.calls), budget)

    def test_flop_unknown_geometry_and_scope(self):
        event = {
            "role": "t2i",
            "model": "generator",
            "steps": 5,
            "size": "512x512",
            "seconds": 2.0,
            "status": "ok",
        }
        profile = {
            "label": "test",
            "scope": "transformer only",
            "components": {"t2i": {"model": "generator", "size": "512x512", "tflops_per_step": 10}},
        }
        self.assertEqual(summarize([event], profile)["estimated_tflops"], 50)
        self.assertIsNone(summarize([{**event, "size": "1024x1024"}], profile)["estimated_tflops"])
        self.assertIsNone(summarize([event, {**event, "role": "feedback"}], profile)["estimated_tflops"])
        self.assertEqual(
            summarize([event, {**event, "role": "feedback"}], profile)["known_component_tflops"], 50
        )

    def test_pareto_directions(self):
        rows = [
            {"accuracy": 0.8, "cost": 1, "throughput": 4},
            {"accuracy": 0.9, "cost": 2, "throughput": 2},
            {"accuracy": 0.7, "cost": 2, "throughput": 1},
            {"accuracy": 0.8, "cost": 1, "throughput": 4},
        ]
        self.assertEqual(pareto_indices(rows, "cost"), [0, 1, 3])
        self.assertEqual(pareto_indices(rows, "throughput", maximize_x=True), [0, 1, 3])

    def test_matched_cohorts_exclude_missing_judgments(self):
        config = {"execution_signature": "x"}
        cells = [
            {"strategy": s, "budget": 4, "prompt_id": p, "seed": 1} for s in ("a", "b") for p in ("p", "q")
        ]
        records = []
        for c in cells:
            judgment = {
                "status": "ok",
                "mean_score": 1.0 if c["prompt_id"] == "q" else 0.5,
                "satisfied": False,
            }
            if c["strategy"] == "b" and c["prompt_id"] == "q":
                judgment = {"status": "error"}
            records.append(
                {
                    **c,
                    "status": "ok",
                    "summary": {
                        "elapsed_sec": 2.0,
                        "end_to_end_seconds": 3.0,
                        "evaluation_seconds": 1.0,
                        "generation_telemetry": {"estimated_tflops": 5.0, "visual_calls": 4},
                        "judgments": {"j": judgment},
                    },
                    "setup_telemetry": {"estimated_tflops": 0.0},
                }
            )
        report = make_report({"cells": cells, "config": config, "fingerprint": "f", "skipped": []}, records)
        for p in report["points"]:
            self.assertEqual(p["accuracy"], 0.5)
            self.assertEqual(p["matched_outputs"], 1)
            self.assertEqual(p["throughput_per_hour"], 1800)

    def test_plans_require_calibration_for_time(self):
        config = {
            "strategies": ["parallel_sampling"],
            "budgets": [4],
            "seeds": [1],
            "limits": {"latency_sec": 10},
        }
        prompts = [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}]
        result = plan(config, prompts)
        self.assertEqual(len(result["cells"]), 0)
        self.assertIn("no matching calibration", result["skipped"][0]["reason"])

    def test_router_plan_uses_chosen_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "decisions.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "prompt_id": "p",
                        "prompt_sha256": digest("p"),
                        "max_budget": 16,
                        "chosen_action": "b8_iterative",
                        "chosen_strategy": "b8_iterative",
                        "action_budget": 8,
                    }
                )
                + "\n"
            )
            config = {
                "strategies": ["router"],
                "budgets": [16],
                "seeds": [1],
                "limits": {},
                "router_decisions": str(path),
            }
            result = plan(config, [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
            self.assertEqual(result["cells"][0]["execution_budget"], 8)

    def test_export_group_split_and_historical_ties(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "rollouts.jsonl"
            rows = [
                {
                    "prompt_id": p,
                    "group_id": g,
                    "prompt": p,
                    "action": a,
                    "reward": r,
                    "protocol_id": "frozen",
                    "split": split,
                }
                for p, g, split in [
                    ("p1", "family1", "train"),
                    ("p1-paraphrase", "family1", "train"),
                    ("p2", "family2", "val"),
                    ("p3", "family3", "test"),
                ]
                for a, r in [("b4_iterative", 0.8), ("b4_hybrid_p2d1", 0.8)]
            ]
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            export_rollouts(
                SimpleNamespace(rollouts=source, output=root / "out", judge=None, val_fraction=0.2, seed=1)
            )
            data = json.loads((root / "out/manifest.json").read_text())
            self.assertEqual(data["counts"], {"train": 2, "val": 1, "test": 1})
            rows[-1]["split"] = "train"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                export_rollouts(
                    SimpleNamespace(
                        rollouts=source, output=root / "bad", judge=None, val_fraction=0.2, seed=1
                    )
                )


if __name__ == "__main__":
    unittest.main()
