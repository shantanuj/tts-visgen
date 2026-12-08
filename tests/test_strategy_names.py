"""Readable names must preserve execution, routing contracts, and resumable plans."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from allocation_trainer.oracle import normalize_actions, normalize_profile
from tt_eval_main.tt_eval.comparison import load_config, plan, validate_routed_strategy
from tt_eval_main.tt_eval.runner import _parse_strategies
from tt_eval_main.tt_eval.schedules import DISPLAY_NAMES, normalize_name
from tt_eval_main.tt_eval.strategies import StrategyConfig, StrategyContext, run_strategy
from tt_eval_main.tt_eval.strategy_names import display_name

COMPOSITION_ALIASES = {label: name for name, label in DISPLAY_NAMES.items() if "(" in label}


class StrategyNamesTests(unittest.TestCase):
    def test_cli_names_and_duplicate_aliases(self):
        for readable, canonical in COMPOSITION_ALIASES.items():
            with self.subTest(name=readable):
                self.assertEqual(_parse_strategies(readable), [canonical])
                self.assertEqual(validate_routed_strategy(readable, 4), canonical)
                self.assertEqual(normalize_name(readable.upper().replace("(", "( ")), canonical)
                self.assertEqual(display_name(canonical), readable)
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    _parse_strategies(f"{readable},{canonical}")
        self.assertEqual(_parse_strategies("parallel"), ["parallel_sampling"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            _parse_strategies("parallel(parallel)")

    def test_readable_aliases_keep_plan_fingerprints(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            prompts = [{"prompt_id": "p", "prompt": "A scene", "questions": ["A scene?"]}]
            results = []
            for names in (list(COMPOSITION_ALIASES), list(COMPOSITION_ALIASES.values())):
                path.write_text(json.dumps({"strategies": names, "budgets": [4, 16], "seeds": [42]}))
                results.append(plan(load_config(path), prompts))
            self.assertEqual(results[0], results[1])

    def test_router_actions_and_profile_masks_normalize_to_existing_contract(self):
        actions = normalize_actions(
            {
                "sample": {"strategy": "parallel", "budget": 4},
                "hybrid": {"strategy": "parallel(iterative_refinement)", "budget": 4},
            }
        )
        self.assertEqual(actions["sample"]["strategy"], "parallel_sampling")
        self.assertEqual(actions["hybrid"]["strategy"], "parallel_iterative")
        canonical = normalize_profile({"applicable_strategies": ["parallel_iterative"]}, actions)
        readable = normalize_profile({"applicable_strategies": ["parallel(iterative_refinement)"]}, actions)
        self.assertEqual(canonical, readable)
        self.assertEqual(normalize_profile(readable, actions), readable)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            normalize_profile(
                {"applicable_strategies": ["parallel_iterative", "parallel(iterative_refinement)"]}, actions
            )

    def test_readable_and_old_names_execute_identical_hybrid_graphs(self):
        def context(budget):
            def write_image(**kwargs):
                kwargs["output_path"].write_bytes(b"fixture")

            images = Mock()
            images.generate.side_effect = write_image
            images.edit.side_effect = write_image
            verifier = Mock()
            verifier.verify.return_value = {
                "mean_score": 1.0,
                "satisfied": True,
                "checks": [{"question": "q", "score": 1}],
            }
            feedback = Mock()
            feedback.propose.return_value = {"action": "CONTINUE", "edit_prompt": "Repair the image"}
            planner = Mock()
            planner.plan_exact.side_effect = lambda prompt, n: {"steps": [f"Stage {i}" for i in range(n)]}
            return StrategyContext(
                "Scene",
                ["q"],
                images,
                verifier,
                feedback,
                planner,
                verifier,
                StrategyConfig(budget=budget, verbose=False),
            )

        with tempfile.TemporaryDirectory() as directory:
            for budget in (4, 16):
                for readable, canonical in COMPOSITION_ALIASES.items():
                    with self.subTest(name=readable, budget=budget):
                        old = run_strategy(canonical, context(budget), Path(directory) / "old" / str(budget))
                        new = run_strategy(readable, context(budget), Path(directory) / "new" / str(budget))
                        for key in (
                            "strategy",
                            "topology",
                            "call_counts",
                            "best_state_index",
                            "feedback",
                            "plan",
                        ):
                            self.assertEqual(old[key], new[key])

                        def trace(result):
                            return [
                                {k: v for k, v in state.items() if k != "image_path"}
                                for state in result["states"]
                            ]

                        self.assertEqual(trace(old), trace(new))


if __name__ == "__main__":
    unittest.main()
