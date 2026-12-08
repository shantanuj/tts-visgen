"""Confidence tie-break (--tie-break confidence) and several plans per hybrid (--streams-per-plan)."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tt_eval_main.tt_eval import llm_clients
from tt_eval_main.tt_eval.evaluation import validate_model_spec
from tt_eval_main.tt_eval.llm_clients import OpenAICompatibleChatClient
from tt_eval_main.tt_eval.runner import _strategy_config_from_args, build_arg_parser, run_prompt
from tt_eval_main.tt_eval.schedules import schedule
from tt_eval_main.tt_eval.strategies import StrategyConfig, StrategyContext, run_strategy


class FakeImages:
    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append(("t2i", kw))
        kw["output_path"].parent.mkdir(parents=True, exist_ok=True)
        kw["output_path"].write_bytes(b"x")

    def edit(self, **kw):
        self.calls.append(("i2i", kw))
        kw["output_path"].parent.mkdir(parents=True, exist_ok=True)
        kw["output_path"].write_bytes(b"x")


class ConfidenceClient:
    """P(yes) by state index (from the image file name); records every request."""

    def __init__(self, by_index):
        self.by_index = by_index
        self.calls = []

    def yes_probability(self, *, question, image_path):
        index = int(Path(image_path).name.split("_")[1])
        self.calls.append((question, index))
        return self.by_index.get(index, 0.5)


class Verifier:
    """Every image passes every question (all states tie), unless scores are given per state index."""

    def __init__(self, vlm, scores=None):
        self.vlm = vlm
        self.scores = scores or {}

    def verify(self, *, image_path, prompt, questions):
        index = int(Path(image_path).name.split("_")[1])
        score = self.scores.get(index, 1.0)
        return {"mean_score": score, "satisfied": score == 1.0,
                "checks": [{"question": q, "score": int(score == 1.0)} for q in questions]}


def context(config, verifier, planner=None):
    feedback = Mock()
    feedback.propose.return_value = {"action": "CONTINUE", "edit_prompt": "fix it"}
    if planner is None:
        planner = Mock()
        planner.plan_exact.side_effect = lambda prompt, n: {"steps": [f"stage {i}" for i in range(n)]}
    return StrategyContext("target", ["Q1?", "Q2?"], FakeImages(), verifier, feedback, planner, verifier, config)


class TieBreakTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_keeps_the_earliest_and_asks_nothing(self):
        client = ConfidenceClient({5: 0.99})
        result = run_strategy("P", context(StrategyConfig(budget=8, verbose=False), Verifier(client)), self.root)
        self.assertEqual(result["best_state_index"], 0)
        self.assertNotIn("tie_break", result)
        self.assertEqual(client.calls, [])

    def test_confidence_picks_the_most_confident_tied_state(self):
        client = ConfidenceClient({5: 0.99, 6: 0.99})
        config = StrategyConfig(budget=8, verbose=False, tie_break="confidence")
        result = run_strategy("P", context(config, Verifier(client)), self.root)
        self.assertEqual(result["best_state_index"], 5)  # 6 is as confident; the earlier one wins
        record = result["tie_break"]
        self.assertEqual(record["tied_state_indices"], list(range(8)))
        self.assertEqual(record["yes_probability_calls"], 16)
        self.assertEqual(len(client.calls), 16)
        self.assertAlmostEqual(record["log_p_yes"][5], 2 * math.log(0.99))
        self.assertEqual((self.root / "parallel_sampling" / "final.png").resolve(),
                         Path(result["states"][5]["image_path"]))

    def test_only_states_tied_at_the_top_are_compared(self):
        client = ConfidenceClient({1: 0.99, 3: 0.2})
        verifier = Verifier(client, scores={i: 0.5 for i in range(8) if i not in (3, 6)})
        config = StrategyConfig(budget=8, verbose=False, tie_break="confidence")
        result = run_strategy("P", context(config, verifier), self.root)
        self.assertEqual(result["tie_break"]["tied_state_indices"], [3, 6])
        self.assertEqual(result["best_state_index"], 6)  # 3 is less confident than the default 0.5

    def test_near_equal_confidence_keeps_the_earliest(self):
        client = ConfidenceClient({i: 1.0 - 1e-12 * (i % 3) for i in range(8)} | {6: 1.0 - 1e-3})
        config = StrategyConfig(budget=8, verbose=False, tie_break="confidence")
        result = run_strategy("P", context(config, Verifier(client)), self.root)
        self.assertEqual(result["best_state_index"], 0)  # 1e-12 differences are noise; 6 is clearly less sure

    def test_a_single_best_state_needs_no_tie_break(self):
        client = ConfidenceClient({})
        verifier = Verifier(client, scores={i: 0.5 for i in range(8) if i != 4})
        config = StrategyConfig(budget=8, verbose=False, tie_break="confidence")
        result = run_strategy("P", context(config, verifier), self.root)
        self.assertEqual(result["best_state_index"], 4)
        self.assertNotIn("tie_break", result)
        self.assertEqual(client.calls, [])


class PlansPerStreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_schedule_counts_one_planner_call_per_plan(self):
        self.assertEqual(schedule("P-SS-IR", 32, streams=4, streams_per_plan=2).counts()["planner"], 2)
        self.assertEqual(schedule("P-SS-IR", 24, streams=3, streams_per_plan=2).counts()["planner"], 2)
        self.assertEqual(schedule("P-SS-IR", 32, streams=4).counts()["planner"], 1)
        self.assertEqual(schedule("P-SS", 8, streams=4, streams_per_plan=1).counts()["planner"], 4)
        self.assertEqual(schedule("SS-IR", 16, streams_per_plan=1).counts()["planner"], 1)
        with self.assertRaises(ValueError):
            schedule("P-SS-IR", 32, streams=4, streams_per_plan=0)

    def test_each_group_of_streams_follows_its_own_plan(self):
        planner = Mock()
        made = []

        def plan_exact(prompt, n):
            made.append(n)
            return {"steps": [f"plan{len(made)} stage {i}" for i in range(n)]}

        planner.plan_exact.side_effect = plan_exact
        config = StrategyConfig(budget=32, streams=4, streams_per_plan=2, verbose=False)
        result = run_strategy("P-SS-IR", context(config, Verifier(ConfidenceClient({})), planner), self.root)
        self.assertEqual(made, [2, 2])
        self.assertEqual(result["call_counts"]["planner"], 2)
        self.assertEqual(result["topology"]["plans"], 2)
        self.assertEqual(len(result["plans"]), 2)
        for state in result["states"]:
            if state["kind"] == "construction":
                expected = "plan1" if state["stream"] < 2 else "plan2"
                self.assertIn(expected, state["prompt"])
        directory = self.root / "parallel_step_by_step_refinement" / "json"
        self.assertTrue((directory / "shared_plan.json").is_file())
        self.assertTrue((directory / "plan_01.json").is_file())

    def test_default_shares_one_plan(self):
        config = StrategyConfig(budget=32, streams=4, verbose=False)
        result = run_strategy("P-SS-IR", context(config, Verifier(ConfidenceClient({}))), self.root)
        self.assertEqual(result["call_counts"]["planner"], 1)
        self.assertNotIn("plans", result)
        self.assertNotIn("plans", result["topology"])


class ClientAndRunnerTests(unittest.TestCase):
    def test_yes_probability_request_and_parsing(self):
        client = OpenAICompatibleChatClient(
            base_url="http://server/v1", model="m",
            options={"extra_body": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
                     "confidence_template_kwargs": {"reasoning_effort": "none"}},
        )
        top = [{"token": "yes", "logprob": math.log(0.6)}, {"token": " Yes", "logprob": math.log(0.1)},
               {"token": "no", "logprob": math.log(0.2)}, {"token": "maybe", "logprob": math.log(0.1)}]
        body = {"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "a.png"
            image.write_bytes(b"\x89PNG")
            with patch.object(llm_clients, "_post_json", return_value=(body, {})) as post:
                p = client.yes_probability(question="Is there a cat?", image_path=image)
        self.assertAlmostEqual(p, 0.7 / 0.9)
        payload = post.call_args[0][1]
        self.assertEqual(payload["max_tokens"], 1)
        self.assertTrue(payload["continue_final_message"])
        self.assertFalse(payload["add_generation_prompt"])
        self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "none"})
        self.assertEqual(payload["messages"][-1], {"role": "assistant", "content": ""})

    def test_missing_logprobs_is_a_clear_error(self):
        client = OpenAICompatibleChatClient(base_url="http://server/v1", model="m")
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "a.png"
            image.write_bytes(b"\x89PNG")
            with (
                patch.object(llm_clients, "_post_json", return_value=({"choices": [{}]}, {})),
                self.assertRaisesRegex(RuntimeError, "log-probabilities"),
            ):
                client.yes_probability(question="q", image_path=image)

    def test_cli_flags_reach_the_strategy_config(self):
        args = build_arg_parser().parse_args(["--prompt", "x"])
        config = _strategy_config_from_args(args)
        self.assertEqual((config.tie_break, config.streams_per_plan), ("earliest", None))
        args = build_arg_parser().parse_args(
            ["--prompt", "x", "--tie-break", "confidence", "--streams-per-plan", "2", "--streams", "4"]
        )
        config = _strategy_config_from_args(args)
        self.assertEqual((config.tie_break, config.streams_per_plan, config.streams), ("confidence", 2, 4))

    def test_confidence_option_is_a_valid_model_option(self):
        spec = {"provider": "local_openai", "model": "m",
                "options": {"confidence_template_kwargs": {"reasoning_effort": "none"}}}
        validate_model_spec(spec)
        with self.assertRaises(ValueError):
            validate_model_spec({"provider": "local_openai", "model": "m",
                                 "options": {"confidence_template_kwargs": "none"}})

    def test_confidence_needs_a_local_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = build_arg_parser().parse_args(
                ["--prompt", "x", "--strategies", "P", "--tie-break", "confidence",
                 "--tt-verifier-provider", "openai_responses", "--tt-verifier-model", "gpt-6-luna",
                 "--output-root", tmp, "--symlink-root", tmp]
            )
            with self.assertRaisesRegex(ValueError, "tie-break confidence"):
                run_prompt(args)


if __name__ == "__main__":
    unittest.main()
