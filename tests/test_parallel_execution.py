import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from tt_eval_main.tt_eval.llm_clients import OpenAICompatibleChatClient
from tt_eval_main.tt_eval.strategies import StrategyConfig, StrategyContext, run_strategy
from tt_eval_main.tt_eval.telemetry import summarize


class ConcurrentImages:
    """Barriers require actual overlapping dispatch, without timing assertions."""

    def __init__(self, parties=None, reverse_first=False):
        self.barrier = threading.Barrier(parties) if parties else None
        self.lock = threading.Lock()
        self.active = 0
        self.maximum = 0
        self.completed = []
        self.reverse_first = reverse_first
        self.second_finished = threading.Event()

    def generate(self, **kwargs):
        self._call(**kwargs)

    def edit(self, **kwargs):
        if not kwargs["input_image_path"].is_file():
            raise AssertionError("Edit dispatched before its parent existed")
        self._call(**kwargs)

    def _call(self, **kwargs):
        index = int(kwargs["output_path"].name.split("_")[1])
        with self.lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)
        try:
            if self.barrier:
                self.barrier.wait(timeout=5)
            if self.reverse_first and index == 0 and not self.second_finished.wait(5):
                raise AssertionError("Independent second image was not dispatched")
            kwargs["output_path"].parent.mkdir(parents=True, exist_ok=True)
            kwargs["output_path"].write_bytes(str(index).encode())
            with self.lock:
                self.completed.append(index)
            if index == 1:
                self.second_finished.set()
        finally:
            with self.lock:
                self.active -= 1


class Verifier:
    def verify(self, **kwargs):
        return {
            "checks": [{"question": q, "score": 1} for q in kwargs["questions"]],
            "mean_score": 1.0,
            "satisfied": True,
        }


class Feedback:
    def propose(self, **kwargs):
        if not kwargs["image_path"].is_file() or kwargs["verification"]["mean_score"] != 1.0:
            raise AssertionError("Feedback dispatched before its verified parent")
        return {"action": "CONTINUE", "edit_prompt": "keep the target"}


class Planner:
    def plan_exact(self, prompt, count):
        return {"steps": ["stage"] * count}


def context(images, *, budget=4, workers=2):
    return StrategyContext(
        "target", ["q"], images, Verifier(), Feedback(), Planner(), Verifier(),
        StrategyConfig(budget=budget, parallel_workers=workers, verbose=False),
    )


class ParallelExecutionTests(unittest.TestCase):
    def test_parallel_roots_overlap_but_ties_use_logical_indices(self):
        images = ConcurrentImages(parties=4, reverse_first=True)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_strategy("parallel_sampling", context(images, workers=4), Path(tmp))
            self.assertEqual(images.maximum, 4)
            self.assertLess(images.completed.index(1), images.completed.index(0))
            self.assertEqual(result["best_state_index"], 0)
            self.assertEqual([s["index"] for s in result["states"]], list(range(4)))
            self.assertEqual(len({s["image_path"] for s in result["states"]}), 4)
            self.assertEqual(result["call_counts"]["total_visual"], 4)

    def test_parallel_streams_preserve_parents_and_feedback_records(self):
        for name in ("P-IR", "P-SS", "P-SS-IR", "b16_hybrid_p2d7"):
            with self.subTest(strategy=name), tempfile.TemporaryDirectory() as tmp:
                images = ConcurrentImages(parties=2)
                result = run_strategy(name, context(images, budget=16), Path(tmp))
                self.assertEqual(images.maximum, 2)
                self.assertEqual(result["best_state_index"], 0)
                self.assertEqual(result["call_counts"]["total_visual"], 16)
                for state in result["states"]:
                    expected_parent = None if state["index"] in (0, 8) else state["index"] - 1
                    self.assertEqual(state["parent_index"], expected_parent)
                directory = Path(tmp) / result["strategy"]
                records = [json.loads(p.read_text()) for p in (directory / "json").glob("feedback_*.json")]
                self.assertEqual(len(records), result["call_counts"]["critic"])
                self.assertEqual({r["index"] for r in records}, set(range(len(records))))
                events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
                self.assertEqual({e["index"] for e in events}, set(range(16)))

    def test_depth_outside_breadth_siblings_overlap_after_parent_selection(self):
        images = ConcurrentImages(parties=2)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_strategy("DoB", context(images, budget=16), Path(tmp))
            self.assertEqual(images.maximum, 2)
            for first in range(2, 16, 2):
                parents = [result["states"][i]["parent_index"] for i in (first, first + 1)]
                self.assertEqual(parents, [first - 2, first - 2])
            self.assertEqual(result["best_state_index"], 0)

    def test_worker_limit_and_sequential_dependencies(self):
        for name, workers in (("parallel_sampling", 1), ("iterative_refinement", 4)):
            with self.subTest(strategy=name), tempfile.TemporaryDirectory() as tmp:
                images = ConcurrentImages()
                result = run_strategy(name, context(images, workers=workers), Path(tmp))
                self.assertEqual(images.maximum, 1)
                self.assertEqual(result["max_concurrent_streams"], 1)
        images = ConcurrentImages(parties=2)
        with tempfile.TemporaryDirectory() as tmp:
            run_strategy("parallel_sampling", context(images, budget=8, workers=2), Path(tmp))
        self.assertEqual(images.maximum, 2)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "positive integer"):
            run_strategy("parallel_sampling", context(ConcurrentImages(), workers=0), Path(tmp))

    def test_shared_client_receipts_are_thread_local(self):
        client = OpenAICompatibleChatClient(base_url="http://test/v1", model="test")
        after_call = threading.Barrier(2)

        def response(url, payload, headers, timeout):
            text = payload["messages"][-1]["content"]
            return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}, {"id": text}

        def worker(text):
            result = client.chat(system_prompt="s", user_prompt=text)
            after_call.wait(timeout=5)
            return result, client.last_call["id"]

        with (
            patch("tt_eval_main.tt_eval.llm_clients._post_json", side_effect=response),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            results = list(executor.map(worker, ["first", "second"]))
        self.assertEqual(results, [("first", "first"), ("second", "second")])
        self.assertEqual(client.last_call, {})

    def test_retried_requests_do_not_claim_a_complete_flop_estimate(self):
        event = {"role": "feedback", "model": "m", "seconds": 1.0, "status": "ok", "call": {"attempts": 2}}
        profile = {"label": "p", "scope": "s", "components": {"feedback": {"model": "m", "tflops_per_call": 10}}}
        result = summarize([event], profile)
        self.assertIsNone(result["estimated_tflops"])
        self.assertEqual(result["retry_affected_calls"], 1)
        self.assertEqual(result["unestimated_roles"], ["feedback"])
        self.assertIn("retried_requests_have_unknown_server_work", result["flops_uncertainty_reasons"])
        self.assertEqual(summarize([{**event, "call": {"attempts": 1}}], profile)["estimated_tflops"], 10)


if __name__ == "__main__":
    unittest.main()
