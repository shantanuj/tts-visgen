import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tt_eval_main.tt_eval.evaluation import JudgePanel, StructuredQuestionVerifier, attach_judgments
from tt_eval_main.tt_eval.image_backends import resolve_image_settings
from tt_eval_main.tt_eval.llm_clients import OpenAIResponsesClient
from tt_eval_main.tt_eval.runner import (
    _parse_strategies,
    _provider_settings_from_args,
    build_arg_parser,
    run_prompt,
)
from tt_eval_main.tt_eval.schedules import HYBRID_NAMES, construction_prompt, schedule
from tt_eval_main.tt_eval.strategies import StrategyConfig, StrategyContext, run_strategy


class FakeImages:
    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append(("t2i", kw))
        kw["output_path"].parent.mkdir(parents=True, exist_ok=True)
        kw["output_path"].write_bytes(str(len(self.calls)).encode())

    def edit(self, **kw):
        self.calls.append(("i2i", kw))
        kw["output_path"].parent.mkdir(parents=True, exist_ok=True)
        kw["output_path"].write_bytes(str(len(self.calls)).encode())


class FakeVerifier:
    def verify(self, **kw):
        return {
            "mean_score": 1.0,
            "satisfied": True,
            "checks": [{"question": q, "score": 1} for q in kw["questions"]],
        }


# Paper (App. N) call graphs at B=4 and B=16: (T2I roots, critic calls, planner calls).
PAPER_CALL_GRAPHS = {
    "parallel_iterative": {4: (2, 2, 0), 16: (2, 14, 0)},
    "parallel_step_by_step": {4: (2, 0, 1), 16: (2, 0, 1)},
    "step_by_step_refinement": {4: (1, 2, 1), 16: (1, 12, 1)},
    "parallel_step_by_step_refinement": {4: (2, 2, 1), 16: (2, 12, 1)},
    "step_by_step_parallel": {4: (2, 0, 1), 16: (2, 0, 1)},
    "depth_outside_breadth": {4: (2, 1, 0), 16: (2, 7, 0)},
}


def make_context(backend, config, feedback=None):
    if feedback is None:
        feedback = Mock()
        feedback.propose.return_value = {"action": "STOP", "edit_prompt": ""}
    planner = Mock()
    planner.plan_exact.side_effect = lambda prompt, n: {"steps": [f"stage {i}" for i in range(n)]}
    return StrategyContext("target", ["Question?"], backend, FakeVerifier(), feedback, planner, FakeVerifier(), config)


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = self.root / "in.png"
        self.image.write_bytes(b"image")

    def tearDown(self):
        self.tmp.cleanup()

    def test_paper_call_graphs(self):
        for name, graphs in PAPER_CALL_GRAPHS.items():
            for budget, (roots, critic, planner) in graphs.items():
                with self.subTest(name=name, budget=budget):
                    counts = schedule(name, budget).counts()
                    self.assertEqual(
                        counts,
                        {"t2i": roots, "i2i": budget - roots, "verifier": budget, "critic": critic,
                         "planner": planner, "total_visual": budget},
                    )

    def test_budgets_are_configurable_and_infeasible_ones_rejected(self):
        self.assertEqual(schedule("parallel_iterative", 12, streams=3).refinements, 3)
        self.assertEqual(schedule("parallel_step_by_step_refinement", 8).construction, 2)
        self.assertEqual(schedule("step_by_step_refinement", 6, refinements=2).construction, 2)
        self.assertEqual(schedule("step_by_step_parallel", 9, candidates=3).steps, 3)
        self.assertEqual(schedule("iterative_refinement", 5).counts()["critic"], 4)
        for name, budget, options in (
            ("parallel_iterative", 7, {}),
            ("depth_outside_breadth", 9, {}),
            ("step_by_step_refinement", 6, {"refinements": 3}),
            ("parallel_step_by_step", 4, {"streams": 3}),
        ):
            with self.subTest(name=name, budget=budget), self.assertRaises(ValueError):
                schedule(name, budget, **options)

    def test_hybrid_budgets_and_topology(self):
        for budget in (4, 8, 16):
            for name in sorted(HYBRID_NAMES):
                with self.subTest(name=name, budget=budget):
                    backend = FakeImages()
                    context = make_context(backend, StrategyConfig(budget=budget, verbose=False))
                    planner_calls = context.planner
                    result = run_strategy(name, context, self.root / str(budget))
                    self.assertEqual(result["call_counts"], schedule(name, budget).counts())
                    self.assertEqual(len(backend.calls), budget)
                    self.assertEqual(
                        result["best_state_index"], 0
                    )  # earliest tie; full budget despite solve/STOP
                    if name in ("depth_outside_breadth", "step_by_step_parallel"):
                        for i in range(2, budget, 2):
                            self.assertEqual(
                                result["states"][i]["parent_index"], result["states"][i + 1]["parent_index"]
                            )
                    else:
                        for state in result["states"]:
                            if state["parent_index"] is not None:
                                self.assertEqual(
                                    state["stream"], result["states"][state["parent_index"]]["stream"]
                                )
                    self.assertEqual(planner_calls.plan_exact.call_count, result["call_counts"]["planner"])

    def test_comparison_plan_skips_infeasible_budgets(self):
        from tt_eval_main.tt_eval.comparison import plan

        config = {
            "strategies": ["parallel_iterative", "iterative_refinement"],
            "budgets": [3, 6],
            "seeds": [1],
            "limits": {},
            "runner_args": ["--streams", "3"],
        }
        result = plan(config, [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
        planned = sorted((c["strategy"], c["budget"]) for c in result["cells"])
        self.assertEqual(
            planned,
            [("iterative_refinement", 3), ("iterative_refinement", 6), ("parallel_iterative", 3),
             ("parallel_iterative", 6)],
        )
        config["runner_args"] = ["--streams", "4"]
        result = plan(config, [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
        self.assertEqual({(s["strategy"], s["budget"]) for s in result["skipped"]},
                         {("parallel_iterative", 3), ("parallel_iterative", 6)})
        self.assertTrue(all("cannot be split" in s["reason"] for s in result["skipped"]))

    def test_step_prompt_modes(self):
        for mode in ("full", "step"):
            backend = FakeImages()
            context = make_context(backend, StrategyConfig(budget=3, step_prompt=mode, verbose=False))
            run_strategy("step_by_step", context, self.root / mode)
            prompts = [kw["prompt"] for _, kw in backend.calls]
            self.assertEqual(prompts[0], construction_prompt("target", "stage 0", first=True, mode=mode))
            self.assertEqual(prompts[2], construction_prompt("target", "stage 2", first=False, mode=mode))
            self.assertEqual(all("Full target image: target" in p for p in prompts), mode == "full")
            self.assertTrue(all("stage" in p for p in prompts))

    def test_strict_judge_ids(self):
        client = Mock(last_call={})
        verifier = StructuredQuestionVerifier(client, name="test")
        for raw in (
            "{}",
            '{"q0000":"yes"}',
            '{"q0000":"yes","q0001":"maybe"}',
            '{"q0000":"yes","q0000":"no","q0001":"no"}',
        ):
            client.chat.return_value = raw
            with self.assertRaises(ValueError):
                verifier.verify(image_path=self.image, prompt="p", questions=["a", "b"])
        client.chat.return_value = '{"q0001":"no","q0000":"yes"}'
        value = verifier.verify(image_path=self.image, prompt="p", questions=["a", "b"])
        self.assertEqual(value["mean_score"], 0.5)
        self.assertEqual([c["question"] for c in value["checks"]], ["a", "b"])
        client.chat.return_value = '```json\n{"q0001":"no","q0000":"yes"}\n```'
        self.assertEqual(verifier.verify(image_path=self.image, prompt="p", questions=["a", "b"])["mean_score"], 0.5)
        client.chat.return_value = 'My guess:\n{"q0001":"no","q0000":"yes"}'
        with self.assertRaises(ValueError):
            verifier.verify(image_path=self.image, prompt="p", questions=["a", "b"])

    def test_panel_cache_errors_and_identity(self):
        spec = {"name": "a", "provider": "local_openai", "model": "test"}
        client = Mock(last_call={})
        client.chat.return_value = '{"q0000":"yes"}'
        with patch("tt_eval_main.tt_eval.evaluation.client_from_spec", return_value=client):
            panel = JudgePanel([spec], "a")
        kwargs = {"image_path": self.image, "prompt": "p", "questions": ["a"], "output_dir": self.root / "judges"}
        one = panel.evaluate(**kwargs)
        self.assertEqual(panel.evaluate(**kwargs), one)
        self.assertEqual(client.chat.call_count, 1)
        self.image.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            panel.evaluate(**kwargs)
        client.chat.side_effect = RuntimeError("truncated")
        kwargs["output_dir"] = self.root / "failed"
        failures = panel.evaluate(**kwargs)
        result = {"final_score": 1.0}
        attach_judgments(result, failures, "a")
        self.assertIsNone(result["final_score"])
        self.assertEqual(result["selection_score"], 1.0)

    def test_model_preset_and_endpoint_resolution(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            ["--image-provider", "flux", "--final-verifier-provider", "openai_responses"]
        )
        settings = _provider_settings_from_args(args)
        self.assertIn("FLUX", settings.t2i_model)
        self.assertEqual(settings.final_verifier_base_url, "https://api.openai.com/v1")
        args = parser.parse_args(["--image-preset", "qwen-original", "--t2i-model", "custom"])
        self.assertEqual(resolve_image_settings(args)["t2i_model"], "custom")
        self.assertEqual(resolve_image_settings(args)["i2i_model"], "Qwen/Qwen-Image-Edit")
        with self.assertRaises(ValueError):
            _parse_strategies("P-IR,parallel_iterative")

    def test_unified_presets_share_one_server_and_take_card_defaults(self):
        parser = build_arg_parser()
        args = parser.parse_args(["--image-preset", "qwen-image-2.1"])
        settings = _provider_settings_from_args(args)
        self.assertEqual(settings.t2i_model, "Qwen/Qwen-Image-2.1")
        self.assertEqual(settings.i2i_model, settings.t2i_model)
        self.assertEqual(settings.i2i_base_url, settings.t2i_base_url)
        self.assertEqual((args.generation_steps, args.edit_steps, args.true_cfg_scale), (40, 40, 1.0))
        args = parser.parse_args(["--image-preset", "flux-2-klein", "--t2i-base-url", "http://h:9000", "--edit-steps", "6"])
        settings = _provider_settings_from_args(args)
        self.assertEqual(settings.i2i_base_url, "http://h:9000")
        self.assertEqual((args.generation_steps, args.edit_steps), (4, 6))
        args = parser.parse_args(["--image-preset", "qwen-2512"])
        settings = _provider_settings_from_args(args)
        self.assertEqual(settings.i2i_base_url, "http://127.0.0.1:8009")
        self.assertEqual((args.generation_steps, args.edit_steps, args.true_cfg_scale), (50, 50, 5.0))
        args = parser.parse_args([])
        self.assertEqual(_provider_settings_from_args(args).t2i_model, "Qwen/Qwen-Image-2.1")
        with self.assertRaisesRegex(ValueError, "fixed 8-step"):
            _provider_settings_from_args(parser.parse_args(["--image-preset", "qwen-image-2.1-turbo", "--edit-steps", "50"]))
        args = parser.parse_args(["--image-preset", "gpt-image-2.6-sunburst"])
        self.assertEqual(_provider_settings_from_args(args).image_model, "gpt-image-2.6-sunburst")

    def test_default_vlm_roles_answer_without_thinking(self):
        from tt_eval_main.tt_eval.runner import DEFAULT_QWEN_VL_OPTIONS, _component_specs

        args = build_arg_parser().parse_args([])
        specs = _component_specs(args, _provider_settings_from_args(args))
        self.assertEqual({spec["options"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] for spec in specs.values()}, {False})
        args = build_arg_parser().parse_args(["--tt-verifier-model", "other/vlm"])
        specs = _component_specs(args, _provider_settings_from_args(args))
        self.assertNotIn("options", specs["tt_verifier"])
        self.assertEqual(specs["question"]["options"], DEFAULT_QWEN_VL_OPTIONS)

    def test_flux_dev_uses_distilled_guidance_without_true_cfg(self):
        from tt_eval_main.tt_eval.image_backends import build_image_backend

        parser = build_arg_parser()
        args = parser.parse_args(["--image-preset", "flux-dev"])
        settings = _provider_settings_from_args(args)
        self.assertEqual((args.generation_steps, args.edit_steps, args.true_cfg_scale), (50, 50, 1.0))
        self.assertEqual((settings.t2i_guidance_scale, settings.i2i_guidance_scale), (3.5, 2.5))
        backend = build_image_backend(
            provider=settings.image_provider, t2i_base_url=settings.t2i_base_url, i2i_base_url=settings.i2i_base_url,
            t2i_model=settings.t2i_model, i2i_model=settings.i2i_model, image_model=None, api_key_env=None,
            timeout=5, t2i_guidance_scale=settings.t2i_guidance_scale, i2i_guidance_scale=settings.i2i_guidance_scale,
        )
        response = Mock(status_code=200)
        response.json.return_value = {"data": [{"b64_json": "aGk="}]}
        with tempfile.TemporaryDirectory() as tmp, patch(
            "tt_eval_main.tt_eval.image_backends.requests.post", return_value=response
        ) as post:
            image = Path(tmp) / "in.png"
            image.write_bytes(b"x")
            backend.generate(prompt="p", output_path=Path(tmp) / "a.png", size="512x512", steps=50,
                             true_cfg_scale=1.0, seed=1)
            self.assertEqual(post.call_args.kwargs["json"]["guidance_scale"], 3.5)
            backend.edit(prompt="p", input_image_path=image, output_path=Path(tmp) / "b.png", size="512x512",
                         steps=50, true_cfg_scale=1.0, seed=1)
            self.assertEqual(post.call_args.kwargs["data"]["guidance_scale"], "2.5")
        args = parser.parse_args(["--image-preset", "flux-dev", "--i2i-guidance-scale", "3.0", "--true-cfg-scale", "5"])
        settings = _provider_settings_from_args(args)
        self.assertEqual((settings.i2i_guidance_scale, args.true_cfg_scale), (3.0, 5.0))
        settings = _provider_settings_from_args(parser.parse_args(["--image-preset", "qwen-2512"]))
        self.assertIsNone(settings.t2i_guidance_scale)

    def test_responses_api_payload_and_truncation(self):
        client = OpenAIResponsesClient(
            base_url="http://local/v1", model="judge", options={"reasoning_effort": "high"}
        )
        complete = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}],
        }
        with patch("tt_eval_main.tt_eval.llm_clients._post_json", return_value=(complete, {})) as post:
            self.assertEqual(
                client.chat(system_prompt="s", user_prompt="u", image_path=self.image, response_schema={}),
                "{}",
            )
            url, payload, _, _ = post.call_args.args
            self.assertTrue(url.endswith("/responses"))
            self.assertNotIn("temperature", payload)
            self.assertEqual(payload["text"]["format"]["type"], "json_schema")
            self.assertEqual(payload["input"][0]["content"][0]["type"], "input_image")
        with patch(
            "tt_eval_main.tt_eval.llm_clients._post_json", return_value=({"status": "incomplete"}, {})
        ), self.assertRaises(RuntimeError):
            client.chat(system_prompt="s", user_prompt="u")

    def test_runner_final_judge_does_not_change_selection(self):
        questions = self.root / "questions.json"
        questions.write_text('["Question?"]')
        judge_config = self.root / "panel.json"
        judge_config.write_text(
            json.dumps(
                {
                    "primary": "strict",
                    "judges": [
                        {"name": "strict", "provider": "local_openai", "model": "strict"},
                        {"name": "other", "provider": "local_openai", "model": "other"},
                    ],
                }
            )
        )
        clients = {}

        def make_client(spec, timeout):
            client = Mock(last_call={})
            client.chat.return_value = '{"q0000":"no"}' if spec["model"] == "strict" else '{"q0000":"yes"}'
            clients[spec["model"]] = client
            return client

        args = build_arg_parser().parse_args(
            [
                "--prompt",
                "p",
                "--strategies",
                "parallel_sampling",
                "--budget",
                "2",
                "--questions-json",
                str(questions),
                "--judges-config",
                str(judge_config),
                "--output-root",
                str(self.root / "runs"),
                "--symlink-root",
                str(self.root / "links"),
                "--quiet",
            ]
        )
        with (
            patch("tt_eval_main.tt_eval.runner.build_image_backend", return_value=FakeImages()),
            patch("tt_eval_main.tt_eval.runner.client_from_spec", side_effect=make_client),
            patch("tt_eval_main.tt_eval.evaluation.client_from_spec", side_effect=make_client),
            patch("tt_eval_main.tt_eval.runner.StructuredQuestionVerifier", return_value=FakeVerifier()),
        ):
            result = run_prompt(args)
        item = result["strategies"][0]
        self.assertEqual(result["resolved_models"]["final_verifier"]["model"], "strict")
        self.assertEqual(item["selection_score"], 1.0)
        self.assertEqual(item["final_score"], 0.0)
        self.assertEqual(item["best_state_index"], 0)
        self.assertEqual(item["judgments"]["other"]["mean_score"], 1.0)
        self.assertEqual(item["generation_telemetry"]["visual_calls"], 2)
        self.assertEqual(clients["strict"].chat.call_count, 1)


if __name__ == "__main__":
    unittest.main()
