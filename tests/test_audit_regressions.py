import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_strategies import FakeImages, FakeVerifier

from tt_eval_main.tt_eval.comparison import load_config, plan, run_plan
from tt_eval_main.tt_eval.components import _parse_yes_no_response
from tt_eval_main.tt_eval.image_backends import LocalImageBackend, _healthy


class AuditRegressionTests(unittest.TestCase):
    def test_legacy_answers_cannot_be_reused_by_position(self):
        questions = ["Is it red?", "Is it blue?"]
        for raw in (
            "Is it blue?: yes\nunrelated: no",
            "Is it red?: yes",
            "Is it red?: yes\nIs it red?: no\nIs it blue?: yes",
            "Is it red?: yesterday\nIs it blue?: no",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _parse_yes_no_response(raw, questions)
        checks = _parse_yes_no_response("Is it blue?: no\nIs it red?: yes", questions)
        self.assertEqual([c["score"] for c in checks], [1, 0])

    def test_image_health_and_fallback_enforce_model(self):
        with patch("tt_eval_main.tt_eval.image_backends.requests.get") as get:
            get.return_value = Mock(status_code=404)
            self.assertFalse(_healthy("http://test"))
            get.return_value = Mock(status_code=200)
            get.return_value.json.return_value = {"model_loaded": False}
            self.assertFalse(_healthy("http://test"))
            get.return_value.json.return_value = {"model_loaded": True, "model_name": "other"}
            with self.assertRaises(ValueError):
                _healthy("http://test", "wanted")
            backend = LocalImageBackend(t2i_model="wanted")
            with patch("tt_eval_main.tt_eval.image_backends.requests.post") as post:
                post.return_value = Mock(status_code=400, text="Requested model is not served")
                with self.assertRaises(RuntimeError):
                    backend.generate(prompt="p", output_path=Path("unused.png"), size="512x512", steps=1, true_cfg_scale=1, seed=1)
                self.assertEqual(post.call_count, 1)

    def test_judge_retry_freezes_images_and_successful_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            panel = root / "panel.json"
            panel.write_text(json.dumps({"primary": "good", "judges": [
                {"name": name, "provider": "local_openai", "model": name}
                for name in ("good", "retry")
            ]}))
            config = root / "config.json"
            config.write_text(json.dumps({"strategies": ["parallel_sampling"], "budgets": [4], "seeds": [1],
                                          "runner_args": ["--quiet", "--judges-config", str(panel)]}))
            manifest = plan(load_config(config), [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
            images = FakeImages()
            good = Mock(last_call={})
            good.chat.return_value = '{"q0000":"yes"}'
            retry = Mock(last_call={})
            retry.chat.side_effect = RuntimeError("temporary judge failure")

            def client(spec, timeout):
                return retry if spec["model"] == "retry" else good

            with (
                patch("tt_eval_main.tt_eval.runner.build_image_backend", return_value=images),
                patch("tt_eval_main.tt_eval.runner.client_from_spec", side_effect=client),
                patch("tt_eval_main.tt_eval.evaluation.client_from_spec", side_effect=client),
                patch("tt_eval_main.tt_eval.runner.StructuredQuestionVerifier", return_value=FakeVerifier()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                first = run_plan(manifest, root / "run")
                self.assertEqual(first["failed_cells"], 1)
                self.assertEqual(len(images.calls), 4)
                original = next((root / "run/runs").glob("*/summary.json"))
                original_bytes = original.read_bytes()
                retry.chat.side_effect = None
                retry.chat.return_value = '{"q0000":"no"}'
                second = run_plan(manifest, root / "run", retry_failed=True)
                self.assertEqual(second["failed_cells"], 0)
                self.assertEqual(len(images.calls), 4)
                self.assertEqual(good.chat.call_count, 1)
                self.assertEqual(retry.chat.call_count, 2)
                self.assertEqual(original.read_bytes(), original_bytes)
                record = json.loads(next((root / "run/records").glob("*.json")).read_text())
                self.assertEqual(record["judge_retry_count"], 1)
                summary = record["summary"]
                self.assertEqual(summary["evaluation_source"], "rejudge_frozen_selection")
                self.assertEqual(summary["evaluation_telemetry"]["calls"], {"judge:good": 1, "judge:retry": 2})


if __name__ == "__main__":
    unittest.main()
