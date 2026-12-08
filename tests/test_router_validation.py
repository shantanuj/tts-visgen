import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from allocation_trainer.router_data import export_rollouts
from allocation_trainer.router_train import validate_continuation
from tt_eval_main.tt_eval.comparison import digest, load_config, plan, run_plan, validate_router_decision


class RouterValidationTests(unittest.TestCase):
    def decision(self, **overrides):
        return {
            "prompt_id": "p",
            "prompt_sha256": digest("p"),
            "max_budget": 4,
            "chosen_action": "b4_iterative",
            "chosen_strategy": "b4_iterative",
            "action_budget": 4,
            **overrides,
        }

    def test_reject_fixed_action_budget_bypass_before_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "routes.jsonl"
            path.write_text(
                json.dumps(self.decision(chosen_action="b16_iterative", chosen_strategy="b16_iterative"))
                + "\n"
            )
            config = {
                "strategies": ["router"],
                "budgets": [4],
                "seeds": [1],
                "limits": {"image_calls": 4},
                "router_decisions": str(path),
            }
            with self.assertRaisesRegex(ValueError, "fixed budget"):
                plan(config, [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])

    def test_reject_malformed_or_unsupported_decisions(self):
        invalid = [
            None,
            [],
            {},
            self.decision(action_budget=True),
            self.decision(action_budget=0),
            self.decision(max_budget=4.0),
            self.decision(action_budget=8),
            self.decision(chosen_strategy="sampler_depth"),
            self.decision(chosen_strategy="iterative_refinement,parallel_sampling"),
            self.decision(chosen_strategy="b4_hybrid_p2d1"),
            self.decision(inference_seconds=-1),
            self.decision(estimated_tflops=float("nan")),
            self.decision(chosen_action="custom", chosen_strategy="not_a_strategy", action_budget=8, max_budget=8),
        ]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_router_decision(row)

    def test_custom_action_id_and_strategy_alias_are_valid(self):
        result = validate_router_decision(
            self.decision(chosen_action="fast-draw", chosen_strategy="parallel")
        )
        self.assertEqual(result["chosen_strategy"], "parallel_sampling")
        self.assertEqual(result["chosen_action"], "fast-draw")

    def test_router_decisions_bind_calibration_and_cannot_change_after_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            routes, config = root / "routes.jsonl", root / "config.json"
            routes.write_text(json.dumps(self.decision(bundle_manifest_sha256="a" * 64)) + "\n")
            config.write_text(
                json.dumps({"strategies": ["router"], "budgets": [4], "router_decisions": str(routes)})
            )
            first = load_config(config)
            manifest = plan(first, [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
            routes.write_text(json.dumps(self.decision(bundle_manifest_sha256="b" * 64)) + "\n")
            second = load_config(config)
            self.assertNotEqual(first["execution_signature"], second["execution_signature"])
            with self.assertRaisesRegex(ValueError, "changed after planning"):
                run_plan(manifest, root / "run")

    def test_mutable_judge_configuration_is_rechecked_before_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            judges, config = root / "judges.json", root / "config.json"
            judges.write_text('{"judges": []}')
            config.write_text(
                json.dumps(
                    {
                        "strategies": ["parallel_sampling"],
                        "budgets": [4],
                        "runner_args": ["--judges-config", str(judges)],
                    }
                )
            )
            manifest = plan(load_config(config), [{"prompt_id": "p", "prompt": "p", "questions": ["q"]}])
            judges.write_text('{"judges": [{"name": "changed"}]}')
            with self.assertRaisesRegex(ValueError, "changed after planning"):
                run_plan(manifest, root / "run")

    def test_calibration_policy_identity_transfers_prompts_but_binds_budget_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            routes, config = root / "routes.jsonl", root / "config.json"
            config.write_text(
                json.dumps({"strategies": ["router"], "budgets": [4, 16], "router_decisions": str(routes)})
            )
            rows = [
                self.decision(bundle_manifest_sha256="a" * 64),
                self.decision(max_budget=16, bundle_manifest_sha256="b" * 64),
            ]
            routes.write_text("".join(json.dumps(r) + "\n" for r in rows))
            first = load_config(config)
            for r in rows:
                r.update(prompt_id="another-prompt", prompt_sha256=digest("another prompt"))
            routes.write_text("".join(json.dumps(r) + "\n" for r in rows))
            second = load_config(config)
            self.assertEqual(first["execution_signature"], second["execution_signature"])
            self.assertNotEqual(first["bound_files"], second["bound_files"])
            rows[0]["bundle_manifest_sha256"], rows[1]["bundle_manifest_sha256"] = (
                rows[1]["bundle_manifest_sha256"],
                rows[0]["bundle_manifest_sha256"],
            )
            routes.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertNotEqual(first["execution_signature"], load_config(config)["execution_signature"])

    def test_export_rejects_undeployable_action_definition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "rollouts.jsonl"
            for overrides in ({"budget": 4}, {"strategy": "parallel_sampling"}):
                row = {
                    "prompt_id": "p",
                    "prompt": "p",
                    "protocol_id": "test",
                    "action": "b16_iterative",
                    "reward": 1,
                    **overrides,
                }
                path.write_text(json.dumps(row) + "\n")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    export_rollouts(
                        SimpleNamespace(
                            rollouts=path, output=root / "data", judge=None, val_fraction=0.2, seed=1
                        )
                    )

    def test_continuation_rejects_changed_action_semantics(self):
        parent = {
            "schema": "tts-router/v1",
            "contract": "strategy_actions_v1",
            "action_ids": ["a", "b"],
            "base_model": "base",
            "base_revision": "rev",
            "max_length": 512,
            "actions": {
                "a": {"strategy": "parallel_sampling", "budget": 4},
                "b": {"strategy": "iterative_refinement", "budget": 4},
            },
        }
        validate_continuation(parent, parent)
        changed = {
            **parent,
            "actions": {**parent["actions"], "a": {"strategy": "parallel_sampling", "budget": 8}},
        }
        with self.assertRaisesRegex(ValueError, "strategies and budgets"):
            validate_continuation(parent, changed)


if __name__ == "__main__":
    unittest.main()
