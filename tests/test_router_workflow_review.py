"""Independent workflow checks for imports, incomplete sweeps and exact action grids."""

import json
import tempfile
import unittest
from pathlib import Path

from allocation_trainer import workflow

ACTIONS = {
    "parallel4": {"strategy": "parallel_sampling", "budget": 4},
    "iterative8": {"strategy": "iterative_refinement", "budget": 8},
}


def write(path, value):
    path.write_text(json.dumps(value))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def config(root, source="rollouts", path=None, **extra):
    value = {
        "source": {"kind": source, "path": str(path or root / "observations.jsonl")},
        "actions": ACTIONS,
        "deployment": {"objective": {"metric": "accuracy", "direction": "max"},
                       "budgets": {"image_calls": 8}},
        "judge": "final",
        "split": {"val_fraction": .2, "test_fraction": .2, "seed": 17},
        **extra,
    }
    path = root / "workflow.json"
    write(path, value)
    return workflow.load_config(path)


def cell(pid, split, action, seed=42):
    spec = ACTIONS[action]
    return {"prompt_id": pid, "prompt": f"Image prompt {pid}", "group_id": pid,
            "split": split, "strategy": spec["strategy"], "executed_strategy": spec["strategy"],
            "budget": spec["budget"], "execution_budget": spec["budget"], "seed": seed,
            "cell_id": f"{pid}-{action}-{seed}", "questions": ["Is the subject present?"]}


def record(item, status="ok"):
    if status != "ok":
        return {**item, "status": status, "error": "fixture failure"}
    return {**item, "status": "ok", "setup_telemetry": {"estimated_tflops": 0},
            "summary": {"elapsed_sec": 12, "generation_telemetry": {
                "visual_calls": item["budget"], "estimated_tflops": 20,
                "flops_scope": "fixture complete pipeline"},
                "judgments": {"final": {"status": "ok", "mean_score": .75, "satisfied": False}}}}


def comparison(root, *, with_plan=True):
    cells = [cell(pid, split, action) for pid, split in (("p1", "train"), ("p2", "val"), ("p3", "test")) for action in ACTIONS]
    report = {"schema": "tts-comparison/v1", "execution_signature": "same-execution-protocol",
              "plan_fingerprint": "frozen-plan", "planned_cells": len(cells),
              "recorded_cells": 4, "failed_cells": 0,
              "records": [record(c) for c in cells[:4]]}
    path = root / "comparison.json"
    write(path, report)
    if with_plan:
        write(root / "plan.json", {"fingerprint": "frozen-plan", "cells": cells,
                                  "config": {"execution_signature": report["execution_signature"]}})
    return path, report, cells


class RouterWorkflowReviewTests(unittest.TestCase):
    def test_custom_rollout_import_honors_requested_test_fraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for index in range(10):
                for action, spec in ACTIONS.items():
                    rows.append({"prompt_id": f"p{index}", "prompt": f"Imported image prompt {index}",
                                 "action": action, **spec, "reward": .8,
                                 "protocol_id": "frozen-import", "seed": 42})
            (root / "observations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = workflow.export_dataset(config(root), root / "data")
            self.assertEqual(result["counts"], {"train": 6, "val": 2, "test": 2})
            groups = {split: {r["prompt_group_id"] for r in read_rows(root / "data" / f"{split}.jsonl")} for split in ("train", "val", "test")}
            self.assertFalse(groups["train"] & groups["val"])
            self.assertFalse(groups["test"] & (groups["train"] | groups["val"]))

    def test_partial_comparison_requires_plan_to_preserve_unrun_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _, _ = comparison(root, with_plan=False)
            with self.assertRaisesRegex(ValueError, "(?i)plan"):
                workflow.export_dataset(config(root, path=path), root / "data")

    def test_adjacent_plan_must_match_report_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _, _ = comparison(root)
            planned = json.loads((root / "plan.json").read_text())
            planned["fingerprint"] = "different-plan-same-model-settings"
            write(root / "plan.json", planned)
            with self.assertRaisesRegex(ValueError, "(?i)(plan|fingerprint)"):
                workflow.export_dataset(config(root, path=path), root / "data")

    def test_entirely_unrun_prompt_remains_unlabeled_in_original_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _, _ = comparison(root)
            result = workflow.export_dataset(config(root, path=path), root / "data")
            self.assertEqual(result["counts"], {"train": 1, "val": 1, "test": 0})
            missing = read_rows(root / "data" / "unlabeled.jsonl")
            self.assertEqual(len(missing), 1)
            self.assertEqual((missing[0]["prompt_id"], missing[0]["split"]), ("p3", "test"))
            self.assertIsNone(missing[0]["oracle_action"])
            self.assertEqual(set(missing[0]["unknown_actions"]), set(ACTIONS))
            self.assertTrue(all(v["valid"] == 0 and v["failed"] == 1 for v in missing[0]["sample_coverage"].values()))

    def test_failed_action_not_discarded_when_other_action_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, report, cells = comparison(root)
            report["records"][0] = record(cells[0], "error")
            report["failed_cells"] = 1
            write(path, report)
            result = workflow.export_dataset(config(root, path=path), root / "data")
            self.assertEqual(result["counts"]["train"], 0)
            missing = {r["prompt_id"]: r for r in read_rows(root / "data" / "unlabeled.jsonl")}
            self.assertEqual(missing["p1"]["reason"], "incomplete_action_coverage")
            self.assertEqual(missing["p1"]["sample_coverage"]["parallel4"]["failed"], 1)
            self.assertEqual(missing["p1"]["observed_actions"], ["iterative8"])

    def test_collection_uses_exact_configured_pairs_not_cartesian_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"prompt_id": f"p{i}", "prompt": f"Prompt {i}", "questions": ["Present?"]} for i in range(5)]
            source = root / "prompts.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            cfg = config(root, "prompts", source, collection={"seeds": [3, 9], "runner_args": []})
            prepared = workflow.prepare_collection(cfg, root / "collection")
            self.assertEqual(len(prepared["cells"]), 20)
            self.assertEqual({(r["strategy"], r["budget"]) for r in prepared["cells"]},
                             {(v["strategy"], v["budget"]) for v in ACTIONS.values()})
            self.assertEqual({r["seed"] for r in prepared["cells"]}, {3, 9})
            self.assertEqual(sum(r["execution_budget"] for r in prepared["cells"]), 120)


    def test_resume_rejects_changed_prompt_source_before_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"prompt_id": f"p{i}", "prompt": f"Prompt {i}", "questions": ["Present?"]} for i in range(5)]
            source = root / "prompts.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            cfg = config(root, "prompts", source)
            output = root / "collection"
            first = workflow.prepare_collection(cfg, output)
            self.assertEqual(first["fingerprint"], workflow.prepare_collection(cfg, output)["fingerprint"])
            rows[0]["prompt"] = "Changed prompt after original plan"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "Collection inputs changed"):
                workflow.prepare_collection(cfg, output)

    def test_evaluation_includes_unlabeled_test_prompt_as_uncovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, _, _ = comparison(root)
            data = root / "data"
            workflow.export_dataset(config(root, path=path), data)
            manifest = json.loads((data / "manifest.json").read_text())
            request = read_rows(data / "test-prompts.jsonl")[0]
            self.assertEqual(request["prompt_id"], "p3")
            predictions = root / "predictions.jsonl"
            predictions.write_text(json.dumps({"prompt_id": "p3", "chosen_action": "parallel4",
                "prompt_sha256": workflow.digest(request["prompt"]),
                "deployment_profile_sha256": manifest["deployment_profile_sha256"]}) + "\n")
            result = workflow.evaluate_predictions(data, predictions, "test", root / "evaluation.json")
            self.assertEqual(result["evaluation_rows"], 1)
            self.assertEqual(result["evaluation_uncovered_rows"], 1)
            self.assertEqual(result["evaluation_coverage"], 0)
            self.assertIsNone(result["evaluation_mean_objective"])
            predictions.write_text("")
            with self.assertRaisesRegex(ValueError, "every prompt"):
                workflow.evaluate_predictions(data, predictions, "test", root / "missing-evaluation.json")


if __name__ == "__main__":
    unittest.main()
