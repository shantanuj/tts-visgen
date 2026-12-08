"""Deployment-oracle correctness without model dependencies or calls."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from allocation_trainer.oracle import (
    build_oracle_dataset,
    digest,
    evaluate_choice,
    normalize_profile,
    normalize_rollouts,
)

ACTIONS = {
    "fast": {"strategy": "parallel_sampling", "budget": 4},
    "slow": {"strategy": "iterative_refinement", "budget": 4},
    "large": {"strategy": "parallel_sampling", "budget": 16},
}


def observations():
    rows = []
    for pid, split in (("p1", "train"), ("p2", "val"), ("p3", "test")):
        for action, accuracy, latency in (("fast", 0.85, 10), ("slow", 0.95, 20), ("large", 1.0, 40)):
            for seed in (1, 2):
                rows.append(
                    {
                        "prompt_id": pid,
                        "prompt": f"A composition {pid}",
                        "split": split,
                        "group_id": pid,
                        "action": action,
                        **ACTIONS[action],
                        "seed": seed,
                        "protocol_id": "generator/judge/costs-v1",
                        "status": "ok",
                        "metrics": {
                            "accuracy": accuracy,
                            "latency_sec": latency,
                            "image_calls": ACTIONS[action]["budget"],
                            "estimated_tflops": latency * 2,
                        },
                    }
                )
    return rows


PROFILE = {
    "id": "fast-with-quality",
    "budgets": {"image_calls": 4},
    "objective": {"metric": "throughput_per_hour", "direction": "max"},
    "constraints": {"accuracy": {"min": 0.8}, "latency_sec": {"max": 30}},
}


class OracleTests(unittest.TestCase):
    def build(self, rows=None, profile=None, **kwargs):
        return build_oracle_dataset(
            observations() if rows is None else rows,
            PROFILE if profile is None else profile,
            actions=ACTIONS,
            **kwargs,
        )

    def test_throughput_subject_to_accuracy_and_budget(self):
        manifest, split, unlabeled = self.build()
        self.assertFalse(unlabeled)
        self.assertEqual(manifest["policy_action_ids"], ["fast", "slow"])
        self.assertEqual(manifest["counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(split["train"][0]["oracle_action"], "fast")
        self.assertEqual(split["train"][0]["metrics"]["fast"]["throughput_per_hour"], 360)
        self.assertEqual(split["train"][0]["metrics"]["slow"]["accuracy"], 0.95)
        self.assertEqual(manifest["coverage"]["complete_labeled_prompts"], 3)

    def test_infeasible_is_negative_not_missing(self):
        profile = copy.deepcopy(PROFILE)
        profile["constraints"]["accuracy"]["min"] = 0.9
        _, split, _ = self.build(profile=profile)
        row = split["train"][0]
        self.assertEqual(row["oracle_action"], "slow")
        self.assertEqual(row["rewards"]["fast"], -1)
        self.assertEqual(row["metrics"]["fast"]["accuracy"], 0.85)
        assessed = evaluate_choice(row, "fast", normalize_profile(profile, ACTIONS))
        self.assertFalse(assessed["feasible"])
        self.assertEqual(assessed["violation_count"], 1)
        self.assertEqual(assessed["objective_value"], 360)

    def test_missing_cost_is_not_zero_and_does_not_erase_accuracy(self):
        rows = observations()
        rows[0]["metrics"]["estimated_tflops"] = None
        profile = copy.deepcopy(PROFILE)
        profile["budgets"]["estimated_tflops"] = 100
        _, split, unlabeled = self.build(rows, profile)
        self.assertEqual(len(unlabeled), 1)
        self.assertFalse(split["train"])
        self.assertIsNone(unlabeled[0]["metrics"]["fast"]["estimated_tflops"])
        self.assertEqual(unlabeled[0]["metrics"]["fast"]["accuracy"], 0.85)
        self.assertEqual(unlabeled[0]["unknown_actions"], ["fast"])
        _, split, _ = self.build(rows)
        self.assertEqual(split["train"][0]["oracle_action"], "fast")

    def test_missing_action_requires_explicit_partial(self):
        rows = [r for r in observations() if not (r["prompt_id"] == "p1" and r["action"] == "slow")]
        _, split, unlabeled = self.build(rows)
        self.assertFalse(split["train"])
        self.assertEqual(unlabeled[0]["reason"], "incomplete_action_coverage")
        _, split, _ = self.build(rows, allow_partial=True)
        self.assertEqual(split["train"][0]["oracle_action"], "fast")
        self.assertNotIn("slow", split["train"][0]["rewards"])
        self.assertIsNone(
            evaluate_choice(split["train"][0], "slow", normalize_profile(PROFILE, ACTIONS))["feasible"]
        )

    def test_no_feasible_action_produces_no_label(self):
        profile = copy.deepcopy(PROFILE)
        profile["constraints"]["accuracy"]["min"] = 1
        _, split, unlabeled = self.build(profile=profile)
        self.assertTrue(all(not items for items in split.values()))
        self.assertEqual(len(unlabeled), 3)
        self.assertTrue(all(r["oracle_action"] is None for r in unlabeled))
        self.assertTrue(all(r["reason"] == "no_observed_feasible_action" for r in unlabeled))

    def test_repeated_seed_means_and_serial_throughput(self):
        rows = observations()
        rows[0]["metrics"]["latency_sec"] = 5
        rows[1]["metrics"]["latency_sec"] = 15
        rows[0]["metrics"]["accuracy"] = 0.7
        rows[1]["metrics"]["accuracy"] = 1
        _, split, _ = self.build(rows)
        measured = split["train"][0]["metrics"]["fast"]
        self.assertEqual(measured["latency_sec"], 10)
        self.assertEqual(measured["throughput_per_hour"], 360)
        self.assertEqual(measured["accuracy"], 0.85)
        self.assertNotEqual(measured["throughput_per_hour"], (720 + 240) / 2)

    def test_failed_seed_or_different_seed_coverage_is_not_silently_dropped(self):
        rows = observations()
        rows[0]["status"] = "error"
        _, _, unlabeled = self.build(rows)
        self.assertEqual(unlabeled[0]["sample_coverage"]["fast"]["failed"], 1)
        self.assertIsNone(evaluate_choice(unlabeled[0], "fast", normalize_profile(PROFILE, ACTIONS))["feasible"])
        _, split, _ = self.build(rows, allow_partial=True)
        self.assertEqual(split["train"][0]["oracle_action"], "slow")
        self.assertNotIn("fast", split["train"][0]["rewards"])
        rows = observations()
        rows[0]["seed"] = 99
        _, _, unlabeled = self.build(rows)
        self.assertEqual(unlabeled[0]["reason"], "unmatched_sample_coverage")

    def test_profile_idempotence_and_constraint_validation(self):
        canonical = normalize_profile(PROFILE, ACTIONS)
        self.assertEqual(digest(canonical), digest(normalize_profile(canonical, ACTIONS)))
        for bad in (
            {"constraints": {"latency_sec": {"min": 2}}},
            {"budgets": {"image_calls": True}},
            {"constraints": {"accuracy": {"min": 1.1}}},
            {"constraints": {"image_calls": {"max": float("nan")}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_profile(bad, ACTIONS)

    def test_minimize_latency_and_applicable_actions(self):
        profile = {
            "objective": {"metric": "latency_sec", "direction": "min"},
            "applicable_actions": ["slow", "large"],
            "budgets": {"image_calls": 16},
            "constraints": {"throughput_per_hour": {"min": 100}},
        }
        manifest, split, _ = self.build(profile=profile)
        self.assertEqual(manifest["policy_action_ids"], ["slow", "large"])
        self.assertEqual(split["train"][0]["oracle_action"], "slow")
        self.assertLess(
            evaluate_choice(split["train"][0], "slow", manifest["deployment_profile"])["objective_utility"], 0
        )

    def test_split_leakage_duplicate_samples_mixed_protocol_and_nonfinite_rejected(self):
        for mutation in ("same_text", "group", "sample", "protocol", "nan", "measured_budget"):
            rows = observations()
            if mutation == "same_text":
                for row in rows:
                    if row["prompt_id"] == "p2":
                        row["prompt"] = " A composition p1 "
            elif mutation == "group":
                for row in rows:
                    row["group_id"] = "one"
            elif mutation == "sample":
                rows.append(copy.deepcopy(rows[0]))
            elif mutation == "protocol":
                rows[0]["protocol_id"] = "other"
            elif mutation == "nan":
                rows[0]["metrics"]["latency_sec"] = float("nan")
            else:
                rows[0]["metrics"]["image_calls"] = 16
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.build(rows)

    def test_reward_only_historical_rows_have_unknown_timing(self):
        rows = observations()
        for row in rows:
            row["reward"] = row.pop("metrics")["accuracy"]
            row["reward_scope"] = "in_loop_selected_image_score"
        _, split, unlabeled = self.build(rows)
        self.assertFalse(split["train"])
        self.assertEqual(len(unlabeled), 3)
        profile = {"objective": {"metric": "accuracy", "direction": "max"}, "budgets": {"image_calls": 4}}
        manifest, split, unlabeled = self.build(rows, profile)
        self.assertFalse(unlabeled)
        self.assertEqual(split["train"][0]["oracle_action"], "slow")
        self.assertEqual(manifest["measurement_scopes"]["reward_scope"], ["in_loop_selected_image_score"])

    def test_comparison_normalization_uses_selected_independent_judge(self):
        report = {
            "schema": "tts-comparison/v1",
            "execution_signature": "sig",
            "records": [
                {
                    "prompt_id": "p1",
                    "prompt": "A red cube",
                    "strategy": "parallel_sampling",
                    "budget": 4,
                    "seed": 1,
                    "setup_telemetry": {"estimated_tflops": 2},
                    "summary": {
                        "elapsed_sec": 10,
                        "selection_score": 1,
                        "generation_telemetry": {"estimated_tflops": 5, "visual_calls": 4},
                        "judgments": {"heldout": {"status": "ok", "mean_score": 0.25, "satisfied": False}},
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison.json"
            path.write_text(json.dumps(report))
            row = normalize_rollouts(path, "heldout")[0]
            self.assertEqual(row["metrics"]["accuracy"], 0.25)
            self.assertEqual(row["metrics"]["estimated_tflops"], 7)
            self.assertEqual(row["metrics"]["full_solve_rate"], 0)
            report["records"][0]["setup_telemetry"]["estimated_tflops"] = None
            path.write_text(json.dumps(report))
            self.assertIsNone(normalize_rollouts(path, "heldout")[0]["metrics"]["estimated_tflops"])


if __name__ == "__main__":
    unittest.main()
