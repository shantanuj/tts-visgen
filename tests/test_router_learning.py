"""Deployment training must optimize measured objectives without oracle masks."""

import copy
import unittest

from allocation_trainer.oracle import digest, normalize_profile
from allocation_trainer.router import eligible_action_ids, validate_deployment_policy
from allocation_trainer.router_train import summarize_validation, validate_training_rows


def manifest():
    result = {
        "action_ids": ["fast", "accurate", "large"],
        "contract": "strategy_actions_v1",
        "actions": {
            "fast": {"strategy": "parallel_sampling", "budget": 4},
            "accurate": {"strategy": "iterative_refinement", "budget": 4},
            "large": {"strategy": "iterative_refinement", "budget": 8},
        },
        "policy_action_ids": ["fast", "accurate"],
        "deployment_profile": {
            "id": "throughput-with-accuracy-floor",
            "objective": {"metric": "throughput_per_hour", "direction": "max"},
            "budgets": {"image_calls": 4},
            "constraints": {"accuracy": {"min": 0.8}},
        },
    }
    result["deployment_profile"] = normalize_profile(result["deployment_profile"], result["actions"])
    result["deployment_profile_id"] = result["deployment_profile"]["id"]
    result["deployment_profile_sha256"] = digest(result["deployment_profile"])
    return result


def row():
    return {
        "prompt_id": "p",
        "prompt_group_id": "p",
        "prompt": "A red cube",
        "max_budget": 4,
        "oracle_action": "accurate",
        "rewards": {"fast": -1.0, "accurate": 1.0},
        "observed_actions": ["fast", "accurate"],
        "feasible_actions": ["accurate"],
    }


def outcome(feasible, value=None, violations=None):
    return {"evaluation": {
        "feasible": feasible,
        "objective_value": value,
        "objective_utility": value,
        "violation_count": violations,
    }}


class DeploymentLearningTests(unittest.TestCase):
    def test_deployable_mask_does_not_leak_oracle_feasibility(self):
        # Fast failed the measured accuracy floor, but that outcome cannot be
        # consulted when choosing a route for a new prompt.
        self.assertEqual(eligible_action_ids(manifest(), row()), ["fast", "accurate"])
        self.assertEqual(eligible_action_ids(manifest(), {**row(), "allowed_actions": ["fast"]}), ["fast"])
        with self.assertRaisesRegex(ValueError, "No action"):
            eligible_action_ids(manifest(), {**row(), "allowed_actions": ["large"]})

    def test_prediction_rejects_profile_override_or_changed_budget(self):
        for extra in (
            {"max_budget": 8},
            {"max_budget": True},
            {"deployment_profile_id": "accuracy-only"},
            {"deployment_profile": {"id": "replacement"}},
            {"allowed_actions": ["missing"]},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                eligible_action_ids(manifest(), {**row(), **extra})

    def test_unbound_router_cannot_claim_profile_support(self):
        unbound = manifest()
        del unbound["deployment_profile"]
        with self.assertRaisesRegex(ValueError, "not trained"):
            eligible_action_ids(unbound, {**row(), "deployment_profile_id": "custom"})

    def test_bundle_cannot_relabel_profile_or_bypass_applicability(self):
        validate_deployment_policy(manifest())
        changed = manifest()
        changed["deployment_profile"]["constraints"]["accuracy"]["min"] = 0.1
        with self.assertRaisesRegex(ValueError, "identity or hash"):
            validate_deployment_policy(changed)
        changed = manifest()
        changed["policy_action_ids"].append("large")
        with self.assertRaisesRegex(ValueError, "action mask"):
            validate_deployment_policy(changed)

    def test_checkpoint_optimizes_true_objective_with_floor_first(self):
        profile = manifest()["deployment_profile"]
        fast_wrong, _ = summarize_validation([outcome(False, 100, 1)], profile)
        valid_slower, metrics = summarize_validation([outcome(True, 10, 0)], profile)
        valid_faster, _ = summarize_validation([outcome(True, 20, 0)], profile)
        unknown, coverage = summarize_validation([outcome(None)], profile)
        self.assertGreater(valid_slower, fast_wrong)
        self.assertGreater(valid_faster, valid_slower)
        self.assertGreater(fast_wrong, unknown)
        self.assertEqual(metrics["validation_mean_objective"], 10)
        self.assertEqual(coverage["validation_uncovered_rows"], 1)

    def test_infeasible_are_negatives_missing_stay_masked(self):
        validate_training_rows(manifest(), {"train": [row()]})
        invalid = row()
        invalid["observed_actions"] = ["accurate"]
        with self.assertRaisesRegex(ValueError, "Unobserved"):
            validate_training_rows(manifest(), {"train": [invalid]})
        invalid = row()
        invalid["oracle_action"] = "fast"
        with self.assertRaisesRegex(ValueError, "feasible oracle_action"):
            validate_training_rows(manifest(), {"train": [invalid]})

    def test_test_split_and_text_duplicates_cannot_leak(self):
        original = row()
        duplicate = copy.deepcopy(original)
        with self.assertRaisesRegex(ValueError, "split leakage"):
            validate_training_rows(manifest(), {"train": [original], "test": [duplicate]})
        duplicate["prompt_group_id"] = "other"
        duplicate["prompt"] = " a RED   cube "
        with self.assertRaisesRegex(ValueError, "Identical prompt"):
            validate_training_rows(manifest(), {"train": [original], "test": [duplicate]})

    def test_unlabeled_rows_also_obey_split_isolation(self):
        original = row()
        unlabel = {**row(), "oracle_action": None, "split": "test"}
        unlabel.pop("rewards")
        with self.assertRaisesRegex(ValueError, "split leakage"):
            validate_training_rows(manifest(), {"train": [original]}, [unlabel])
        unlabel["prompt_group_id"] = "unlabel"
        unlabel["prompt_id"] = "unlabel"
        with self.assertRaisesRegex(ValueError, "Identical prompt"):
            validate_training_rows(manifest(), {"train": [original]}, [unlabel])
        unlabel["prompt"] = "A blue sphere"
        validate_training_rows(manifest(), {"train": [original]}, [unlabel])

    def test_no_feasible_and_unknown_rows_stay_in_validation_denominator(self):
        profile = manifest()["deployment_profile"]
        outcomes = [outcome(True, 10, 0), outcome(False, 100, 1), outcome(None)]
        _, metrics = summarize_validation(outcomes, profile)
        self.assertEqual(metrics["validation_rows"], 3)
        self.assertEqual(metrics["validation_feasible_fraction"], 1 / 3)
        self.assertEqual(metrics["validation_coverage"], 2 / 3)
        self.assertEqual(metrics["validation_constraint_violations"], 1)


if __name__ == "__main__":
    unittest.main()
