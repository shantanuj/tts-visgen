"""Empirical, deployment-specific router labels from measured strategy rollouts.

The oracle is the best *observed* action for each prompt. Constraints apply to
seed-averaged prompt/action measurements, not a population-level guarantee.
Unknown costs stay unknown; they are never interpreted as free computation.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from tt_eval_main.tt_eval.comparison import validate_routed_strategy
from tt_eval_main.tt_eval.router_contract import ACTION_IDS, action_shape

METRICS = {
    "accuracy",
    "full_solve_rate",
    "latency_sec",
    "throughput_per_hour",
    "image_calls",
    "estimated_tflops",
}
ALIASES = {
    "visual_calls": "image_calls",
    "latency_mean_sec": "latency_sec",
    "throughput": "throughput_per_hour",
    "full_solve": "full_solve_rate",
}
THROUGHPUT_SCOPE = (
    "serial selected outputs/hour = 3600 / mean deployment latency; not concurrent serving capacity"
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _finite(value, name, *, nonnegative=True):
    if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{name} must be a finite {'nonnegative ' if nonnegative else ''}number")
    return float(value)


def _metric(name):
    name = ALIASES.get(name, name)
    if name not in METRICS:
        raise ValueError(f"Unsupported metric: {name}; choose from {sorted(METRICS)}")
    return name


def normalize_actions(actions):
    """Validate executable action definitions without changing classifier order."""
    if not isinstance(actions, dict) or not actions:
        raise ValueError("Provide at least one action definition")
    result = {}
    for action, definition in actions.items():
        if not isinstance(action, str) or not action or not isinstance(definition, dict):
            raise ValueError("Invalid action definition")
        budget = definition.get("budget")
        if type(budget) is not int or budget < 1:
            raise ValueError("Action budget must be a positive integer")
        strategy = validate_routed_strategy(definition.get("strategy", action), budget)
        if action in ACTION_IDS and (strategy != action or budget != action_shape(action)[0]):
            raise ValueError("Fixed router action conflicts with strategy or budget")
        result[action] = {"strategy": strategy, "budget": budget}
    return result


def normalize_profile(profile, actions):
    """Canonicalize one objective, metric bounds, and the global action mask.

    Example: ``objective={metric: throughput_per_hour, direction: max}``,
    ``constraints={accuracy: {min: .8}, latency_sec: {max: 30}}``.
    Budgets are upper bounds per selected output. ``min_latency`` is deliberately
    unsupported: a latency requirement should normally be a maximum.
    """
    actions = normalize_actions(actions)
    if not isinstance(profile, dict):
        raise ValueError("Deployment profile must be an object")
    allowed = {
        "id",
        "objective",
        "budgets",
        "constraints",
        "applicable_strategies",
        "applicable_actions",
        "min_accuracy",
        "min_throughput",
        "max_latency_sec",
        "max_image_calls",
        "max_estimated_tflops",
    }
    if set(profile) - allowed:
        raise ValueError(f"Unknown deployment profile settings: {sorted(set(profile) - allowed)}")
    objective = profile.get("objective", {"metric": "accuracy", "direction": "max"})
    if not isinstance(objective, dict) or set(objective) != {"metric", "direction"}:
        raise ValueError("objective needs exactly metric and direction")
    objective = {"metric": _metric(objective["metric"]), "direction": objective["direction"]}
    if objective["direction"] not in ("min", "max"):
        raise ValueError("Objective direction must be min or max")
    constraints = {}
    source = profile.get("constraints", {})
    if not isinstance(source, dict):
        raise ValueError("constraints must map metric names to min/max bounds")
    for metric, bounds in source.items():
        metric = _metric(metric)
        if (
            metric in constraints
            or not isinstance(bounds, dict)
            or not bounds
            or set(bounds) - {"min", "max"}
        ):
            raise ValueError("Each metric needs unique min/max bounds")
        if metric == "latency_sec" and "min" in bounds:
            raise ValueError("Use a maximum latency ceiling, not minimum latency")
        constraints[metric] = {key: _finite(value, f"{metric}.{key}") for key, value in bounds.items()}
    for key, metric, bound in (
        ("min_accuracy", "accuracy", "min"),
        ("min_throughput", "throughput_per_hour", "min"),
        ("max_latency_sec", "latency_sec", "max"),
        ("max_image_calls", "image_calls", "max"),
        ("max_estimated_tflops", "estimated_tflops", "max"),
    ):
        if key in profile:
            if bound in constraints.get(metric, {}):
                raise ValueError(f"Duplicate constraint {key}")
            constraints.setdefault(metric, {})[bound] = _finite(profile[key], key)
    budgets = profile.get("budgets", {})
    if not isinstance(budgets, dict) or set(budgets) - {"image_calls", "latency_sec", "estimated_tflops"}:
        raise ValueError("Budgets support image_calls, latency_sec, estimated_tflops")
    budgets = dict(budgets)
    budgets.setdefault("image_calls", max(spec["budget"] for spec in actions.values()))
    if type(budgets["image_calls"]) is not int or budgets["image_calls"] < 1:
        raise ValueError("Image-call budget must be a positive integer")
    for metric, value in budgets.items():
        _finite(value, f"budgets.{metric}")
        previous = constraints.setdefault(metric, {}).get("max")
        constraints[metric]["max"] = float(min(previous, value) if previous is not None else value)
    for metric, bounds in constraints.items():
        if bounds.get("min", 0) > bounds.get("max", float("inf")):
            raise ValueError(f"Conflicting bounds for {metric}")
        if metric in ("accuracy", "full_solve_rate") and any(v > 1 for v in bounds.values()):
            raise ValueError(f"{metric} bounds must be in [0,1]")
    result = {"objective": objective, "budgets": budgets, "constraints": constraints}
    for key, available in (
        ("applicable_actions", set(actions)),
        ("applicable_strategies", {v["strategy"] for v in actions.values()}),
    ):
        selected = profile.get(key)
        if (
            key == "applicable_strategies"
            and isinstance(selected, list)
            and selected
            and all(isinstance(v, str) for v in selected)
        ):
            from tt_eval_main.tt_eval.runner import _parse_strategies

            selected = _parse_strategies(",".join(selected))
        if selected is not None and (
            not isinstance(selected, list)
            or not selected
            or any(not isinstance(v, str) for v in selected)
            or len(selected) != len(set(selected))
            or set(selected) - available
        ):
            raise ValueError(f"{key} must be a nonempty, unique subset of configured {key}")
        result[key] = sorted(selected) if selected is not None else None
    identity = profile.get("id") or digest(result)[:16]
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("Deployment id must be a nonempty string")
    result["id"] = identity
    if not policy_actions(result, actions):
        raise ValueError("Deployment profile allows no actions")
    return result


def policy_actions(profile, actions):
    """Static applicability only; empirical accuracy never masks predictions."""
    maximum = min(
        profile["budgets"]["image_calls"],
        profile.get("constraints", {}).get("image_calls", {}).get("max", float("inf")),
    )
    minimum = profile.get("constraints", {}).get("image_calls", {}).get("min", 0)
    return [
        a
        for a, spec in actions.items()
        if minimum <= spec["budget"] <= maximum
        and (profile.get("applicable_actions") is None or a in profile["applicable_actions"])
        and (
            profile.get("applicable_strategies") is None
            or spec["strategy"] in profile["applicable_strategies"]
        )
    ]


def normalize_rollouts(path, judge=None):
    """Read comparison.json or metric-bearing JSONL, preserving invalid cells.

    Historical reward-only JSONL is valid for accuracy/image-call objectives. It
    cannot supply a wall-time or FLOP target until those measurements are added.
    """
    path = Path(path)
    if path.suffix != ".json":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    report = json.loads(path.read_text())
    if report.get("schema") != "tts-comparison/v1" or not report.get("execution_signature"):
        raise ValueError("Expected a comparison report with execution_signature")
    if not judge:
        raise ValueError("Select one independent final --judge for oracle accuracy")
    known_judges = {
        name for record in report["records"] for name in record.get("summary", {}).get("judgments", {})
    }
    if known_judges and judge not in known_judges:
        raise ValueError(
            f"Selected judge {judge!r} is absent from the report; available: {sorted(known_judges)}"
        )
    result = []
    for record in report["records"]:
        if record["strategy"] == "router":
            continue
        strategy = record.get("executed_strategy", record["strategy"])
        budget = record["budget"]
        action = strategy if strategy in ACTION_IDS else f"b{budget}_{strategy}"
        summary = record.get("summary", {})
        judgment = summary.get("judgments", {}).get(judge, {})
        telemetry = summary.get("generation_telemetry", {})
        setup = record.get("setup_telemetry", {})
        components = [telemetry.get("estimated_tflops"), setup.get("estimated_tflops")]
        flops = (
            sum(components) if all(type(v) in (int, float) and math.isfinite(v) for v in components) else None
        )
        valid = judgment.get("status") == "ok"
        result.append(
            {
                "prompt_id": record["prompt_id"],
                "prompt": record["prompt"],
                "group_id": record.get("group_id") or record["prompt_id"],
                "split": record.get("split"),
                "action": action,
                "strategy": strategy,
                "budget": budget,
                "seed": record.get("seed"),
                "status": "ok" if valid else "invalid",
                "protocol_id": report["execution_signature"] + ":judge:" + judge,
                "metrics": {
                    "accuracy": judgment.get("mean_score") if valid else None,
                    "full_solve_rate": float(judgment["satisfied"])
                    if valid and type(judgment.get("satisfied")) is bool
                    else None,
                    "latency_sec": summary.get("elapsed_sec"),
                    "image_calls": telemetry.get("visual_calls"),
                    "estimated_tflops": flops,
                },
                "provenance": {
                    "source": str(path),
                    "execution_signature": report["execution_signature"],
                    "plan_fingerprint": report.get("plan_fingerprint"),
                    "cell_id": record.get("cell_id"),
                    "judge": judge,
                    "judge_protocol": judgment.get("protocol"),
                    "flops_profile": telemetry.get("flops_profile"),
                    "flops_scope": telemetry.get("flops_scope"),
                    "latency_scope": "generation, in-loop verification, planning and feedback; excludes independent final judges and question setup",
                    "flops_scope_additions": "includes amortized question setup; excludes independent final judges",
                    "throughput_scope": THROUGHPUT_SCOPE,
                },
            }
        )
    return result


def _observations(rows):
    actions, prompts, groups, splits = {}, {}, {}, {}
    samples, text_owners, protocols, identities = defaultdict(list), {}, set(), set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError("Every rollout must be an object")
        pid, prompt, action = raw.get("prompt_id"), raw.get("prompt"), raw.get("action")
        if (
            not isinstance(pid, str)
            or not pid
            or not isinstance(prompt, str)
            or not prompt.strip()
            or not isinstance(action, str)
            or not action
        ):
            raise ValueError("Each rollout needs nonempty prompt_id, prompt, and action")
        if pid in prompts and prompts[pid] != prompt:
            raise ValueError("Prompt ID maps to multiple texts")
        prompts[pid] = prompt
        group = raw.get("group_id") or raw.get("prompt_group_id") or pid
        if not isinstance(group, str) or not group or (pid in groups and groups[pid] != group):
            raise ValueError("Invalid or conflicting prompt group")
        groups[pid] = group
        text = " ".join(prompt.casefold().split())
        if text in text_owners and text_owners[text] != group:
            raise ValueError("Identical prompt text spans groups")
        text_owners[text] = group
        split = raw.get("split")
        if split is not None:
            if split not in ("train", "val", "test") or (group in splits and splits[group] != split):
                raise ValueError("Invalid split or prompt group crosses splits")
            splits[group] = split
        protocol = raw.get("protocol_id")
        if not isinstance(protocol, str) or not protocol:
            raise ValueError("Every rollout needs explicit protocol_id")
        protocols.add(protocol)
        budget = raw.get("budget", action_shape(action)[0] if action in ACTION_IDS else None)
        spec = normalize_actions({action: {"strategy": raw.get("strategy", action), "budget": budget}})[
            action
        ]
        if action in actions and actions[action] != spec:
            raise ValueError("Inconsistent action definition")
        actions[action] = spec
        sample_id = raw.get("sample_id", raw.get("seed"))
        if sample_id is not None:
            identity = (pid, action, str(sample_id))
            if identity in identities:
                raise ValueError("Duplicate prompt/action/sample identity")
            identities.add(identity)
        metrics = {}
        source = raw.get("metrics", {})
        if not isinstance(source, dict):
            raise ValueError("metrics must be an object")
        source = dict(source)
        for metric in METRICS | set(ALIASES):
            if metric in raw and metric not in source:
                source[metric] = raw[metric]
        if "reward" in raw and "accuracy" not in source:
            source["accuracy"] = raw["reward"]
        source.setdefault("image_calls", budget)
        for metric, value in source.items():
            metric = _metric(metric)
            if metric in metrics:
                raise ValueError("Duplicate metric alias")
            metrics[metric] = _finite(value, metric) if value is not None else None
            if metric in ("accuracy", "full_solve_rate") and value is not None and value > 1:
                raise ValueError(f"{metric} must be in [0,1]")
        if metrics.get("latency_sec") == 0:
            raise ValueError("Measured latency must be positive")
        if metrics.get("image_calls") is not None and metrics["image_calls"] != budget:
            raise ValueError("Measured image calls disagree with the exact-budget action")
        if metrics.get("throughput_per_hour") is not None:
            latency = metrics.get("latency_sec")
            if latency is None or not math.isclose(
                metrics["throughput_per_hour"], 3600 / latency, rel_tol=1e-6
            ):
                raise ValueError("Throughput must be serial 3600/latency, with measured latency supplied")
        provenance = dict(raw.get("provenance", {}))
        for key in ("reward_scope", "metric_scope", "source_group"):
            if key in raw:
                provenance.setdefault(key, raw[key])
        samples[(pid, action)].append(
            {
                "metrics": metrics,
                "valid": raw.get("status", "ok") == "ok" and metrics.get("accuracy") is not None,
                "sample_id": sample_id,
                "source_row": index,
                "provenance": provenance,
            }
        )
    if len(protocols) != 1:
        raise ValueError(
            "Use one protocol_id per oracle export; do not mix generator, judge, or measurement protocols"
        )
    return actions, prompts, groups, splits, samples, next(iter(protocols))


def assess_metrics(metrics, profile):
    """Return explicit feasible/infeasible/unknown status from available metrics."""
    violations, unknown = [], []
    for metric, bounds in profile["constraints"].items():
        value = metrics.get(metric)
        if value is None:
            unknown.append(metric)
            continue
        for bound, limit in bounds.items():
            if (bound == "min" and value < limit) or (bound == "max" and value > limit):
                violations.append({"metric": metric, "bound": bound, "limit": limit, "observed": value})
    objective = metrics.get(profile["objective"]["metric"])
    if objective is None:
        unknown.append(profile["objective"]["metric"])
    status = "unknown" if unknown else ("infeasible" if violations else "feasible")
    return {
        "status": status,
        "feasible": None if unknown else not violations,
        "objective_value": objective,
        "objective_utility": None
        if objective is None
        else objective * (1 if profile["objective"]["direction"] == "max" else -1),
        "violation_count": None if unknown else len(violations),
        "violations": violations,
        "unknown_metrics": sorted(set(unknown)),
    }


def evaluate_choice(row, chosen, profile):
    """Evaluate a prediction without oracle-masking infeasible alternatives."""
    status = row.get("action_status", {}).get(chosen)
    if status in ("unobserved", "unknown") or chosen not in row.get("metrics", {}):
        return {
            "status": status or "unobserved",
            "feasible": None,
            "objective_value": None,
            "objective_utility": None,
            "violation_count": None,
            "violations": [],
            "unknown_metrics": [],
        }
    return assess_metrics(row["metrics"][chosen], profile)


def build_oracle_dataset(rows, profile, *, actions=None, allow_partial=False, val_fraction=0.2, seed=42):
    """Return ``(manifest, split_rows, unlabeled_rows)`` without filesystem writes.

    An incomplete prompt is withheld by default. Explicit ``allow_partial`` emits
    best-observed labels where at least one feasible observed action exists, while
    retaining the missing/unknown action mask and sample coverage in each row.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0,1)")
    rows = list(rows)
    if not rows:
        raise ValueError("No rollout observations")
    inferred, prompts, groups, fixed, samples, protocol = _observations(rows)
    actions = normalize_actions(actions or inferred)
    if any(a not in actions or actions[a] != spec for a, spec in inferred.items()):
        raise ValueError("Observed actions differ from configured action definitions")
    ids = (
        list(ACTION_IDS)
        if set(actions) == set(ACTION_IDS)
        else sorted(actions, key=lambda a: (actions[a]["budget"], a))
    )
    actions = {a: actions[a] for a in ids}
    profile = normalize_profile(profile, actions)
    eligible = policy_actions(profile, actions)
    allgroups = sorted(set(groups.values()))
    if fixed and set(fixed) != set(allgroups):
        raise ValueError("Supply splits for all prompt groups or omit every split")
    if not fixed:
        if len(allgroups) < 2:
            raise ValueError("Need at least two independent prompt groups")
        random.Random(seed).shuffle(allgroups)
        nval = max(1, min(len(allgroups) - 1, round(len(allgroups) * val_fraction)))
        fixed = {group: "val" if i < nval else "train" for i, group in enumerate(allgroups)}
    exports, unlabeled = {"train": [], "val": [], "test": []}, []
    for pid, prompt in prompts.items():
        metrics, coverage, status, assessments = {}, {}, {}, {}
        for action in eligible:
            observations = samples.get((pid, action), [])
            valid = [s for s in observations if s["valid"]]
            coverage[action] = {
                "observed": len(observations),
                "valid": len(valid),
                "failed": len(observations) - len(valid),
                "sample_ids": [s["sample_id"] for s in observations],
                "provenance": [s["provenance"] for s in observations],
            }
            if not valid:
                status[action] = "unknown" if observations else "unobserved"
                continue
            aggregate = {}
            for metric in METRICS - {"throughput_per_hour"}:
                values = [s["metrics"].get(metric) for s in valid]
                aggregate[metric] = statistics.mean(values) if all(v is not None for v in values) else None
            aggregate["throughput_per_hour"] = (
                3600 / aggregate["latency_sec"] if aggregate["latency_sec"] is not None else None
            )
            metrics[action] = aggregate
            assessment = assess_metrics(aggregate, profile)
            assessments[action] = assessment
            # A failed replicate is not an observation of zero error, cost, or
            # accuracy. Keep partial measurements for diagnosis but do not let
            # validation silently score the successful subset as complete.
            status[action] = "unknown" if coverage[action]["failed"] else assessment["status"]
        feasible = [a for a in eligible if status[a] == "feasible"]
        incomplete = [a for a in eligible if status[a] in ("unknown", "unobserved") or coverage[a]["failed"]]
        seed_sets = {
            tuple(sorted(str(s) for s in coverage[a]["sample_ids"]))
            for a in eligible
            if coverage[a]["observed"] and all(s is not None for s in coverage[a]["sample_ids"])
        }
        unidentified_samples = any(s is None for a in eligible for s in coverage[a]["sample_ids"])
        matched_samples = len(seed_sets) <= 1 and not (seed_sets and unidentified_samples)
        row = {
            "prompt_id": pid,
            "prompt_group_id": groups[pid],
            "prompt": prompt,
            "split": fixed[groups[pid]],
            "max_budget": profile["budgets"]["image_calls"],
            "deployment_profile_id": profile["id"],
            "metrics": metrics,
            "action_status": status,
            "sample_coverage": coverage,
            "observed_actions": [a for a in eligible if coverage[a]["valid"]],
            "feasible_actions": feasible,
            "unobserved_actions": [a for a in eligible if status[a] == "unobserved"],
            "infeasible_actions": {
                a: assessments[a]["violations"] for a in eligible if status[a] == "infeasible"
            },
            "unknown_actions": [a for a in eligible if status[a] == "unknown"],
            "complete_coverage": not incomplete and matched_samples,
            "matched_sample_id_sets": matched_samples,
        }
        if ((incomplete or not matched_samples) and not allow_partial) or not feasible:
            row.update(
                oracle_action=None,
                reason="incomplete_action_coverage"
                if incomplete and not allow_partial
                else (
                    "unmatched_sample_coverage"
                    if not matched_samples and not allow_partial
                    else "no_observed_feasible_action"
                ),
            )
            unlabeled.append(row)
            continue
        ordered = sorted(
            feasible, key=lambda a: (-assessments[a]["objective_utility"], actions[a]["budget"], a)
        )
        row["oracle_action"] = ordered[0]
        # These are ordinal TRAINING utilities, not fabricated accuracy/costs.
        # Unknown actions are absent; measured infeasible actions are negatives.
        utilities = sorted({assessments[a]["objective_utility"] for a in feasible})
        row["rewards"] = {
            a: (utilities.index(assessments[a]["objective_utility"]) + 1) / len(utilities) for a in feasible
        }
        row["rewards"].update({a: -1.0 for a in eligible if status[a] == "infeasible"})
        row["oracle_objective_value"] = assessments[ordered[0]]["objective_value"]
        exports[row["split"]].append(row)
    source_scopes = {}
    for observations in samples.values():
        for observation in observations:
            for key, value in observation["provenance"].items():
                if (
                    key
                    in (
                        "reward_scope",
                        "metric_scope",
                        "judge",
                        "judge_protocol",
                        "latency_scope",
                        "flops_profile",
                        "flops_scope",
                        "flops_scope_additions",
                        "throughput_scope",
                    )
                    and value is not None
                ):
                    source_scopes.setdefault(key, {})[digest(value)] = value
    manifest = {
        "schema": "tts-router-data/v1",
        "action_ids": ids,
        "actions": actions,
        "contract": "nine_action_v1" if set(actions) == set(ACTION_IDS) else "strategy_actions_v1",
        "costs": {a: float(actions[a]["budget"]) for a in ids},
        "cost_scope": "visual_calls",
        "deployment_profile": profile,
        "deployment_profile_id": profile["id"],
        "deployment_profile_sha256": digest(profile),
        "policy_action_ids": eligible,
        "protocol_id": protocol,
        "seed": seed,
        "source_observations_sha256": digest(rows),
        "counts": {split: len(items) for split, items in exports.items()},
        "unlabeled_count": len(unlabeled),
        "allow_partial": allow_partial,
        "coverage": {
            "input_prompts": len(prompts),
            "input_observations": len(rows),
            "configured_actions": len(actions),
            "policy_actions": len(eligible),
            "complete_labeled_prompts": sum(
                r["complete_coverage"] for items in exports.values() for r in items
            ),
            "partial_labeled_prompts": sum(
                not r["complete_coverage"] for items in exports.values() for r in items
            ),
            "unlabeled_reasons": {
                reason: sum(r["reason"] == reason for r in unlabeled)
                for reason in sorted({r["reason"] for r in unlabeled})
            },
        },
        "measurement_scopes": {key: list(values.values()) for key, values in source_scopes.items()},
        "reward_semantics": "ordinal objective utility among feasible observed actions in (0,1]; known infeasible=-1; unknown/unobserved masked; accuracy remains in metrics",
        "oracle_semantics": "best observed seed-averaged per-prompt action satisfying measured bounds; ties use image-call budget then action id; not a deployment guarantee",
        "aggregation": "arithmetic mean across valid samples; any missing component leaves that metric unknown; throughput=3600/mean latency",
        "throughput_scope": THROUGHPUT_SCOPE,
        "split_policy": "prompt-group-disjoint; provided splits preserved; all profile variants share prompt groups; test excluded from training",
        "coverage_policy": "all configured eligible actions need valid measured objective and constraints, with no failed observations and matching explicit sample-id sets"
        if not allow_partial
        else "explicit partial oracle: only measured feasible candidates compete; unknown actions masked",
    }
    return manifest, exports, unlabeled
