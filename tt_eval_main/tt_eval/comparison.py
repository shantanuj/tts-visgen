"""Budgeted prompt-set runs and matched-cohort strategy comparisons."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .evaluation import JUDGE_PROTOCOL
from .image_backends import image_step_controls
from .json_utils import write_json
from .router_contract import ACTION_IDS, action_shape
from .runner import _parse_strategies, _strategy_config_from_args, build_arg_parser, run_prompt
from .schedules import BUDGETED_NAMES, schedule_for


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def operating_point(row):
    """Keep denoising depths distinct in calibration and matched-cohort reports."""
    return row["strategy"], row["budget"], row.get("sampler_depth_steps", 0)


def read_prompts(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("Every prompt row needs nonempty prompt text")
        row.setdefault("prompt_id", digest(row["prompt"])[:16])
        if not isinstance(row["prompt_id"], str) or not row["prompt_id"] or row["prompt_id"] in seen:
            raise ValueError("Prompt IDs must be unique nonempty strings")
        seen.add(row["prompt_id"])
        questions = row.get("questions")
        if (
            not isinstance(questions, list)
            or not questions
            or any(not isinstance(q, str) or not q.strip() for q in questions)
        ):
            raise ValueError("Comparison requires frozen questions per prompt; run compare.py prepare first")
    if not rows:
        raise ValueError("Empty prompt set")
    return rows


def percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * quantile
    lo = int(pos)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (pos - lo)


def pareto_indices(rows, x, y="accuracy", maximize_x=False):
    valid = [
        i
        for i, r in enumerate(rows)
        if isinstance(r.get(x), (int, float)) and isinstance(r.get(y), (int, float))
    ]

    def cost(i):
        return -rows[i][x] if maximize_x else rows[i][x]

    return [
        i
        for i in valid
        if not any(
            cost(j) <= cost(i) and rows[j][y] >= rows[i][y] and (cost(j) < cost(i) or rows[j][y] > rows[i][y])
            for j in valid
            if i != j
        )
    ]


def current_bound_files(config):
    args = build_arg_parser().parse_args(config.get("runner_args", []))
    paths = {key: getattr(args, key) for key in ("judges_config", "component_config", "cost_profile")}
    if "router" in config.get("strategies", []):
        paths["router_decisions"] = config.get("router_decisions")
    return {key: hashlib.sha256(Path(value).read_bytes()).hexdigest() for key, value in paths.items() if value}


def verify_bound_files(config):
    if "bound_files" in config and current_bound_files(config) != config["bound_files"]:
        raise ValueError("Comparison input files changed after planning; create a new plan and output directory")


def router_calibration_identity(config, bound_files):
    path = config.get("router_decisions")
    if "router" not in config.get("strategies", []) or not path:
        return None
    rows = [validate_router_decision(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]
    # Policy and maximum-budget identity can transfer to a new prompt set. The
    # entire decisions file still binds the run plan and is rechecked per cell.
    if rows and all(row.get("bundle_manifest_sha256") for row in rows):
        return {"budget_policy_pairs": sorted({(row["max_budget"], row["bundle_manifest_sha256"]) for row in rows})}
    return {"unprovenanced_decisions_sha256": bound_files["router_decisions"]}


def load_config(path):
    config = json.loads(Path(path).read_text())
    allowed = {
        "strategies",
        "budgets",
        "seeds",
        "runner_args",
        "limits",
        "label",
        "calibration_report",
        "router_decisions",
        "sampler_depth_steps",
    }
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError(f"Unknown comparison settings: {set(config) - allowed}")
    config.setdefault(
        "strategies",
        [
            "sampler_depth", "step_by_step", "step_by_step_noverifier",
            "parallel", "iterative_refinement", "parallel(iterative_refinement)",
            "parallel(step_by_step)", "step_by_step(iterative_refinement)",
            "parallel(step_by_step(iterative_refinement))", "iterative_refinement(parallel)",
        ],
    )
    config["strategies"] = (
        _parse_strategies(",".join(s for s in config["strategies"] if s != "router"))
        + (["router"] if "router" in config["strategies"] else [])
        if config["strategies"] != ["router"]
        else ["router"]
    )
    config.setdefault("budgets", [4, 16])
    config.setdefault("seeds", [42])
    config.setdefault("runner_args", [])
    for key in ("budgets", "seeds"):
        if (
            not isinstance(config[key], list)
            or not config[key]
            or len(config[key]) != len(set(config[key]))
            or any(type(x) is not int for x in config[key])
        ):
            raise ValueError(f"{key} must be unique integers")
    if any(b < 1 for b in config["budgets"]):
        raise ValueError("Budgets must be positive integers")
    forbidden = {
        "--prompt",
        "--prompt-file",
        "--run-name",
        "--output-root",
        "--symlink-root",
        "--strategies",
        "--budget",
        "--seed",
        "--questions-json",
        "--final-questions-json",
        "--sampler-depth-steps",
    }
    if any(token.split("=")[0] in forbidden for token in config["runner_args"]):
        raise ValueError(
            "runner_args cannot override suite prompt, output, strategy, seed or budget settings; "
            "set sampler_depth_steps in the comparison config"
        )
    supported = set(BUDGETED_NAMES) | {"sampler_depth", "router"} | set(ACTION_IDS)
    if set(config["strategies"]) - supported:
        raise ValueError("Unsupported comparison strategy")
    if "sampler_depth" in config["strategies"]:
        depths = config.setdefault("sampler_depth_steps", [100])
        if (not isinstance(depths, list) or not depths
                or any(type(n) is not int or n < 1 for n in depths)
                or len(depths) != len(set(depths))):
            raise ValueError("sampler_depth_steps must be a nonempty list of unique positive integers")
        args = build_arg_parser().parse_args(config["runner_args"])
        if not image_step_controls(args):
            raise ValueError("sampler_depth requires an image backend with denoising-step controls")
    elif "sampler_depth_steps" in config:
        raise ValueError("sampler_depth_steps requires sampler_depth in strategies")
    bound_files = current_bound_files(config)
    config["bound_files"] = bound_files
    limits = config.setdefault("limits", {})
    if set(limits) - {"image_calls", "latency_sec", "estimated_tflops"}:
        raise ValueError("Limits: image_calls, latency_sec, estimated_tflops (per selected output)")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError("Budget limits must be finite positive numbers")
    calibration_files = {key: value for key, value in bound_files.items() if key != "router_decisions"}
    signature = {"runner_args": config["runner_args"], "files": calibration_files,
                 "execution_protocol": "budgeted-strategies/v3", "judge_protocol": JUDGE_PROTOCOL}
    router_identity = router_calibration_identity(config, bound_files)
    if router_identity is not None:
        signature["router_policy"] = router_identity
    config["execution_signature"] = digest(signature)
    return config


def validate_routed_strategy(strategy, budget):
    """Resolve one executable action and check the budget its executor will spend."""
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError("Router decision needs a nonempty chosen_strategy")
    if type(budget) is not int or budget < 1:
        raise ValueError("Router action_budget must be a positive integer")
    names = _parse_strategies(strategy)
    if len(names) != 1:
        raise ValueError("Router decision must select exactly one strategy")
    actual = names[0]
    if actual not in set(BUDGETED_NAMES) | set(ACTION_IDS):
        raise ValueError("Router strategy must be an exact-budget strategy")
    if actual in ACTION_IDS and action_shape(actual)[0] != budget:
        raise ValueError("Router action_budget does not match the selected action's fixed budget")
    return actual


def validate_router_decision(row):
    if not isinstance(row, dict):
        raise ValueError("Router decisions must be JSON objects")
    if not isinstance(row.get("prompt_id"), str) or not row["prompt_id"]:
        raise ValueError("Router decision needs a nonempty prompt_id")
    if not isinstance(row.get("prompt_sha256"), str) or len(row["prompt_sha256"]) != 64:
        raise ValueError("Router decision needs a prompt hash")
    policy_hash = row.get("bundle_manifest_sha256")
    if policy_hash is not None and (not isinstance(policy_hash, str) or len(policy_hash) != 64
                                   or any(c not in "0123456789abcdef" for c in policy_hash)):
        raise ValueError("Router bundle_manifest_sha256 must be a SHA-256 digest")
    maximum = row.get("max_budget")
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Router max_budget must be a positive integer")
    action = row.get("chosen_action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("Router decision needs a nonempty chosen_action")
    budget = row.get("action_budget")
    actual = validate_routed_strategy(row.get("chosen_strategy", action), budget)
    if action in ACTION_IDS and actual != action:
        raise ValueError("Router chosen_action and chosen_strategy disagree")
    if budget > maximum:
        raise ValueError("Router action exceeds requested image budget")
    for field in ("inference_seconds", "estimated_tflops"):
        value = row.get(field)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Router {field} must be finite and nonnegative")
    return {**row, "chosen_strategy": actual}


def plan(config, prompts):
    verify_bound_files(config)
    calibration = {}
    calibration_source = None
    calibration_method = "maximum_cost_across_matched_judge_cohorts; any_empty_or_unknown_cohort_is_unknown"
    if config.get("calibration_report"):
        calibration_path = Path(config["calibration_report"])
        calibration_bytes = calibration_path.read_bytes()
        report = json.loads(calibration_bytes)
        calibration_source = {
            "path": str(calibration_path.resolve()),
            "sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        }
        if report.get("execution_signature") != config["execution_signature"]:
            raise ValueError("Calibration model/options/profile differ from this comparison")
        calibration_groups = defaultdict(list)
        for row in report["points"]:
            calibration_groups[operating_point(row)].append(row)
        for group, rows in calibration_groups.items():
            estimate = {
                "strategy": group[0],
                "budget": group[1],
                "judge_cohorts": [{"judge": row.get("judge"), "matched_outputs": row.get("matched_outputs")} for row in rows],
            }
            if group[2]:
                estimate["sampler_depth_steps"] = group[2]
            has_cohort = all(type(row.get("matched_outputs")) is int and row["matched_outputs"] > 0 for row in rows)
            # Judge failures can leave different timing cohorts. Never let the
            # last judge's (possibly easier) subset silently determine budgets.
            for key in ("latency_p95_sec", "estimated_tflops"):
                values = [row.get(key) for row in rows]
                valid = has_cohort and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                estimate[key] = max(values) if valid else None
            calibration[group] = estimate
    decisions = {}
    if "router" in config["strategies"]:
        if not config.get("router_decisions"):
            raise ValueError(
                "Router strategy needs router_decisions from allocation_trainer/router.py predict"
            )
        for line in Path(config["router_decisions"]).read_text().splitlines():
            if line.strip():
                row = validate_router_decision(json.loads(line))
                key = (row["prompt_id"], row["max_budget"])
                if key in decisions:
                    raise ValueError("Duplicate router decision")
                decisions[key] = row
    cells, skipped = [], []
    limits = config["limits"]
    strategy_config = _strategy_config_from_args(build_arg_parser().parse_args(config.get("runner_args", [])))

    def infeasible(name, budget):
        if name not in BUDGETED_NAMES:
            return None
        try:
            schedule_for(name, strategy_config, budget)
        except ValueError as exc:
            return str(exc)
        return None

    for strategy in config["strategies"]:
        settings = (
            [(1, depth) for depth in config.get("sampler_depth_steps", [100])]
            if strategy == "sampler_depth" else [(budget, 0) for budget in config["budgets"]]
        )
        for budget, depth in settings:
            reason = infeasible(strategy, budget)
            if reason:
                skipped.append({"strategy": strategy, "budget": budget, "reason": reason})
                continue
            if strategy in ACTION_IDS and action_shape(strategy)[0] != budget:
                continue
            estimate = calibration.get((strategy, budget, depth), {})
            for row in prompts:
                routed = decisions.get((row["prompt_id"], budget)) if strategy == "router" else None
                if strategy == "router" and (
                    not routed or routed.get("prompt_sha256") != digest(row["prompt"])
                ):
                    raise ValueError("Missing router decision or prompt hash mismatch")
                actual = routed["chosen_strategy"] if routed else strategy
                visual = (
                    routed["action_budget"]
                    if routed
                    else (action_shape(actual)[0] if actual in ACTION_IDS else budget)
                )
                if visual > budget:
                    raise ValueError("Router action exceeds requested image budget")
                if routed and infeasible(actual, visual):
                    raise ValueError(f"Router decision is not executable: {infeasible(actual, visual)}")
                reason = None
                if limits.get("image_calls") is not None and visual > limits["image_calls"]:
                    reason = "image call limit"
                for limit, key in (
                    ("latency_sec", "latency_p95_sec"),
                    ("estimated_tflops", "estimated_tflops"),
                ):
                    if limit in limits and (estimate.get(key) is None or estimate[key] > limits[limit]):
                        reason = f"{limit}: no matching calibration or exceeds estimate limit"
                if reason:
                    skipped.append(
                        {
                            "strategy": strategy,
                            "budget": budget,
                            "prompt_id": row["prompt_id"],
                            "reason": reason,
                            **({"sampler_depth_steps": depth} if depth else {}),
                        }
                    )
                    continue
                for seed in config["seeds"]:
                    cell = {
                        "strategy": strategy,
                        "executed_strategy": actual,
                        "budget": budget,
                        "seed": seed,
                        "execution_budget": visual,
                        "prompt_id": row["prompt_id"],
                        "prompt": row["prompt"],
                        "questions": row["questions"],
                        "split": row.get("split"),
                        "group_id": row.get("group_id", row["prompt_id"]),
                        "router": routed,
                        "estimated_latency_sec": estimate.get("latency_p95_sec"),
                    }
                    if depth:
                        cell["sampler_depth_steps"] = depth
                    cell["cell_id"] = digest(cell)[:24]
                    cells.append(cell)
    fingerprint_inputs = {"config": config, "prompts": prompts, "cells": cells}
    if calibration_source is not None:
        fingerprint_inputs["calibration_source"] = calibration_source
    return {
        "config": config,
        "prompt_set_sha256": digest(prompts),
        "cells": cells,
        "skipped": skipped,
        "fingerprint": digest(fingerprint_inputs),
        "calibration": {
            "method": calibration_method,
            "source": calibration_source,
            "estimates": [calibration[key] for key in sorted(calibration)],
        },
        "budget_semantics": "per-output limits; time/FLOPs use calibration estimates, not hard runtime deadlines",
    }


def run_plan(manifest, output, max_sweep_seconds=None, retry_failed=False):
    if not manifest["cells"]:
        raise ValueError("No configurations fit this plan; inspect skipped reasons or add calibration")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text())["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Output directory belongs to a different plan")
    write_json(plan_path, manifest)
    records = []
    started = time.monotonic()
    for cell in manifest["cells"]:
        verify_bound_files(manifest["config"])
        record_path = output / "records" / f"{cell['cell_id']}.json"
        if record_path.exists():
            prior = json.loads(record_path.read_text())
            if prior["status"] == "ok" or not retry_failed:
                records.append(prior)
                continue
        if max_sweep_seconds is not None and time.monotonic() - started >= max_sweep_seconds:
            break  # stop BETWEEN cells, preserve partial report
        if record_path.exists() and prior.get("status") == "judge_error":
            # Keep the original images and successful panel answers frozen. Only
            # failed judge calls are retried; no generator or router is invoked.
            try:
                record = _retry_judgments(prior, output)
            except Exception as exc:  # noqa: BLE001 - recorded on the cell, never fatal
                record = {**prior, "retry_error_type": type(exc).__name__, "retry_error": str(exc)}
            write_json(record_path, record)
            records.append(record)
            write_report(output, manifest, records)
            continue
        run_dir = output / "runs" / cell["cell_id"]
        if run_dir.exists():
            if not retry_failed:
                raise ValueError("Incomplete cell exists. Use --retry-failed to archive and retry it.")
            archive = output / "archive" / f"{cell['cell_id']}_{time.time_ns()}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            run_dir.rename(archive)
        question_path = output / "questions" / f"{digest(cell['questions'])}.json"
        write_json(question_path, {"questions": cell["questions"]})
        args = build_arg_parser().parse_args(
            manifest["config"]["runner_args"]
            + (["--sampler-depth-steps", str(cell["sampler_depth_steps"])]
               if cell.get("sampler_depth_steps") else [])
            + [
                "--prompt",
                cell["prompt"],
                "--strategies",
                cell["executed_strategy"],
                "--budget",
                str(cell["execution_budget"]),
                "--seed",
                str(cell["seed"]),
                "--questions-json",
                str(question_path),
                "--run-name",
                cell["cell_id"],
                "--output-root",
                str(output / "runs"),
                "--symlink-root",
                str(output / "links"),
            ]
        )
        record = {**cell, "status": "error"}
        try:
            aggregate = run_prompt(args)
            summary = aggregate["strategies"][0]
            record.update(
                status="ok" if aggregate["evaluation_status"] == "ok" else "judge_error",
                summary=summary,
                setup_telemetry=aggregate["setup_telemetry"],
                summary_path=str(run_dir / "summary.json"),
            )
        except Exception as exc:  # noqa: BLE001 - recorded on the cell, never fatal
            record.update(error_type=type(exc).__name__, error=str(exc))
        write_json(record_path, record)
        records.append(record)
        write_report(output, manifest, records)
    return write_report(output, manifest, records)


def _retry_judgments(prior, output):
    from ..evaluate_outputs import evaluate
    from .evaluation import JudgePanel
    from .telemetry import summarize

    source_path = Path(prior["summary_path"])
    source = json.loads(source_path.read_text())
    panel = JudgePanel(source["resolved_models"]["judges"], source["primary_judge"])
    destination = output / "rejudgments" / f"{prior['cell_id']}_{time.time_ns()}"
    for item in source["strategies"]:
        # evaluate_outputs uses a different layout from the original runner.
        existing = source_path.parent / ("" if source.get("source_summary") else "strategies") / item["strategy"] / "judges"
        if existing.exists():
            shutil.copytree(existing, destination / item["strategy"] / "judges")
    aggregate = evaluate(source_path, panel, destination)
    previous_by_strategy = {item["strategy"]: item for item in source["strategies"]}
    for item in aggregate["strategies"]:
        previous = previous_by_strategy[item["strategy"]]
        pass_seconds = item["evaluation_seconds"]
        item["evaluation_pass_seconds"] = pass_seconds
        item["evaluation_pass_count"] = previous.get("evaluation_pass_count", 1) + 1
        item["evaluation_seconds"] = previous.get("evaluation_seconds", 0) + pass_seconds
        events = (
            previous.get("evaluation_telemetry", {}).get("events", [])
            + item["evaluation_telemetry"]["events"]
        )
        item["evaluation_telemetry"] = summarize(events, source.get("cost_profile"))
        item["evaluation_timing_scope"] = "initial final judging plus every recovery attempt"
        item["end_to_end_seconds"] = (
            aggregate.get("setup_seconds", 0) + item.get("elapsed_sec", 0) + item["evaluation_seconds"]
        )
    aggregate["end_to_end_scope"] = (
        "original generation/setup plus initial final judging and every recovery attempt; "
        "cached judgments add no new model calls"
    )
    write_json(destination / "summary.json", aggregate)
    return {
        **prior,
        "status": "ok" if aggregate["evaluation_status"] == "ok" else "judge_error",
        "summary": aggregate["strategies"][0],
        "summary_path": str(destination / "summary.json"),
        "generation_summary_path": prior.get("generation_summary_path", str(source_path)),
        "judge_retry_count": prior.get("judge_retry_count", 0) + 1,
    }


def make_report(manifest, records):
    planned_groups = sorted({operating_point(c) for c in manifest["cells"]})
    groups = defaultdict(list)
    judges = sorted({j for r in records if "summary" in r for j in r["summary"].get("judgments", {})})
    for r in records:
        groups[operating_point(r)].append(r)
    points = []
    for judge in judges:
        keysets = []
        for group in planned_groups:
            keysets.append(
                {
                    (r["prompt_id"], r["seed"])
                    for r in groups[group]
                    if r.get("summary", {}).get("judgments", {}).get(judge, {}).get("status") == "ok"
                }
            )
        common = set.intersection(*keysets) if keysets else set()
        for strategy, budget, depth in planned_groups:
            group = (strategy, budget, depth)
            rows = [
                r
                for r in groups[group]
                if (r["prompt_id"], r["seed"]) in common
                and r.get("summary", {}).get("judgments", {}).get(judge, {}).get("status") == "ok"
            ]
            point = {
                "strategy": strategy,
                "budget": budget,
                "judge": judge,
                "matched_outputs": len(rows),
                "attempted_outputs": len(groups[group]),
                "planned_outputs": sum(
                    operating_point(c) == group for c in manifest["cells"]
                ),
            }
            if depth:
                point["sampler_depth_steps"] = depth
            values = [r["summary"] for r in rows]
            latency = [
                v["elapsed_sec"] + ((r.get("router") or {}).get("inference_seconds") or 0)
                for v, r in zip(values, rows)
            ]
            full = [
                v["end_to_end_seconds"] + ((r.get("router") or {}).get("inference_seconds") or 0)
                for v, r in zip(values, rows)
            ]
            scores = [v["judgments"][judge]["mean_score"] for v in values]
            flops = []
            for r, v in zip(rows, values):
                components = [
                    v["generation_telemetry"].get("estimated_tflops"),
                    r["setup_telemetry"].get("estimated_tflops"),
                ]
                # A profile with count_roles (e.g. image-generator FLOPs only) excludes
                # the router's own decision cost, which its decision record reports.
                if r.get("router") and not v["generation_telemetry"].get("flops_counted_roles"):
                    components.append(r["router"].get("estimated_tflops"))
                flops.append(sum(components) if all(c is not None for c in components) else None)
            point.update(
                accuracy=statistics.mean(scores) if scores else None,
                full_solve_rate=statistics.mean(v["judgments"][judge]["satisfied"] for v in values)
                if values
                else None,
                latency_mean_sec=statistics.mean(latency) if latency else None,
                latency_p50_sec=percentile(latency, 0.5),
                latency_p95_sec=percentile(latency, 0.95),
                end_to_end_mean_sec=statistics.mean(full) if full else None,
                throughput_per_hour=len(latency) * 3600 / sum(latency)
                if latency and sum(latency) > 0
                else None,
                evaluation_mean_sec=statistics.mean(v["evaluation_seconds"] for v in values)
                if values
                else None,
                estimated_tflops=statistics.mean(flops)
                if flops and all(f is not None for f in flops)
                else None,
                visual_calls=statistics.mean(v["generation_telemetry"]["visual_calls"] for v in values)
                if values
                else None,
            )
            points.append(point)
    for judge in judges:
        subset = [p for p in points if p["judge"] == judge]
        for key in ("latency_mean_sec", "estimated_tflops", "visual_calls", "throughput_per_hour"):
            frontier = set(pareto_indices(subset, key, maximize_x=key == "throughput_per_hour"))
            for i, p in enumerate(subset):
                p.setdefault("pareto", {})[key] = i in frontier
    scopes = sorted(
        {
            (
                r["summary"]["generation_telemetry"].get("flops_profile"),
                r["summary"]["generation_telemetry"].get("flops_scope"),
            )
            for r in records
            if r.get("summary", {}).get("generation_telemetry", {}).get("flops_profile")
        }
    )
    return {
        "cost_profiles": [{"label": label, "scope": scope} for label, scope in scopes],
        "schema": "tts-comparison/v1",
        "label": manifest["config"].get("label", "Test-time strategy comparison"),
        "execution_signature": manifest["config"]["execution_signature"],
        "plan_fingerprint": manifest["fingerprint"],
        "planned_cells": len(manifest["cells"]),
        "recorded_cells": len(records),
        "failed_cells": sum(r["status"] != "ok" for r in records),
        "points": points,
        "records": records,
        "skipped": manifest["skipped"],
        "measurement_notes": [
            "Accuracy is mean question accuracy on the intersection of successful prompt/seed pairs across planned groups, per judge.",
            "Latency includes generation, in-loop verification, planning and feedback; router inference is added when present.",
            "Throughput is serial selected outputs/hour = N / summed deployment latency; not concurrent serving capacity.",
            "End-to-end latency additionally includes question setup and all final judges. FLOPs shown exclude final evaluation.",
            "FLOPs are profile-based estimates. Missing model/geometry/component costs produce null totals.",
            "Sampler-depth settings each use one image call; sampler_depth_steps records their denoising depth.",
            "Wall-time budgets use prior p95 calibration; max-sweep-seconds stops between cells and can overshoot by one cell.",
            "A routed policy trained/calibrated on these prompts is not a held-out result. Use separate train/validation/test prompts.",
        ]
        + [f"FLOP profile {label}: {scope}" for label, scope in scopes],
    }


def write_report(output, manifest, records=None):
    if records is None:
        records = [json.loads(p.read_text()) for p in sorted((output / "records").glob("*.json"))]
    report = make_report(manifest, records)
    write_json(output / "comparison.json", report)
    from .viewer import write_viewer

    write_viewer(output / "comparison.html", report)
    return report
