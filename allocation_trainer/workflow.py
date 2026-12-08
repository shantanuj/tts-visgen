"""Collect deployment rollouts, build empirical oracle labels, and train a router."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

from tt_eval_main.tt_eval.comparison import load_config as load_comparison
from tt_eval_main.tt_eval.comparison import plan, run_plan

from .oracle import (
    build_oracle_dataset,
    digest,
    evaluate_choice,
    normalize_actions,
    normalize_profile,
    normalize_rollouts,
    policy_actions,
)
from .router import hash_file, read_jsonl

TRAIN_DEFAULTS = {
    "base": "unsloth/Qwen3.5-2B",
    "revision": "fffbc0d8711cf87df6d1f97938c5e50ef94aadc7",
    "device": "cuda",
    "epochs": 3,
    "learning_rate": 1e-4,
    "batch_size": 4,
    "rank": 16,
    "seed": 42,
    "max_length": 512,
    "listwise_weight": 0.85,
    "tie_epsilon": 0.01,
    "router_type": "classifier",
}
FILE_ARGS = {"--component-config", "--judges-config", "--cost-profile"}


def write_json(path, value):
    """Atomic stage/checkpoint writes; never expose half-written cache entries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    temp.replace(path)


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".workflow.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another workflow is using this output directory") from exc
        yield


def resolve(path, parent):
    value = Path(path).expanduser()
    return str((parent / value).resolve() if not value.is_absolute() else value.resolve())


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    allowed = {
        "schema",
        "source",
        "actions",
        "deployment",
        "collection",
        "split",
        "training",
        "judge",
        "allow_partial",
    }
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("Unknown router workflow settings")
    if config.get("schema", "tts-router-workflow/v1") != "tts-router-workflow/v1":
        raise ValueError("Unsupported workflow schema")
    source = config.get("source", {})
    if set(source) - {"kind", "path", "question_model_config"} or source.get("kind") not in (
        "prompts",
        "rollouts",
    ):
        raise ValueError("source.kind must be prompts or rollouts")
    if not source.get("path"):
        raise ValueError("Sources need source.path")
    for key in ("path", "question_model_config"):
        if source.get(key):
            source[key] = resolve(source[key], path.parent)
    config["actions"] = normalize_actions(config.get("actions"))
    pairs = [(spec["strategy"], spec["budget"]) for spec in config["actions"].values()]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Each executable strategy/budget pair needs exactly one action ID")
    config["deployment"] = normalize_profile(config.get("deployment", {}), config["actions"])
    split = {"val_fraction": 0.2, "test_fraction": 0.1, "seed": 42, **config.get("split", {})}
    if set(split) - {"val_fraction", "test_fraction", "seed"} or type(split["seed"]) is not int:
        raise ValueError("Invalid split settings")
    for key in ("val_fraction", "test_fraction"):
        if type(split[key]) not in (int, float) or not math.isfinite(split[key]) or not 0 <= split[key] < 1:
            raise ValueError("Split fractions must be finite numbers in [0,1)")
    if split["val_fraction"] <= 0 or split["val_fraction"] + split["test_fraction"] >= 1:
        raise ValueError("Reserve nonempty training and validation fractions")
    config["split"] = split
    collection = {"seeds": [42], "runner_args": [], **config.get("collection", {})}
    if set(collection) - {"seeds", "runner_args"}:
        raise ValueError("collection accepts seeds and runner_args")
    if not isinstance(collection["runner_args"], list) or any(
        not isinstance(t, str) for t in collection["runner_args"]
    ):
        raise ValueError("runner_args must be a list of strings")
    tokens = list(collection["runner_args"])
    for i, token in enumerate(tokens):
        flag, sep, value = token.partition("=")
        if flag in FILE_ARGS:
            if sep:
                tokens[i] = flag + "=" + resolve(value, path.parent)
            else:
                if i + 1 == len(tokens):
                    raise ValueError(f"Missing filename after {flag}")
                tokens[i + 1] = resolve(tokens[i + 1], path.parent)
    collection["runner_args"] = tokens
    config["collection"] = collection
    training = config.get("training", {})
    if set(training) - set(TRAIN_DEFAULTS):
        raise ValueError("Unknown training settings; use CLI --init-adapter for continuation")
    config["training"] = {**TRAIN_DEFAULTS, **training}
    if type(config.get("allow_partial", False)) is not bool:
        raise ValueError("allow_partial must be a boolean")
    return config


def split_prompts(rows, settings):
    """Freeze groups before collecting any outcome; preserve complete supplied splits."""
    rows = [dict(row) for row in rows]
    seen, text_groups, fixed = set(), {}, {}
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("Every prompt needs nonempty text")
        row.setdefault("prompt_id", digest(row["prompt"])[:16])
        pid = row["prompt_id"]
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError("Prompt IDs must be unique nonempty strings")
        seen.add(pid)
        group = row.get("prompt_group_id", row.get("group_id", pid))
        if not isinstance(group, str) or not group:
            raise ValueError("Prompt group IDs must be nonempty strings")
        row["group_id"] = group
        row["prompt_group_id"] = group
        text = " ".join(row["prompt"].casefold().split())
        if text in text_groups and text_groups[text] != group:
            raise ValueError("Identical prompt texts must share one group")
        text_groups[text] = group
        if row.get("split"):
            if row["split"] not in ("train", "val", "test") or (
                group in fixed and fixed[group] != row["split"]
            ):
                raise ValueError("Invalid or conflicting prompt-group split")
            fixed[group] = row["split"]
        if row.get("questions") is not None:
            validate_questions(row["questions"])
    groups = sorted({r["group_id"] for r in rows})
    if fixed:
        if len(fixed) != len(groups) or any(not row.get("split") for row in rows):
            raise ValueError("Provide all prompt splits or none")
    else:
        required = 3 if settings["test_fraction"] else 2
        if len(groups) < required:
            raise ValueError(f"Need at least {required} independent groups for the requested splits")
        random.Random(settings["seed"]).shuffle(groups)
        ntest = max(1, round(len(groups) * settings["test_fraction"])) if settings["test_fraction"] else 0
        nval = max(1, round(len(groups) * settings["val_fraction"]))
        ntest = min(ntest, len(groups) - 2)
        nval = min(nval, len(groups) - ntest - 1)
        fixed = {
            g: "test" if i < ntest else "val" if i < ntest + nval else "train" for i, g in enumerate(groups)
        }
    return [{**row, "split": fixed[row["group_id"]]} for row in rows]


def validate_questions(questions):
    if (
        not isinstance(questions, list)
        or not questions
        or any(not isinstance(q, str) or not q.strip() for q in questions)
    ):
        raise ValueError("Questions must be a nonempty list of nonempty strings")


def comparison_config(config, output):
    eligible = policy_actions(config["deployment"], config["actions"])
    actions = [config["actions"][a] for a in eligible]
    payload = {
        "strategies": sorted({a["strategy"] for a in actions}),
        "budgets": sorted({a["budget"] for a in actions}),
        "seeds": config["collection"]["seeds"],
        "runner_args": config["collection"]["runner_args"],
        "limits": {"image_calls": config["deployment"]["budgets"]["image_calls"]},
    }
    target = output / "comparison-config.json"
    write_json(target, payload)
    return load_comparison(target)


def collection_plan(config, comparison, rows):
    result = plan(comparison, rows)
    allowed = {
        (config["actions"][a]["strategy"], config["actions"][a]["budget"])
        for a in policy_actions(config["deployment"], config["actions"])
    }
    result["cells"] = [cell for cell in result["cells"] if (cell["strategy"], cell["budget"]) in allowed]
    result["workflow_actions"] = config["actions"]
    result["fingerprint"] = digest(
        {"comparison_plan": result["fingerprint"], "cells": result["cells"], "actions": config["actions"]}
    )
    return result


def prepare_collection(config, output, *, generate_questions=False):
    if config["source"]["kind"] != "prompts":
        raise ValueError("collect/plan require source.kind=prompts")
    source = Path(config["source"]["path"])
    rows = split_prompts(read_jsonl(source), config["split"])
    # Validate candidate settings without changing a previously frozen collection.
    with tempfile.TemporaryDirectory() as temporary:
        comparison = comparison_config(config, Path(temporary))
    question_path = config["source"].get("question_model_config")
    question_spec = json.loads(Path(question_path).read_text()) if question_path else None
    identity = {
        "source_sha256": hash_file(source),
        "split_rows_sha256": digest(rows),
        "execution_signature": comparison["execution_signature"],
        "actions": config["actions"],
        "policy_actions": policy_actions(config["deployment"], config["actions"]),
        "seeds": comparison["seeds"],
        "question_model": question_spec,
    }
    marker = output / "collection.json"
    if marker.exists() and json.loads(marker.read_text())["identity"] != identity:
        raise ValueError("Collection inputs changed; choose a new output directory")
    if generate_questions:
        from tt_eval_main.tt_eval.evaluation import load_panel
        from tt_eval_main.tt_eval.runner import build_arg_parser

        args = build_arg_parser().parse_args(comparison["runner_args"])
        names = (
            {spec["name"] for spec in load_panel(Path(args.judges_config))[0]}
            if args.judges_config
            else {"final_verifier"}
        )
        if config.get("judge") not in names:
            raise ValueError(f"Set workflow judge to one of the collection's final judges: {sorted(names)}")
    write_json(
        output / "comparison-config.json",
        {k: comparison[k] for k in ("strategies", "budgets", "seeds", "runner_args", "limits")},
    )
    write_json(
        marker,
        {
            "identity": identity,
            "identity_sha256": digest(identity),
            "cost_scope": "collection explores every eligible action; deployment time/FLOP bounds filter labels AFTER measurement",
        },
    )
    generator = None
    for row in rows:
        if row.get("questions"):
            continue
        if not generate_questions:
            row["questions"] = ["Questions are generated before collection"]
            continue
        if question_spec is None:
            raise ValueError("Prompts without questions need source.question_model_config")
        key = digest({"prompt": row["prompt"], "spec": question_spec})
        cache = output / "question-cache" / f"{key}.json"
        if cache.exists():
            generated = json.loads(cache.read_text())
            if generated.get("cache_key") != key:
                raise ValueError("Question cache identity mismatch")
        else:
            from tt_eval_main.tt_eval.components import QuestionGenerator
            from tt_eval_main.tt_eval.evaluation import client_from_spec

            if generator is None:
                generator = QuestionGenerator(client_from_spec(question_spec, 3600))
            generated = {**generator.generate(row["prompt"]), "cache_key": key, "model": question_spec}
            generated["fallback"] = generated["questions"] == [
                f"Does the image satisfy this prompt: {row['prompt']}?"
            ]
            write_json(cache, generated)
        validate_questions(generated["questions"])
        row["questions"] = generated["questions"]
        row["question_generation"] = generated
    if generate_questions:
        write_jsonl(output / "prompts.jsonl", rows)
    return collection_plan(config, comparison, rows)


def collect(config, output, *, plan_only=False, retry_failed=False, max_sweep_seconds=None):
    output = Path(output).resolve()
    with output_lock(output):
        manifest = prepare_collection(config, output, generate_questions=not plan_only)
        if plan_only:
            summary = {
                "cells": len(manifest["cells"]),
                "total_image_calls": sum(c["execution_budget"] for c in manifest["cells"]),
                "questions_to_generate": sum(
                    not r.get("questions") for r in read_jsonl(config["source"]["path"])
                ),
                "model_calls_launched": 0,
                "cost_note": "adds all in-loop and final judge calls; wall time/FLOPs unknown until measured",
                "splits": {
                    s: len({c["prompt_id"] for c in manifest["cells"] if c["split"] == s})
                    for s in ("train", "val", "test")
                },
            }
            write_json(output / "planned-collection.json", summary)
            return summary
        result = run_plan(manifest, output / "comparison", max_sweep_seconds, retry_failed)
        return {
            "report": str(output / "comparison" / "comparison.json"),
            "planned": result["planned_cells"],
            "recorded": result["recorded_cells"],
            "errors": result["failed_cells"],
        }


def export_dataset(config, output, rollouts=None):
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new dataset output directory")
    source_kind = config["source"]["kind"]
    source = (
        Path(rollouts)
        if rollouts
        else Path(config["source"]["path"])
        if source_kind == "rollouts"
        else None
    )
    if source is None:
        raise ValueError("Pass --rollouts <collection>/comparison/comparison.json after collection")
    rows = normalize_rollouts(source, config.get("judge"))
    # A suite comparison names actions by strategy/budget; map to configured IDs.
    pairs = {(spec["strategy"], spec["budget"]): a for a, spec in config["actions"].items()}
    if source.suffix == ".json":
        report = json.loads(source.read_text())
        if source_kind == "prompts":
            with tempfile.TemporaryDirectory() as temporary:
                expected = comparison_config(config, Path(temporary))
            if expected["execution_signature"] != report["execution_signature"]:
                raise ValueError("Collection report uses a different model/judge/cost protocol than this workflow")
        for row in rows:
            pair = (row["strategy"], row["budget"])
            if pair not in pairs:
                raise ValueError("Report contains an action absent from workflow.actions")
            row["action"] = pairs[pair]
        # Preserve unrun cells as missing observations, including entirely unrun prompts.
        plan_path = source.parent / "plan.json"
        if (
            report.get("planned_cells", len(report["records"])) > len(report["records"])
            and not plan_path.exists()
        ):
            raise ValueError("Partial comparison needs its adjacent plan.json to preserve unrun prompts")
        if plan_path.exists():
            planned = json.loads(plan_path.read_text())
            if (
                planned["config"]["execution_signature"] != report["execution_signature"]
                or planned["fingerprint"] != report.get("plan_fingerprint")
                or len(planned["cells"]) != report.get("planned_cells")
            ):
                raise ValueError("Plan/report identity or cell counts differ")
            recorded = {r["cell_id"] for r in report["records"]}
            if not recorded <= {c["cell_id"] for c in planned["cells"]}:
                raise ValueError("Report contains cells outside its plan")
            for cell in planned["cells"]:
                if cell["cell_id"] not in recorded:
                    pair = (cell["executed_strategy"], cell["budget"])
                    if pair in pairs:
                        rows.append(
                            {
                                **cell,
                                "action": pairs[pair],
                                "status": "unrun",
                                "reward": None,
                                "protocol_id": report["execution_signature"] + ":judge:" + config["judge"],
                                "sample_id": cell["seed"],
                                "provenance": {"source": "planned_unrun", "cell_id": cell["cell_id"]},
                            }
                        )
    if rows and not any(row.get("split") for row in rows):
        unique = {}
        for row in rows:
            candidate = {
                key: row[key] for key in ("prompt_id", "prompt", "group_id", "prompt_group_id") if key in row
            }
            if row["prompt_id"] in unique and unique[row["prompt_id"]] != candidate:
                raise ValueError("Prompt ID has conflicting group/text metadata")
            unique[row["prompt_id"]] = candidate
        assigned = {r["prompt_id"]: r["split"] for r in split_prompts(list(unique.values()), config["split"])}
        rows = [{**row, "split": assigned[row["prompt_id"]]} for row in rows]
    manifest, exports, unlabeled = build_oracle_dataset(
        rows,
        config["deployment"],
        actions=config["actions"],
        allow_partial=config.get("allow_partial", False),
        val_fraction=config["split"]["val_fraction"],
        seed=config["split"]["seed"],
    )
    manifest.update(source_sha256=hash_file(source), workflow_sha256=digest(config), source_kind=source_kind)
    for split, items in exports.items():
        write_jsonl(output / f"{split}.jsonl", items)
        prediction_rows = items + [r for r in unlabeled if r["split"] == split]
        write_jsonl(
            output / f"{split}-prompts.jsonl",
            [
                {key: row[key] for key in ("prompt_id", "prompt", "max_budget", "prompt_group_id", "split")}
                for row in prediction_rows
            ],
        )
    write_jsonl(output / "unlabeled.jsonl", unlabeled)
    names = (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "unlabeled.jsonl",
        "train-prompts.jsonl",
        "val-prompts.jsonl",
        "test-prompts.jsonl",
    )
    manifest["files"] = {name: hash_file(output / name) for name in names}
    write_json(output / "manifest.json", manifest)
    write_json(output / "workflow.json", config)
    summary = {
        "counts": manifest["counts"],
        "unlabeled": len(unlabeled),
        "profile": manifest["deployment_profile"],
        "training_ready": bool(
            exports["train"] and (exports["val"] or any(r["split"] == "val" for r in unlabeled))
        ),
        "unlabeled_reasons": {
            reason: sum(r["reason"] == reason for r in unlabeled)
            for reason in sorted({r["reason"] for r in unlabeled})
        },
    }
    write_json(output / "summary.json", summary)
    return summary


def train(config, data, output, *, init_adapter=None, device=None, base=None):
    from .router_train import train_router

    manifest = json.loads((data / "manifest.json").read_text())
    if (
        manifest.get("deployment_profile_sha256") != digest(config["deployment"])
        or manifest["actions"] != config["actions"]
    ):
        raise ValueError("Training config and dataset deployment profiles differ; export a new dataset")
    settings = {**config["training"], "data": data, "output": output, "init_adapter": init_adapter}
    if device:
        settings["device"] = device
    if base:
        settings["base"] = base
    train_router(argparse.Namespace(**settings))
    return {"bundle": str(output / "best_lora")}


def evaluate_predictions(data, predictions, split, output):
    from .router_train import summarize_validation

    manifest = json.loads((data / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if hash_file(data / name) != expected:
            raise ValueError("Dataset hash mismatch")
    rows = read_jsonl(data / f"{split}.jsonl")
    rows += [r for r in read_jsonl(data / "unlabeled.jsonl") if r["split"] == split]
    if not rows:
        raise ValueError(f"No {split} prompts in dataset")
    predictions = read_jsonl(predictions)
    by_id = {r["prompt_id"]: r for r in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {r["prompt_id"] for r in rows}:
        raise ValueError("Predict exactly once for every prompt in this split, including unlabeled prompts")
    scored = []
    for row in rows:
        prediction = by_id[row["prompt_id"]]
        if (
            prediction.get("prompt_sha256") != digest(row["prompt"])
            or prediction.get("deployment_profile_sha256") != manifest["deployment_profile_sha256"]
        ):
            raise ValueError("Prediction prompt/profile identity mismatch")
        action = prediction["chosen_action"]
        if action not in manifest["policy_action_ids"]:
            raise ValueError("Predicted action is outside deployment policy")
        scored.append(
            {
                "prompt_id": row["prompt_id"],
                "chosen_action": action,
                "selected_metrics": row.get("metrics", {}).get(action, {}),
                "evaluation": evaluate_choice(row, action, manifest["deployment_profile"]),
            }
        )
    _, metrics = summarize_validation(scored, manifest["deployment_profile"])
    result = {
        "split": split,
        "metrics": {k.replace("validation_", "evaluation_"): v for k, v in metrics.items()},
        "predictions": scored,
        "scope": "offline rollout estimates, excludes router serving overhead; test scores must not select checkpoints",
    }
    write_json(output, result)
    return result["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "collect", "export", "train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "collect":
            cmd.add_argument("--retry-failed", action="store_true")
            cmd.add_argument("--max-sweep-seconds", type=float)
        if name == "export":
            cmd.add_argument("--rollouts", type=Path)
        if name == "train":
            cmd.add_argument("--data", type=Path, required=True)
            cmd.add_argument("--init-adapter", type=Path)
            cmd.add_argument("--device")
            cmd.add_argument("--base")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--predictions", type=Path, required=True)
    evaluation.add_argument("--split", choices=["val", "test"], default="test")
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "evaluate":
        result = evaluate_predictions(args.data, args.predictions, args.split, args.output)
    else:
        config = load_config(args.config)
        if args.command in ("collect", "plan"):
            result = collect(
                config,
                args.output,
                plan_only=args.command == "plan",
                retry_failed=getattr(args, "retry_failed", False),
                max_sweep_seconds=getattr(args, "max_sweep_seconds", None),
            )
        elif args.command == "export":
            result = export_dataset(config, args.output, args.rollouts)
        else:
            result = train(
                config,
                args.data,
                args.output,
                init_adapter=args.init_adapter,
                device=args.device,
                base=args.base,
            )
    print(json.dumps(result, indent=2))
    if args.command == "collect" and (result["errors"] or result["recorded"] < result["planned"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
