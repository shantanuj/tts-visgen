"""Portable LoRA router trainer; new adapters or continued adapter training.

--router-type classifier: nine-way (or N-way) classification head trained with
    cross-entropy on the oracle action plus a reward/cost-aware pairwise ranking
    loss (the released nine-action routers).
--router-type generative: causal LM trained by supervised fine-tuning to write
    the oracle action ID after the routing text; actions whose reward is within
    --tie-epsilon of the best are expanded as separate targets.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from tt_eval_main.tt_eval.json_utils import write_json

from .router import (
    choose,
    completion_text,
    eligible_action_ids,
    generative_scores,
    hash_file,
    load_model,
    read_jsonl,
    router_type,
    text_for,
    validate_deployment_policy,
    verify_bundle,
)


def validate_continuation(parent, manifest):
    if parent["schema"] != "tts-router/v1":
        raise ValueError("Continue one ensemble member at a time")
    if parent["action_ids"] != manifest["action_ids"] or parent["contract"] != manifest["contract"]:
        raise ValueError("Continued training requires identical action order and input contract")
    if router_type(parent) != router_type(manifest):
        raise ValueError("Continued training requires the same router type")
    if manifest["contract"] != "nine_action_v1" and parent.get("actions") != manifest["actions"]:
        raise ValueError("Continued training requires identical action strategies and budgets")
    if any(parent.get(key) != manifest.get(key) for key in ("base_model", "base_revision", "max_length")):
        raise ValueError("Continued training must keep base model, revision and maximum length")


def validate_training_rows(data, splits, unlabeled=()):
    """Validate supervision and split isolation before loading any model."""
    owners = {}
    text_owners = {}
    ids = set(data["action_ids"])
    profile = data.get("deployment_profile")
    validate_deployment_policy(data)
    grouped = [(split, row, True) for split, rows in splits.items() for row in rows]
    grouped += [(row.get("split"), row, False) for row in unlabeled]
    seen = set()
    for split, row, supervised in grouped:
        if split not in ("train", "val", "test") or row.get("split", split) != split:
            raise ValueError("Row split conflicts with its dataset partition")
        group = row["prompt_group_id"]
        if group in owners and owners[group] != split:
            raise ValueError("Training data has prompt-group split leakage")
        owners[group] = split
        normalized = " ".join(row["prompt"].casefold().split())
        if not normalized or (normalized in text_owners and text_owners[normalized] != group):
            raise ValueError("Identical prompt texts must share one split group")
        text_owners[normalized] = group
        identity = (row["prompt_id"], row["max_budget"])
        if identity in seen:
            raise ValueError("Duplicate prompt/budget row in labeled or unlabeled data")
        seen.add(identity)
        eligible = set(eligible_action_ids(data, row))
        if not supervised:
            if not profile or row.get("oracle_action") is not None:
                raise ValueError("Unlabeled deployment rows cannot supply oracle supervision")
            continue
        rewards = row["rewards"]
        if (
            not rewards
            or not set(rewards) <= ids
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in rewards.values())
        ):
            raise ValueError("Invalid observed action rewards")
        if not set(rewards) <= eligible:
            raise ValueError("Training rewards include actions outside the deployment budget or policy")
        if profile:
            label = row.get("oracle_action")
            if label not in rewards or label not in row.get("feasible_actions", []):
                raise ValueError("Deployment training requires an observed, feasible oracle_action")
            if not set(rewards) <= set(row.get("observed_actions", [])):
                raise ValueError("Unobserved actions must not become router training targets")


def summarize_validation(predictions, profile=None):
    """Select checkpoints using deployment outcomes, never the rank targets."""
    if not profile:
        score = sum(r["reward"] for r in predictions) / len(predictions)
        return (score,), {"validation_mean_reward": score}
    known = [r for r in predictions if r["evaluation"]["feasible"] is not None]
    feasible = [r for r in known if r["evaluation"]["feasible"]]
    violations = sum(r["evaluation"]["violation_count"] for r in known)
    utilities = [r["evaluation"]["objective_utility"] for r in known]
    values = [r["evaluation"]["objective_value"] for r in known]
    mean_utility = sum(utilities) / len(utilities) if utilities else None
    mean_objective = sum(values) / len(values) if values else None
    # Cohort throughput is outputs / total wall time. Arithmetic averaging of
    # per-prompt rates would overweight fast prompts and can rank policies wrong.
    aggregate_objective = (
        len(values) / sum(1 / value for value in values)
        if values and profile["objective"]["metric"] == "throughput_per_hour"
        else mean_objective
    )
    objective_utility = (
        aggregate_objective * (1 if profile["objective"]["direction"] == "max" else -1)
        if aggregate_objective is not None
        else None
    )
    selected_metrics = {}
    for metric in ("accuracy", "full_solve_rate", "latency_sec", "image_calls", "estimated_tflops"):
        observed = [r.get("selected_metrics", {}).get(metric) for r in predictions]
        present = [v for v in observed if v is not None]
        selected_metrics[metric] = {
            "mean_over_measured": sum(present) / len(present) if present else None,
            "measured_rows": len(present),
            "total_rows": len(predictions),
        }
    latencies = selected_metrics["latency_sec"]
    selected_metrics["throughput_per_hour"] = {
        "serial_rate_over_measured": 3600 / latencies["mean_over_measured"]
        if latencies["mean_over_measured"]
        else None,
        "measured_rows": latencies["measured_rows"],
        "total_rows": len(predictions),
    }
    # Coverage precedes constraint satisfaction. Missing validation outcomes must
    # not look better than a measured violation. All complete grids have 100% coverage.
    key = (
        len(known),
        len(feasible),
        -violations,
        objective_utility if objective_utility is not None else -math.inf,
    )
    return key, {
        "validation_rows": len(predictions),
        "validation_covered_rows": len(known),
        "validation_uncovered_rows": len(predictions) - len(known),
        "validation_coverage": len(known) / len(predictions),
        "validation_feasible_rows": len(feasible),
        "validation_feasible_fraction": len(feasible) / len(predictions),
        "validation_constraint_violations": violations,
        "validation_objective": profile["objective"],
        "validation_mean_objective": mean_objective,
        "validation_mean_objective_utility": mean_utility,
        "validation_aggregate_objective": aggregate_objective,
        "validation_selected_metrics": selected_metrics,
        "objective_aggregation": "cohort serial throughput = harmonic mean per-prompt rates; other objectives = arithmetic mean",
        "checkpoint_selection": "lexicographic: covered rows, feasible rows, fewer constraint violations, directed aggregate objective",
        "constraint_scope": "empirical per-prompt rollout estimates; not deployment guarantees",
    }


def train_router(args):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoTokenizer

    if args.output.exists():
        raise ValueError("Choose a new training output directory")
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.rank < 1
        or args.learning_rate <= 0
        or not 0 <= args.listwise_weight <= 1
        or args.tie_epsilon < 0
        or getattr(args, "router_type", "classifier") not in ("classifier", "generative")
    ):
        raise ValueError("Invalid training hyperparameters")
    data = json.loads((args.data / "manifest.json").read_text())
    for filename, sha in data["files"].items():
        if hash_file(args.data / filename) != sha:
            raise ValueError("Training data hash mismatch")
    train = read_jsonl(args.data / "train.jsonl")
    val = read_jsonl(args.data / "val.jsonl")
    test_path = args.data / "test.jsonl"
    unlabeled_path = args.data / "unlabeled.jsonl"
    if unlabeled_path.exists() and "unlabeled.jsonl" not in data["files"]:
        raise ValueError("Unlabeled data must be covered by the dataset manifest hash")
    unlabeled = read_jsonl(unlabeled_path) if unlabeled_path.exists() else []
    if data.get("unlabeled_count", 0) != len(unlabeled):
        raise ValueError("Dataset unlabeled_count does not match unlabeled.jsonl")
    validate_training_rows(
        data,
        {"train": train, "val": val, "test": read_jsonl(test_path) if test_path.exists() else []},
        unlabeled,
    )
    labeled_val_count = len(val)
    val += [row for row in unlabeled if row["split"] == "val"]
    if not train or not val:
        raise ValueError("Need labeled training data and nonempty validation prompts")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    manifest = {
        **{k: data[k] for k in ("action_ids", "actions", "contract", "costs", "cost_scope")},
        "schema": "tts-router/v1",
        "router_type": getattr(args, "router_type", "classifier"),
        "base_model": args.base,
        "base_revision": args.revision,
        "max_length": args.max_length,
        "epsilon": 0.0,
        "training_data_sha256": hash_file(args.data / "manifest.json"),
    }
    for key in (
        "deployment_profile",
        "deployment_profile_id",
        "deployment_profile_sha256",
        "policy_action_ids",
        "reward_semantics",
    ):
        if key in data:
            manifest[key] = data[key]
    if args.init_adapter:
        parent = verify_bundle(args.init_adapter)
        validate_continuation(parent, manifest)
        manifest["parent_manifest_sha256"] = hash_file(args.init_adapter / "manifest.json")
        manifest["parent_deployment_profile_sha256"] = parent.get("deployment_profile_sha256")
    generative = manifest["router_type"] == "generative"
    model = load_model(manifest, device=args.device)
    manifest["approx_active_parameters"] = sum(
        p.numel() for n, p in model.named_parameters() if "embed" not in n and "lm_head" not in n
    )
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        tokenizer = AutoTokenizer.from_pretrained(args.init_adapter, trust_remote_code=False)
    else:
        targets = {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
        }
        present = sorted(
            {
                name.rsplit(".", 1)[-1]
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in targets
            }
        )
        if not present:
            raise ValueError("No supported LoRA target modules")
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM if generative else TaskType.SEQ_CLS,
                r=args.rank,
                lora_alpha=args.rank,
                lora_dropout=0.05,
                target_modules=present,
                modules_to_save=None if generative else ["score"],
            ),
        )
        tokenizer = AutoTokenizer.from_pretrained(args.base, revision=args.revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(args.device)
    model.config.use_cache = False
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    ids = manifest["action_ids"]
    costs = torch.tensor([manifest["costs"][a] for a in ids], device=args.device)
    # Profile targets are ordinal utilities, so an accuracy-scale tolerance
    # cannot be applied to their rank spacing. Exact utility ties use the
    # explicit oracle label; the legacy reward tolerance remains unchanged.
    ranking_epsilon = 0.0 if manifest.get("deployment_profile") else args.tie_epsilon

    def encode(rows):
        tokens = tokenizer(
            [text_for(manifest, r["prompt"], r["max_budget"]) for r in rows],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        tokens = {k: v.to(args.device) for k, v in tokens.items() if k in ("input_ids", "attention_mask")}
        return tokens

    def batch(rows):
        tokens = encode(rows)
        mask = torch.tensor([[a in r["rewards"] for a in ids] for r in rows], device=args.device)
        rewards = torch.tensor([[r["rewards"].get(a, 0.0) for a in ids] for r in rows], device=args.device)
        labels = []
        for r in rows:
            scores = {a: r["rewards"][a] for a in ids if a in r["rewards"]}
            label = (
                r["oracle_action"]
                if manifest.get("deployment_profile")
                else choose(scores, manifest["costs"], args.tie_epsilon)
            )
            labels.append(ids.index(label))
        return tokens, mask, rewards, torch.tensor(labels, device=args.device)

    def sft_targets(row):
        if manifest.get("deployment_profile"):
            return [row["oracle_action"]]
        top = max(row["rewards"].values())
        return [a for a in ids if a in row["rewards"] and row["rewards"][a] >= top - args.tie_epsilon - 1e-12]

    def sft_loss(examples):
        sequences, labels = [], []
        for row, action in examples:
            prompt = tokenizer(
                text_for(manifest, row["prompt"], row["max_budget"]),
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_length,
            )["input_ids"]
            target = tokenizer(completion_text(action, tokenizer), add_special_tokens=False)["input_ids"]
            sequences.append(prompt + target)
            labels.append([-100] * len(prompt) + target)
        width = max(map(len, sequences))
        pad = tokenizer.pad_token_id
        ids_ = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=args.device)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=args.device)
        target = torch.tensor([lab + [-100] * (width - len(lab)) for lab in labels], device=args.device)
        return model(input_ids=ids_, attention_mask=mask, labels=target).loss

    history = []
    best = None
    args.output.mkdir(parents=True)
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train)
        losses = []
        examples = [(row, action) for row in train for action in sft_targets(row)] if generative else train
        if generative:
            random.shuffle(examples)
        for start in range(0, len(examples), args.batch_size):
            if generative:
                loss = sft_loss(examples[start : start + args.batch_size])
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
                continue
            tokens, mask, rewards, labels = batch(train[start : start + args.batch_size])
            logits = model(**tokens).logits.float()
            ce = F.cross_entropy(logits.masked_fill(~mask, torch.finfo(logits.dtype).min), labels)
            delta = rewards[:, :, None] - rewards[:, None, :]
            cost_delta = costs[:, None] - costs[None, :]
            sign = torch.where(delta.abs() > ranking_epsilon, delta.sign(), -cost_delta.sign())
            pairmask = (
                mask[:, :, None]
                & mask[:, None, :]
                & torch.triu(torch.ones_like(cost_delta, dtype=torch.bool), diagonal=1)
                & (sign != 0)
            )
            weights = torch.where(
                delta.abs() > ranking_epsilon,
                delta.abs(),
                ranking_epsilon
                * (1 + cost_delta.abs() / torch.maximum(costs[:, None], costs[None, :]).clamp_min(1e-12)),
            )
            pairloss = F.softplus(-sign * (logits[:, :, None] - logits[:, None, :]))
            pw = (pairloss[pairmask] * weights[pairmask]).sum() / weights[pairmask].sum().clamp_min(1e-12)
            loss = args.listwise_weight * ce + (1 - args.listwise_weight) * pw
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        validation = []
        with torch.inference_mode():
            for start in range(0, len(val), args.batch_size):
                rows = val[start : start + args.batch_size]
                if generative:
                    logits = [None] * len(rows)
                else:
                    tokens = encode(rows)
                    logits = model(**tokens).logits.float().cpu().tolist()
                for row, values in zip(rows, logits):
                    # Oracle infeasibility is not known at inference; do not mask
                    # it out of validation. Legacy partial ranking exports retain
                    # their original observed-actions-only evaluation.
                    eligible = (
                        eligible_action_ids(manifest, row)
                        if manifest.get("deployment_profile")
                        else list(row["rewards"])
                    )
                    if generative:
                        scores, _ = generative_scores(
                            model, tokenizer, text_for(manifest, row["prompt"], row["max_budget"]),
                            eligible, args.max_length, args.device,
                        )
                    else:
                        scores = dict(zip(ids, values))
                    chosen = choose(scores, manifest["costs"], 0.0, eligible)
                    reward = row.get("rewards", {}).get(chosen)
                    evaluation = {}
                    if manifest.get("deployment_profile"):
                        from .oracle import evaluate_choice

                        evaluation = {
                            "evaluation": evaluate_choice(row, chosen, manifest["deployment_profile"])
                        }
                    validation.append(
                        {
                            "prompt_id": row["prompt_id"],
                            "max_budget": row["max_budget"],
                            "chosen_action": chosen,
                            "reward": reward,
                            "oracle_labeled": row.get("oracle_action") is not None
                            if manifest.get("deployment_profile")
                            else True,
                            "unlabeled_reason": row.get("reason"),
                            "selected_metrics": row.get("metrics", {}).get(chosen, {}),
                            **evaluation,
                        }
                    )
        score, metrics = summarize_validation(validation, manifest.get("deployment_profile"))
        metrics.update(
            validation_labeled_rows=labeled_val_count, validation_unlabeled_rows=len(val) - labeled_val_count
        )
        history.append({"epoch": epoch + 1, "loss": sum(losses) / len(losses), **metrics})
        write_json(args.output / "history.json", history)
        if best is None or score > best:
            best = score
            dest = args.output / "best_lora"
            model.save_pretrained(dest, safe_serialization=True)
            tokenizer.save_pretrained(dest)
            manifest.update(
                training={
                    "seed": args.seed,
                    "selected_epoch": epoch + 1,
                    **metrics,
                    "objective": "supervised fine-tuning: CE on the oracle action ID (ties expanded)"
                    if generative
                    else "listwise CE to constrained empirical oracle + observed-action ordinal ranking"
                    if manifest.get("deployment_profile")
                    else "listwise CE + reward/cost-aware pairwise ranking",
                    "validation_scope": "all validation prompts, including no-feasible and incomplete unlabeled rows; training loss uses labeled training rows only",
                    "source_unlabeled_prompt_count": data.get("unlabeled_count", 0),
                    "listwise_weight": args.listwise_weight,
                    "tie_epsilon": args.tie_epsilon,
                    "effective_pairwise_tie_epsilon": ranking_epsilon,
                    "learning_rate": args.learning_rate,
                    "continuation": "new optimizer; adapter weights continued"
                    if args.init_adapter
                    else "new LoRA on pretrained backbone"
                    if generative
                    else "new LoRA and classifier on pretrained backbone",
                }
            )
            manifest["files"] = {
                p.name: hash_file(p) for p in dest.iterdir() if p.is_file() and p.name != "manifest.json"
            }
            write_json(dest / "manifest.json", manifest)
            write_json(args.output / "validation_predictions.json", validation)
        print(json.dumps(history[-1]), flush=True)
    write_json(
        args.output / "training.json",
        {
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "best_checkpoint_selection_key": [v if math.isfinite(v) else None for v in best],
            **({"best_validation_mean_reward": best[0]} if not manifest.get("deployment_profile") else {}),
            "test_used": False,
        },
    )
