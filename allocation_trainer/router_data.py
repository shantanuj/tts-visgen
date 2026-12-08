"""Build masked ranking data from rollout files or comparison.json."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from tt_eval_main.tt_eval.comparison import validate_routed_strategy
from tt_eval_main.tt_eval.json_utils import write_json
from tt_eval_main.tt_eval.router_contract import ACTION_IDS

from .router import action_shape, hash_file, read_jsonl, text_for


def normalize_rollouts(path, judge=None):
    if Path(path).suffix == ".json":
        report = json.loads(Path(path).read_text())
        result = []
        if not judge:
            raise ValueError("Select --judge explicitly when exporting suite results")
        for row in report["records"]:
            value = row.get("summary", {}).get("judgments", {}).get(judge, {})
            if value.get("status") != "ok" or row["strategy"] == "router":
                continue
            strategy = row["executed_strategy"]
            budget = row["budget"]
            action = strategy if strategy in ACTION_IDS else f"b{budget}_{strategy}"
            # Independent final judge rewards only; never search-time selection scores.
            result.append(
                {
                    "prompt_id": row["prompt_id"],
                    "prompt": row["prompt"],
                    "action": action,
                    "strategy": strategy,
                    "budget": budget,
                    "reward": value["mean_score"],
                    "protocol_id": report["execution_signature"] + ":judge:" + judge,
                    "split": row.get("split"),
                    "group_id": row.get("group_id", row["prompt_id"]),
                }
            )
        return result
    return read_jsonl(path)


def export_rollouts(args):
    if args.output.exists():
        raise ValueError("Choose a new data output directory")
    if not 0 < args.val_fraction < 1:
        raise ValueError("val-fraction must be in (0,1)")
    rows = normalize_rollouts(args.rollouts, args.judge)
    if not rows:
        raise ValueError("No valid rollout rows")
    protocols = {r.get("protocol_id") for r in rows}
    if len(protocols) != 1 or None in protocols:
        raise ValueError(
            "Use one explicit protocol_id (same generator, judge, question protocol, costs) per export"
        )
    actions = {}
    prompts = {}
    reward_samples = defaultdict(list)
    fixed_splits = {}
    groups = {}
    text_owners = {}
    for r in rows:
        pid = r["prompt_id"]
        prompt = r["prompt"]
        a = r["action"]
        reward = r["reward"]
        if not isinstance(pid, str) or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Invalid prompt identity")
        if type(reward) not in (int, float) or not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("Rewards must be finite [0,1]")
        if pid in prompts and prompts[pid] != prompt:
            raise ValueError("Prompt ID maps to multiple texts")
        prompts[pid] = prompt
        group = r.get("group_id") or pid
        if pid in groups and groups[pid] != group:
            raise ValueError("Prompt has conflicting group IDs")
        groups[pid] = group
        text = " ".join(prompt.casefold().split())
        if text in text_owners and text_owners[text] != group:
            raise ValueError("Identical prompt text spans groups")
        text_owners[text] = group
        if r.get("split"):
            if r["split"] not in ("train", "val", "test"):
                raise ValueError("split must be train, val or test")
            if group in fixed_splits and fixed_splits[group] != r["split"]:
                raise ValueError("Group crosses splits")
            fixed_splits[group] = r["split"]
        budget = action_shape(a)[0] if a in ACTION_IDS else r.get("budget")
        if type(budget) is not int or budget < 1:
            raise ValueError("Action needs a positive image budget")
        strategy = validate_routed_strategy(r.get("strategy", a), budget)
        if a in ACTION_IDS and strategy != a:
            raise ValueError("A fixed router action must retain its matching strategy")
        if "budget" in r and (type(r["budget"]) is not int or r["budget"] != budget):
            raise ValueError("Rollout budget conflicts with its fixed router action")
        spec = {"strategy": strategy, "budget": budget}
        if a in actions and actions[a] != spec:
            raise ValueError("Action has inconsistent definition")
        actions[a] = spec
        reward_samples[(pid, a)].append(float(reward))
    if set(actions) == set(ACTION_IDS):
        ids = list(ACTION_IDS)
        contract = "nine_action_v1"
    else:
        ids = sorted(actions, key=lambda a: (actions[a]["budget"], a))
        contract = "strategy_actions_v1"
    if len(ids) < 2:
        raise ValueError("Need at least two observed actions")
    allgroups = sorted(set(groups.values()))
    remaining = [g for g in allgroups if g not in fixed_splits]
    if fixed_splits and remaining:
        raise ValueError("Supply splits for all prompt groups or omit every split")
    if not fixed_splits:
        if len(allgroups) < 2:
            raise ValueError("Need at least two independent prompt groups")
        random.Random(args.seed).shuffle(allgroups)
        n = max(1, min(len(allgroups) - 1, round(len(allgroups) * args.val_fraction)))
        fixed_splits = {g: "val" if i < n else "train" for i, g in enumerate(allgroups)}
    manifest = {
        "schema": "tts-router-data/v1",
        "action_ids": ids,
        "actions": actions,
        "contract": contract,
        "costs": {a: float(actions[a]["budget"]) for a in ids},
        "cost_scope": "visual_calls",
        "source_sha256": hash_file(args.rollouts),
        "protocol_id": next(iter(protocols)),
        "seed": args.seed,
        "split_policy": "prompt-group-disjoint; provided splits preserved; test excluded from training",
    }
    exports = {"train": [], "val": [], "test": []}
    skipped = []
    for pid, prompt in prompts.items():
        for budget in sorted({v["budget"] for v in actions.values()}):
            observed = {
                a: statistics.mean(reward_samples[(pid, a)])
                for a in ids
                if actions[a]["budget"] <= budget and (pid, a) in reward_samples
            }
            if len(observed) < 2:
                skipped.append(
                    {"prompt_id": pid, "budget": budget, "reason": "fewer than two observed eligible actions"}
                )
                continue
            split = fixed_splits[groups[pid]]
            exports[split].append(
                {
                    "prompt_id": pid,
                    "prompt_group_id": groups[pid],
                    "prompt": prompt,
                    "max_budget": budget,
                    "rewards": observed,
                    "router_text": text_for(manifest, prompt, budget),
                    "split": split,
                }
            )
    if not exports["train"] or not exports["val"]:
        raise ValueError("Export must have nonempty train and validation sets")
    args.output.mkdir(parents=True)
    for split, items in exports.items():
        (args.output / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
        )
    manifest.update(
        files={f"{s}.jsonl": hash_file(args.output / f"{s}.jsonl") for s in exports},
        counts={s: len(v) for s, v in exports.items()},
        skipped=skipped,
    )
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps({"data": str(args.output), "counts": manifest["counts"], "actions": len(ids)}))
