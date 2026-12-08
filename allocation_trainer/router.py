#!/usr/bin/env python3
"""Portable LoRA routers: verify, export rollouts, train, predict.

Two router types share one bundle format and decision rule:
  classifier  sequence-classification head, one score per action
              (the released nine-action routers)
  generative  causal LM that writes the action ID after the routing text;
              an action's score is the log-likelihood of writing it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_eval_main.tt_eval.comparison import digest
from tt_eval_main.tt_eval.json_utils import write_json
from tt_eval_main.tt_eval.router_contract import action_shape, allowed_actions, routing_text


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def verify_bundle(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema") == "tts-router-ensemble/v1":
        for member in manifest["members"]:
            if hash_file(path / member["path"] / "manifest.json") != member["manifest_sha256"]:
                raise ValueError("Ensemble member manifest hash mismatch")
            verify_bundle(path / member["path"])
    elif manifest.get("schema") == "tts-router/v1":
        if not manifest.get("files") or "adapter_model.safetensors" not in manifest["files"]:
            raise ValueError("Bundle lacks adapter weights")
        for filename, expected in manifest["files"].items():
            if hash_file(path / filename) != expected:
                raise ValueError(f"Bundle hash mismatch: {filename}")
        validate_deployment_policy(manifest)
    else:
        raise ValueError("Unsupported router bundle")
    return manifest


ROUTER_TYPES = ("classifier", "generative")
# Released nine-action router (paper App. "Adaptive Allocation Policy"), pinned to one Hub commit.
ROUTER_REPO = "shanj2024/tts-visgen-router"
ROUTER_REVISION = "249543cb9cf16657a54d5b13e81fc6a3c7688cf8"
DEFAULT_BUNDLE = Path("pretrained/nine_action_ensemble")


def download_bundle(output=DEFAULT_BUNDLE, repo=ROUTER_REPO, revision=ROUTER_REVISION):
    """Download a router bundle from the Hugging Face Hub and verify its file hashes."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, revision=revision, local_dir=output))
    verify_bundle(path)
    return path


def router_type(manifest):
    kind = manifest.get("router_type", "classifier")
    if kind not in ROUTER_TYPES:
        raise ValueError(f"Unsupported router_type: {kind}")
    return kind


def completion_text(action, tokenizer):
    """Target a generative router writes after the routing text."""
    return f" {action}{tokenizer.eos_token or ''}"


def generative_scores(model, tokenizer, text, actions, max_length, device):
    """Sum log-probability of writing each action ID; returns scores and tokens processed."""
    import torch

    prompt = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    sequences, lengths = [], []
    for action in actions:
        target = tokenizer(completion_text(action, tokenizer), add_special_tokens=False)["input_ids"]
        sequences.append(prompt + target)
        lengths.append(len(target))
    width = max(map(len, sequences))
    pad = tokenizer.pad_token_id
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=device)
    logits = model(input_ids=ids, attention_mask=mask).logits.float()
    logprobs = torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, ids[:, 1:, None])[..., 0]
    scores = {
        action: float(logprobs[i, len(seq) - 1 - n : len(seq) - 1].sum())
        for i, (action, seq, n) in enumerate(zip(actions, sequences, lengths))
    }
    return scores, int(mask.sum())


def rank_scores(scores):
    order = sorted(scores, key=lambda a: scores[a])
    result = {}
    for action in order:
        tied = [i for i, a in enumerate(order) if scores[a] == scores[action]]
        result[action] = (sum(tied) / len(tied)) / (len(order) - 1) if len(order) > 1 else 1.0
    return result


def choose(scores, costs, epsilon=0.0, eligible=None):
    eligible = list(scores if eligible is None else eligible)
    if (
        not eligible
        or epsilon < 0
        or any(not math.isfinite(scores[a]) or not math.isfinite(costs[a]) for a in eligible)
    ):
        raise ValueError("Invalid router scores/costs/eligibility")
    top = max(scores[a] for a in eligible)
    near = [a for a in eligible if scores[a] >= top - epsilon - 1e-12]
    return min(near, key=lambda a: (costs[a], list(scores).index(a)))


def ensemble_scores(member_scores, weights):
    normalized = [rank_scores(s) for s in member_scores]
    return {a: sum(w * s[a] for w, s in zip(weights, normalized)) for a in normalized[0]}


def text_for(manifest, prompt, budget):
    if manifest["contract"] == "nine_action_v1":
        return routing_text(prompt, budget)
    actions = [a for a in manifest["action_ids"] if manifest["actions"][a]["budget"] <= budget]
    descriptions = "\n".join(
        f"{a}: {manifest['actions'][a]['strategy']}, {manifest['actions'][a]['budget']} image calls"
        for a in actions
    )
    return f"Choose one allowed test-time image generation action for the prompt and maximum image-call budget.\nImage prompt: {prompt.strip()}\nMaximum visual-call budget: {budget}\nAllowed actions:\n{descriptions}\nAction:"


def validate_deployment_policy(manifest):
    profile = manifest.get("deployment_profile")
    if profile is None:
        return
    from allocation_trainer.oracle import normalize_profile, policy_actions

    actions = {a: manifest["actions"][a] for a in manifest["action_ids"]}
    if normalize_profile(profile, actions) != profile:
        raise ValueError("Deployment profile is not canonical")
    if manifest.get("deployment_profile_id") != profile["id"] or manifest.get("deployment_profile_sha256") != digest(profile):
        raise ValueError("Deployment profile identity or hash mismatch")
    if manifest.get("policy_action_ids") != policy_actions(profile, actions):
        raise ValueError("Policy action mask conflicts with deployment profile")


def eligible_action_ids(manifest, row):
    """Apply deployable masks, without looking at a prompt's oracle outcomes.

    A deployment policy is bound to its training profile. Accuracy, observed
    latency and FLOPs are empirical targets, not promises made by this mask.
    """
    budget = row.get("max_budget")
    if type(budget) is not int or budget < 1:
        raise ValueError("max_budget must be a positive integer")
    ids = manifest["action_ids"]
    if manifest["contract"] == "nine_action_v1":
        allowed = set(allowed_actions(budget))
    else:
        allowed = {a for a in ids if manifest["actions"][a]["budget"] <= budget}
    profile = manifest.get("deployment_profile")
    if profile:
        if budget != profile["budgets"]["image_calls"]:
            raise ValueError("Prediction budget differs from this router's bound deployment profile")
        profile_id = manifest.get("deployment_profile_id", profile["id"])
        if row.get("deployment_profile_id", profile_id) != profile_id:
            raise ValueError("Prediction requests a different deployment profile")
        expected_hash = manifest.get("deployment_profile_sha256")
        if expected_hash and row.get("deployment_profile_sha256", expected_hash) != expected_hash:
            raise ValueError("Prediction deployment profile hash mismatch")
        if "deployment_profile" in row and row["deployment_profile"] != profile:
            raise ValueError("Prediction cannot override the trained deployment profile")
        policy_ids = manifest.get("policy_action_ids")
        if not isinstance(policy_ids, list) or not policy_ids or not set(policy_ids) <= set(ids):
            raise ValueError("Deployment bundle needs valid policy_action_ids")
        allowed.intersection_update(policy_ids)
    elif any(key in row for key in ("deployment_profile", "deployment_profile_id", "deployment_profile_sha256")):
        raise ValueError("This router is not trained for a deployment profile")
    requested = row.get("allowed_actions")
    if requested is not None:
        if (
            not isinstance(requested, list)
            or not requested
            or any(not isinstance(a, str) for a in requested)
            or len(set(requested)) != len(requested)
            or not set(requested) <= set(ids)
        ):
            raise ValueError("allowed_actions must be a nonempty, unique subset of bundle action IDs")
        allowed.intersection_update(requested)
    result = [a for a in ids if a in allowed]
    if not result:
        raise ValueError("No action is available within the budget and deployment restrictions")
    return result


def load_model(manifest, base_override=None, device="cuda"):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification

    base = base_override or manifest["base_model"]
    revision = None if Path(base).exists() else manifest.get("base_revision")
    config = AutoConfig.from_pretrained(base, revision=revision, trust_remote_code=False)
    text = getattr(config, "text_config", config)
    generative = router_type(manifest) == "generative"
    if not generative:
        text.num_labels = len(manifest["action_ids"])
    kwargs = {}
    if config.model_type == "qwen3_5":
        kwargs["key_mapping"] = {"model.language_model.": "model."}
    loader = AutoModelForCausalLM if generative else AutoModelForSequenceClassification
    model, info = loader.from_pretrained(
        base,
        config=text,
        revision=revision,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        trust_remote_code=False,
        output_loading_info=True,
        **kwargs,
    )
    missing = set(info.get("missing_keys", []))
    bad = [
        k
        for k in info.get("unexpected_keys", [])
        if not k.startswith("model.visual.") and (generative or k != "lm_head.weight")
    ]
    allowed_missing = (
        {"lm_head.weight"} if generative and getattr(text, "tie_word_embeddings", False)
        else set() if generative
        else {"score.weight", "classifier.weight", "classifier.bias"}
    )
    if missing - allowed_missing or bad or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(f"Incomplete router backbone load: {info}")
    return model


def predict(bundle, prompts, output, device="cuda", base_override=None):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    if output.exists():
        raise ValueError("Prediction output exists")
    manifest = verify_bundle(bundle)
    members = manifest.get("members", [{"path": ".", "weight": 1.0}])
    policy = verify_bundle(bundle / members[0]["path"]) if "members" in manifest else manifest
    rows = read_jsonl(prompts)
    if not rows:
        raise ValueError("Prediction input is empty")
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("Expected prompt text")
        row.setdefault("prompt_id", digest(row["prompt"])[:16])
        row.setdefault("max_budget", policy.get("deployment_profile", {}).get("budgets", {}).get("image_calls", 16))
        if manifest.get("calibrated_max_budget") and row["max_budget"] != manifest["calibrated_max_budget"]:
            raise ValueError("Released ensemble was calibrated at B16; use a single member for B4/B8")
        eligible_action_ids(policy, row)
    if len({(r["prompt_id"], r["max_budget"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate prediction input")
    scores = [[] for _ in rows]
    seconds = [0.0] * len(rows)
    flops = [0.0] * len(rows)
    manifests = []
    model_runtime = []
    load_started = time.monotonic()
    for member in members:
        directory = bundle / member["path"]
        m = verify_bundle(directory)
        if manifests and (
            m["action_ids"] != manifests[0]["action_ids"]
            or m["contract"] != manifests[0]["contract"]
            or m.get("deployment_profile") != manifests[0].get("deployment_profile")
            or m.get("policy_action_ids") != manifests[0].get("policy_action_ids")
            or router_type(m) != router_type(manifests[0])
        ):
            raise ValueError("Ensemble members must share the action and input contract")
        manifests.append(m)
        generative = router_type(m) == "generative"
        model = load_model(m, base_override, device)
        model = PeftModel.from_pretrained(model, directory, is_trainable=False).to(device).eval()
        model.config.use_cache = False
        tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        model_runtime.append(
            {
                "member": member["path"],
                "model_class": type(model.get_base_model()).__name__,
                "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                "attention_implementation": getattr(model.config, "_attn_implementation", None),
                "padding_side": tokenizer.padding_side,
                "max_length": m["max_length"],
                "use_cache": False,
                "autocast": False,
            }
        )
        for i, row in enumerate(rows):
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            start = time.monotonic()
            text = text_for(m, row["prompt"], row["max_budget"])
            with torch.inference_mode():
                if generative:
                    member_scores, processed = generative_scores(
                        model, tokenizer, text, eligible_action_ids(m, row), m["max_length"], device
                    )
                else:
                    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=m["max_length"])
                    tokens = {k: v.to(device) for k, v in tokens.items() if k in ("input_ids", "attention_mask")}
                    values = model(**tokens).logits[0].float().cpu().tolist()
                    member_scores = dict(zip(m["action_ids"], values))
                    processed = int(tokens["attention_mask"].sum())
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            seconds[i] += time.monotonic() - start
            scores[i].append(member_scores)
            active = m.get("approx_active_parameters")
            if active is None:
                flops[i] = None
            elif flops[i] is not None:
                flops[i] += 2 * active * processed / 1e12
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    total_seconds = time.monotonic() - load_started
    result = []
    first = manifests[0]
    for i, row in enumerate(rows):
        merged = (
            ensemble_scores(scores[i], [x["weight"] for x in members])
            if "members" in manifest
            else scores[i][0]
        )
        eligible = eligible_action_ids(first, row)
        chosen = choose(merged, manifest.get("costs", first["costs"]), manifest.get("epsilon", 0.0), eligible)
        budget, strategy = (
            (action_shape(chosen)[0], chosen)
            if first["contract"] == "nine_action_v1"
            else (first["actions"][chosen]["budget"], first["actions"][chosen]["strategy"])
        )
        result.append(
            {
                "prompt_id": row["prompt_id"],
                "prompt_sha256": digest(row["prompt"]),
                "max_budget": row["max_budget"],
                "chosen_action": chosen,
                "chosen_strategy": strategy,
                "action_budget": budget,
                "predicted_scores": merged,
                "member_scores": {member["path"]: values for member, values in zip(members, scores[i])},
                "inference_seconds": seconds[i],
                "estimated_tflops": flops[i],
                "flops_scope": "dense 2*active_parameters*tokens over all processed tokens; excludes attention/state-update overhead",
                "bundle_manifest_sha256": hash_file(bundle / "manifest.json"),
                "eligible_actions": eligible,
                "request_action_filter_applied": row.get("allowed_actions") is not None,
                **({
                    "deployment_profile_id": first["deployment_profile"]["id"],
                    "deployment_profile_sha256": first.get("deployment_profile_sha256"),
                    "constraint_status": "predicted policy; empirical accuracy, throughput, latency and FLOPs constraints are not guaranteed",
                    "deployment_restrictions_changed": row.get("allowed_actions") is not None and set(eligible) != set(eligible_action_ids(first, {k: v for k, v in row.items() if k != "allowed_actions"})),
                } if first.get("deployment_profile") else {}),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(r) + "\n" for r in result))
    write_json(
        output.with_suffix(".metadata.json"),
        {
            "rows": len(result),
            "elapsed_including_model_load_sec": total_seconds,
            "bundle_manifest_sha256": hash_file(bundle / "manifest.json"),
            "device": device,
            "runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "transformers": version("transformers"),
                "peft": version("peft"),
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
                "batch_size": 1,
                "members": model_runtime,
            },
            "inference_seconds_scope": "tokenization + forward + synchronization; cold first forward included; model load separate",
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download the released router from the Hugging Face Hub.")
    download.add_argument("--output", type=Path, default=DEFAULT_BUNDLE)
    download.add_argument("--repo", default=ROUTER_REPO)
    download.add_argument("--revision", default=ROUTER_REVISION)
    verify = sub.add_parser("verify")
    verify.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    pred = sub.add_parser("predict")
    pred.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    pred.add_argument("--prompts", type=Path, required=True)
    pred.add_argument("--output", type=Path, required=True)
    pred.add_argument("--base")
    pred.add_argument("--device", default="cuda")
    export = sub.add_parser("export")
    export.add_argument("--rollouts", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--judge")
    export.add_argument("--val-fraction", type=float, default=0.2)
    export.add_argument("--seed", type=int, default=42)
    train = sub.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--base", default="unsloth/Qwen3.5-2B")
    train.add_argument("--revision", default="fffbc0d8711cf87df6d1f97938c5e50ef94aadc7")
    train.add_argument(
        "--router-type",
        choices=["classifier", "generative"],
        default="classifier",
        help="classifier: score head + ranking loss (released routers); generative: SFT to write the action ID",
    )
    train.add_argument("--init-adapter", type=Path)
    train.add_argument("--device", default="cuda")
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--rank", type=int, default=16)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-length", type=int, default=512)
    train.add_argument("--listwise-weight", type=float, default=0.85)
    train.add_argument("--tie-epsilon", type=float, default=0.01)
    args = parser.parse_args()
    if args.command == "download":
        path = download_bundle(args.output, args.repo, args.revision)
        print(json.dumps({"status": "ok", "bundle": str(path), "repo": args.repo, "revision": args.revision}))
    elif args.command == "verify":
        m = verify_bundle(args.bundle)
        print(json.dumps({"status": "ok", "schema": m["schema"]}))
    elif args.command == "predict":
        predict(args.bundle, args.prompts, args.output, args.device, args.base)
    elif args.command == "export":
        from allocation_trainer.router_data import export_rollouts

        export_rollouts(args)
    elif args.command == "train":
        from allocation_trainer.router_train import train_router

        train_router(args)


if __name__ == "__main__":
    main()
