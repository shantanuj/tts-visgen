"""Tiny CPU integration test: backbone mapping, fresh LoRA, continuation and prediction.

Creates a randomly initialized miniature Qwen3.5 fixture in a temporary directory;
never loads, trains or modifies the released router or calls a hosted model.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    from allocation_trainer.oracle import build_oracle_dataset
    from allocation_trainer.router import hash_file, predict, verify_bundle
    from allocation_trainer.router_data import export_rollouts
    from allocation_trainer.router_train import train_router

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="tts-router-smoke-") as temp:
        root = Path(temp)
        base = root / "base"
        base.mkdir()
        config = Qwen3_5Config(
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "layer_types": ["full_attention"],
                "max_position_embeddings": 512,
                "pad_token_id": 0,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "patch_size": 2,
                "spatial_merge_size": 1,
                "out_hidden_size": 32,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [],
            },
        )
        model = Qwen3_5ForConditionalGeneration(config)
        model.save_pretrained(base)
        del model
        raw = Tokenizer(
            WordLevel(
                {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "red": 4, "blue": 5, "cube": 6, "cat": 7},
                unk_token="[UNK]",
            )
        )
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]"
        )
        tokenizer.save_pretrained(base)
        rows = [
            {
                "prompt_id": str(i),
                "prompt": p,
                "split": s,
                "action": a,
                "reward": reward,
                "protocol_id": "tiny-fixture",
            }
            for i, p, s in [(0, "red cube", "train"), (1, "blue cube", "train"), (2, "red cat", "val")]
            for a, reward in [("b4_iterative", 0.8), ("b4_hybrid_p2d1", 0.9)]
        ]
        rollouts = root / "rollouts.jsonl"
        rollouts.write_text("".join(json.dumps(r) + "\n" for r in rows))
        export_rollouts(
            SimpleNamespace(rollouts=rollouts, output=root / "data", judge=None, val_fraction=0.2, seed=3)
        )
        args = SimpleNamespace(
            data=root / "data",
            output=root / "new",
            base=str(base),
            revision=None,
            init_adapter=None,
            device="cpu",
            epochs=1,
            learning_rate=0.001,
            batch_size=2,
            rank=2,
            seed=3,
            max_length=128,
            listwise_weight=0.85,
            tie_epsilon=0.01,
        )
        train_router(args)
        first = verify_bundle(root / "new/best_lora")
        args.init_adapter = root / "new/best_lora"
        args.output = root / "continued"
        train_router(args)
        second = verify_bundle(root / "continued/best_lora")
        assert second["parent_manifest_sha256"]
        assert first["files"]["adapter_model.safetensors"] != second["files"]["adapter_model.safetensors"]
        promptfile = root / "predict.jsonl"
        promptfile.write_text('{"prompt_id":"new","prompt":"blue cat","max_budget":4}\n')
        results = predict(root / "continued/best_lora", promptfile, root / "prediction.jsonl", device="cpu")
        assert len(results) == 1 and results[0]["action_budget"] == 4
        assert results[0]["member_scores"]["."] == results[0]["predicted_scores"]
        metadata = json.loads((root / "prediction.metadata.json").read_text())
        assert metadata["runtime"]["transformers"] and metadata["runtime"]["peft"]
        assert metadata["runtime"]["batch_size"] == 1
        assert metadata["runtime"]["members"][0]["parameter_dtypes"]
        observations = [
            {**r, "metrics": {
                "accuracy": r["reward"],
                "latency_sec": 2.0 if r["action"] == "b4_iterative" else 4.0,
            }} for r in rows
        ]
        observations += [
            {"prompt_id": "no-feasible", "prompt": "A green dog", "split": "val", "action": action,
             "protocol_id": "tiny-fixture", "metrics": {"accuracy": .2, "latency_sec": 3.0}}
            for action in ("b4_iterative", "b4_hybrid_p2d1")
        ]
        observations += [
            {"prompt_id": "unknown", "prompt": "A white horse", "split": "val", "action": action,
             "protocol_id": "tiny-fixture", "metrics": {"accuracy": .9}}
            for action in ("b4_iterative", "b4_hybrid_p2d1")
        ]
        profile = {"id": "fast-with-floor", "budgets": {"image_calls": 4},
                   "objective": {"metric": "throughput_per_hour", "direction": "max"},
                   "constraints": {"accuracy": {"min": 0.75}, "latency_sec": {"max": 5}}}
        oracle_manifest, exports, unlabeled = build_oracle_dataset(observations, profile)
        assert len(unlabeled) == 2
        assert all(r["oracle_action"] == "b4_iterative" for items in exports.values() for r in items)
        oracle_data = root / "oracle-data"
        oracle_data.mkdir()
        for split, items in exports.items():
            (oracle_data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
        oracle_manifest["files"] = {f"{split}.jsonl": hash_file(oracle_data / f"{split}.jsonl") for split in exports}
        (oracle_data / "unlabeled.jsonl").write_text("".join(json.dumps(r) + "\n" for r in unlabeled))
        oracle_manifest["files"]["unlabeled.jsonl"] = hash_file(oracle_data / "unlabeled.jsonl")
        (oracle_data / "manifest.json").write_text(json.dumps(oracle_manifest))
        args.data = oracle_data
        args.init_adapter = None
        args.output = root / "profile-new"
        train_router(args)
        args.init_adapter = root / "continued/best_lora"
        args.output = root / "profile-continued"
        train_router(args)
        bound = verify_bundle(args.output / "best_lora")
        assert bound["deployment_profile"] == oracle_manifest["deployment_profile"]
        assert bound["training"]["validation_objective"]["metric"] == "throughput_per_hour"
        assert "validation_mean_reward" not in bound["training"]
        assert bound["training"]["validation_rows"] == 3
        assert bound["training"]["validation_unlabeled_rows"] == 2
        assert bound["training"]["validation_uncovered_rows"] == 1
        assert bound["training"]["validation_constraint_violations"] == 1
        assert bound["training"]["validation_feasible_fraction"] == 1 / 3
        promptfile.write_text('{"prompt_id":"new","prompt":"blue cat","allowed_actions":["b4_iterative"]}\n')
        decisions = predict(args.output / "best_lora", promptfile, root / "bound-prediction.jsonl", device="cpu")
        assert decisions[0]["max_budget"] == 4
        assert decisions[0]["chosen_action"] == "b4_iterative"
        assert decisions[0]["deployment_profile_id"] == "fast-with-floor"
        assert decisions[0]["deployment_restrictions_changed"]
        assert "not guaranteed" in decisions[0]["constraint_status"]
        print("PASS: legacy and deployment-profile fresh training, fine-tuning, objective validation, reload and masked inference")


if __name__ == "__main__":
    main()
