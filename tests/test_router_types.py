"""Train and run both router types end to end on a tiny randomly initialized model."""

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft", "tokenizers"))


def tiny_tokenizer(texts):
    """Word-level tokenizer built offline from the test's own texts."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = sorted({w for text in texts for w, _ in pre_tokenizers.Whitespace().pre_tokenize_str(text)})
    vocab = {w: i for i, w in enumerate(["[UNK]", "[PAD]", "</s>", *words])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="</s>")


def tiny_base(path, texts):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tokenizer = tiny_tokenizer(texts)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
    )
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)


def rollouts(path):
    rows = []
    for i in range(6):
        for action, strategy, reward in (("fast", "parallel_sampling", 0.5), ("deep", "iterative_refinement", 1.0)):
            rows.append({
                "prompt_id": f"p{i}", "prompt": f"A red cube next to {i} blue spheres",
                "action": action, "strategy": strategy, "budget": 4,
                "reward": reward if i % 2 else 1.5 - reward, "protocol_id": "test",
            })
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@unittest.skipUnless(HAVE_TORCH, "needs torch, transformers, peft")
class RouterTypeTests(unittest.TestCase):
    def test_classifier_and_generative_train_and_predict(self):
        from allocation_trainer.router import predict, verify_bundle
        from allocation_trainer.router_data import export_rollouts
        from allocation_trainer.router_train import train_router

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rollouts(root / "rollouts.jsonl")
            prompts = [json.loads(line)["prompt"] for line in (root / "rollouts.jsonl").read_text().splitlines()]
            texts = prompts + ["A green cone", "fast deep", (
                "Choose one allowed test-time image generation action "
                "for the prompt and maximum image-call budget. Image prompt: Maximum visual-call "
                "budget: 4 Allowed actions: parallel_sampling iterative_refinement image calls Action:"
            )]
            tiny_base(root / "base", texts)
            export_rollouts(argparse.Namespace(
                rollouts=root / "rollouts.jsonl", output=root / "data", judge=None, val_fraction=0.34, seed=1,
            ))
            (root / "prompts.jsonl").write_text(json.dumps({"prompt": "A green cone", "max_budget": 4}) + "\n")
            for kind in ("classifier", "generative"):
                with self.subTest(router_type=kind):
                    out = root / kind
                    train_router(argparse.Namespace(
                        data=root / "data", output=out, base=str(root / "base"), revision=None, init_adapter=None,
                        device="cpu", epochs=1, learning_rate=1e-3, batch_size=2, rank=4, seed=0, max_length=128,
                        listwise_weight=0.85, tie_epsilon=0.01, router_type=kind,
                    ))
                    manifest = verify_bundle(out / "best_lora")
                    self.assertEqual(manifest["router_type"], kind)
                    self.assertGreater(manifest["approx_active_parameters"], 0)
                    (decision,) = predict(out / "best_lora", root / "prompts.jsonl", root / f"{kind}.jsonl", "cpu")
                    self.assertIn(decision["chosen_action"], ("fast", "deep"))
                    self.assertEqual(set(decision["predicted_scores"]), {"fast", "deep"})
                    self.assertGreater(decision["estimated_tflops"], 0)
                    if kind == "generative":
                        self.assertTrue(all(v <= 0 for v in decision["predicted_scores"].values()))


if __name__ == "__main__":
    unittest.main()
