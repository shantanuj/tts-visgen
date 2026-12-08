# Routers

A router reads a prompt and a maximum image-call budget and picks one **action**: a strategy with a fixed budget,
such as "4 parallel chains of 1 generation + 3 edits". Only that action is executed. This saves compute on prompts
that do not need the full budget or a deep refinement chain.

Install the router extra (PyTorch, Transformers, PEFT): `pip install -e '.[router]'`. Routers are LoRA adapters on
`unsloth/Qwen3.5-2B` (revision `fffbc0d8711cf87df6d1f97938c5e50ef94aadc7`), which is downloaded on first use.

## Released router

The paper's router is a two-seed ensemble of Qwen3.5-2B classifiers over nine actions:

| Action | Image calls | Chains × images per chain |
| --- | --- | --- |
| `b4_iterative`, `b8_iterative`, `b16_iterative` | 4, 8, 16 | 1 × B |
| `b4_hybrid_p2d1` | 4 | 2 × 2 |
| `b8_hybrid_p2d3`, `b8_hybrid_p4d1` | 8 | 2 × 4, 4 × 2 |
| `b16_hybrid_p2d7`, `b16_hybrid_p4d3`, `b16_hybrid_p8d1` | 16 | 2 × 8, 4 × 4, 8 × 2 |

Each member scores all actions within the budget. The ensemble averages the members' rank-normalized scores
(weights 0.3 / 0.7) and executes the cheapest action within ε = 0.1625 of the best score. It was trained on
Qwen-Image-2512 / Qwen-Image-Edit-2511 rollouts of ConceptMix and T2I-CompBench prompts. Training details are in the
paper's appendix and the [model card](https://huggingface.co/shanj2024/tts-visgen-router).

```bash
tts-router download                      # pretrained/nine_action_ensemble, pinned revision, hashes verified
tts-router verify                        # re-check the files' hashes
tts-router predict --prompts prompts.jsonl --output decisions.jsonl --device cuda
```

Input rows need `prompt`; `prompt_id` and `max_budget` (default 16) are optional. Each output row has the chosen
action, its strategy and budget, the ensemble and per-member scores, inference time and an estimate of the router's
FLOPs. Pass the file to a comparison as `router_decisions` ([COMPARISON.md](COMPARISON.md#router)).

- **Budget.** ε was chosen at a maximum budget of 16, so the ensemble only accepts `max_budget` 16. For 4 or 8, use
  one member (`--bundle pretrained/nine_action_ensemble/seed7412`), which picks its highest-scoring action within
  the budget.
- **Precision.** Run the router in bf16 on a GPU, as in the paper. Several actions often have close scores, and ε is
  about one rank step, so different hardware or precision can change the chosen
  action for prompts with near-ties. In fp32 on CPU, for example, the chosen action changes on a large share of
  prompts.
- **Scope.** The router is trained for Qwen-Image. For another generator, prompt distribution or objective, train
  your own.

## Train your own router

`tts-router-workflow` runs the whole pipeline from a JSON config: collect rollouts of every action on your prompts,
label each prompt with its best action under your deployment objective and constraints, train, and evaluate.

```bash
tts-router-workflow plan    --config examples/router-custom.json --output outputs/collection  # cells and image calls, no model calls
tts-router-workflow collect --config examples/router-custom.json --output outputs/collection
tts-router-workflow export  --config examples/router-custom.json \
  --rollouts outputs/collection/comparison/comparison.json --output outputs/router-data
tts-router-workflow train   --config examples/router-custom.json --data outputs/router-data \
  --output outputs/my-router --device cuda
tts-router predict --bundle outputs/my-router/best_lora \
  --prompts outputs/router-data/test-prompts.jsonl --output outputs/test-decisions.jsonl --device cuda
tts-router-workflow evaluate --data outputs/router-data --predictions outputs/test-decisions.jsonl \
  --split test --output outputs/test-evaluation.json
```

### Config

```json
{
  "schema": "tts-router-workflow/v1",
  "source": {"kind": "prompts", "path": "my-prompts.jsonl", "question_model_config": "question-model.json"},
  "actions": {
    "sample4": {"strategy": "parallel", "budget": 4},
    "refine4": {"strategy": "iterative_refinement", "budget": 4},
    "hybrid4": {"strategy": "parallel(iterative_refinement)", "budget": 4}
  },
  "deployment": {
    "id": "throughput-with-quality-floor",
    "objective": {"metric": "throughput_per_hour", "direction": "max"},
    "budgets": {"image_calls": 4},
    "constraints": {"accuracy": {"min": 0.8}, "latency_sec": {"max": 120}}
  },
  "judge": "gemma4",
  "collection": {"seeds": [42, 43, 44],
                 "runner_args": ["--image-preset", "qwen-2512", "--judges-config", "judges.local.json"]},
  "split": {"val_fraction": 0.2, "test_fraction": 0.2, "seed": 42},
  "training": {"router_type": "classifier", "epochs": 3, "batch_size": 4, "learning_rate": 0.0001}
}
```

Paths in `source` and `runner_args` are relative to the config file.

- **`source`.** A prompt JSONL (`prompt_id`, `prompt`, optional `questions`, `group_id`, `split`). Prompts without
  questions get them from `question_model_config` once, before collection. Groups are split into
  train/validation/test before any outcome is collected; keep paraphrases in one group.
- **`actions`.** Any strategies from [STRATEGIES.md](STRATEGIES.md) at fixed budgets. Collection runs every action
  with every seed on every prompt.
- **`deployment`.** What the label optimizes:
  - `objective.metric` is `accuracy`, `full_solve_rate`, `throughput_per_hour`, `latency_sec`, `image_calls` or
    `estimated_tflops`, with `direction` `max` or `min`.
  - `budgets` caps `image_calls`, `latency_sec` and `estimated_tflops`.
  - `constraints` set `min`/`max` bounds per metric.
- **`judge`.** The final judge whose scores define accuracy.

### Labels

For each prompt, the label is the action with the best objective among those meeting the budgets and constraints.
Metrics are averaged over seeds, and ties go to fewer image calls. Constraints apply per prompt: an accuracy floor of
0.8 means that prompt's mean score under the action must reach 0.8. Prompts with no feasible action, missing
judgments or missing costs go to `unlabeled.jsonl` with the reason. They are never labeled with an invented action,
and validation still counts them. FLOP constraints need a cost profile in `runner_args`.

Export writes `train.jsonl`, `val.jsonl`, `test.jsonl`, `unlabeled.jsonl`, `summary.json` and
`train/val/test-prompts.jsonl` (every prompt of each split, for prediction).

### Router types

`training.router_type` (or `tts-router train --router-type`) selects the model:

- **`classifier`** (default; the released router): a classification head with one score per action, trained with
  cross-entropy on the label plus a pairwise ranking loss between actions (`listwise_weight`, default 0.85).
- **`generative`**: the language model writes the action name after the routing prompt and is trained by supervised
  fine-tuning on the label. Without a deployment profile, every action within `tie_epsilon` of the best reward is a
  training target. At prediction, each allowed action is scored by the log-likelihood of writing it.

Both save the same bundle format (`best_lora/` with `manifest.json`), use the same decision rule, and work with
`tts-router predict` and comparisons. The best epoch is chosen on all validation prompts, including unlabeled ones,
by coverage, constraint violations and then the objective. Test prompts are never used for selection.

Other `training` settings: `base`, `revision`, `device`, `epochs`, `learning_rate`, `batch_size`, `rank`, `seed`,
`max_length`, `listwise_weight`, `tie_epsilon`. A router trains a new LoRA adapter on the pretrained backbone (plus a
new head for classifiers); it does not train the backbone.

### Continuing an adapter

`--init-adapter <bundle>` continues training an existing adapter with a fresh optimizer. The action list and order,
router type, backbone, revision and input format must match. A released member such as
`pretrained/nine_action_ensemble/seed7402` can only continue on data with all nine actions. A continued adapter is
a new router: the released ensemble's ε does not carry over. Re-calibrate on validation prompts.

## Data from existing rollouts

To train from rollouts you already have, without a deployment profile, use the lower-level commands:

```bash
tts-router export --rollouts rollouts.jsonl --output outputs/router-data
# or from a comparison: --rollouts outputs/comparison/comparison.json --judge <judge name>
tts-router train --data outputs/router-data --output outputs/my-router --router-type classifier --device cuda
```

Rollout rows look like:

```json
{"prompt_id": "p1", "group_id": "p1", "prompt": "A red cube next to a blue sphere", "action": "hybrid4",
 "strategy": "parallel(iterative_refinement)", "budget": 4, "reward": 0.75, "protocol_id": "qwen2512-gemma4-v1"}
```

`reward` is a final-judge score in [0, 1]. Repeated rollouts of one action are averaged, and actions not observed for
a prompt are masked rather than scored as zero. All rows must share one `protocol_id`, meaning one generator, judge,
question set and cost convention. Splits are by group, and `test` rows are never used for training. Ties within
`--tie-epsilon` go to the action with fewer image calls. When the nine released action IDs are all present, the data
keeps their exact order and routing prompt, so a released member can continue on it.
