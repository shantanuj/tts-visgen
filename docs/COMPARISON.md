# Comparing strategies

`tts-compare` runs a grid of **cells**, where a cell is one prompt, seed, strategy and budget. It then reports accuracy
against cost for every strategy and budget.

```bash
tts-compare plan   --config examples/comparison.json --prompts examples/prompts.jsonl --output plan.json
tts-compare run    --config examples/comparison.json --prompts examples/prompts.jsonl --output outputs/comparison
tts-compare report --output outputs/comparison      # rebuild comparison.json / .html without model calls
```

`plan` reads the config and prompts and makes no model calls. It lists the cells, total image calls, and any
skipped cells with the reason (e.g. a hybrid that cannot spend a budget exactly). `run` executes the cells one after
another and saves images, timing, verifier answers and judge answers per cell. Re-running the same command resumes;
`--retry-failed` re-runs failed final judges on the frozen images and re-runs failed generations. `--max-sweep-seconds`
stops starting new cells after that long; the cell in progress finishes.

Run commands from the repository root; paths in configs and `runner_args` resolve from where you invoke the
command. An output directory is bound to its plan, so use a new directory when you change prompts, strategies,
budgets, seeds or models.

## Prompts

JSONL rows with `prompt_id`, `prompt` and a nonempty `questions` list (yes/no questions every correct image should
satisfy). The same questions are used for in-loop verification and final judging. To generate them once:

```bash
tts-compare prepare --prompts my_prompts.jsonl --output my_prompts_with_questions.jsonl \
  --question-model-config examples/question-model.json
```

Check the generated questions before a benchmark. Optional `split` and `group_id` fields are carried into router
training data (keep paraphrases of one prompt in one group).

## Config

```json
{
  "label": "Qwen-Image strategy comparison",
  "strategies": ["P", "IR", "P-IR", "P-SS-IR"],
  "budgets": [4, 8, 16],
  "seeds": [42, 43],
  "runner_args": ["--image-preset", "qwen-2512", "--component-config", "examples/component-config.json",
                  "--judges-config", "examples/judges.local.json",
                  "--cost-profile", "examples/cost-profile.qwen-image.json", "--quiet"],
  "limits": {"image_calls": 16}
}
```

| Key | Meaning |
| --- | --- |
| `strategies` | Strategy names as in [STRATEGIES.md](STRATEGIES.md); also `sampler_depth` and `router` |
| `budgets` | Image-call budgets; each strategy runs at each budget it can spend exactly |
| `sampler_depth_steps` | Denoising depths for `sampler_depth` (default `[100]`); each depth is one cell with one image call |
| `seeds` | Base seeds; every strategy sees the same prompt/seed pairs |
| `runner_args` | Arguments passed to every cell (models, judges, cost profile, `--streams`, `--step-prompt`, …); `--budget` is set by the grid |
| `limits` | Optional caps per selected output: `image_calls`, `latency_sec`, `estimated_tflops` |
| `calibration_report` | A previous `comparison.json` used to decide which cells fit latency/FLOP limits |
| `router_decisions` | Router predictions for the `router` strategy (see below) |

Image-call limits are exact. Latency and FLOP limits are predictions from a pilot run: run a small comparison
without them, then point `calibration_report` at its `comparison.json`. The planner keeps the strategy/budget cells
whose observed p95 latency and mean FLOPs fit the limits. This does not guarantee every new prompt meets the cap,
and cells without calibration are skipped with a reason.

## Metrics

- **Accuracy**: mean question accuracy (share of satisfied questions per prompt) and full-solve rate (all questions
  satisfied), reported separately for each judge. For each judge, accuracy is computed on the prompt/seed pairs that
  succeeded for every strategy and budget, so a strategy with failures is not scored on an easier subset. Planned,
  attempted and matched counts are reported.
- **Latency**: wall time of the strategy, including in-loop LLM/VLM calls. End-to-end latency adds question generation
  and final judging.
- **Throughput**: outputs per hour of a single serial worker (3600 / latency); not the throughput of a saturated
  server.
- **Image calls**: exactly the budget, or 1 for `sampler_depth`.
- **FLOPs**: from the cost profile passed with `--cost-profile` (below).

The report (`comparison.html`) works offline. It plots accuracy against the cost axis you choose, marks the Pareto
frontier, and lets you filter strategies, budgets and judges, set limits per axis, and export the visible table as
CSV or the chart as SVG. Below the chart, example outputs show the image each strategy selected for a prompt and the
judge's answer to every question, for the eight prompts where strategies differ most. Thumbnails are embedded, so the
file stays self-contained.

## Judges

`--judges-config` names a panel of final judges and a `primary` judge; every judge scores the same selected image
and questions. Errors, refusals and truncated answers are recorded as failures, never as "no" answers. To judge saved
outputs again with other models, without generating images:

```bash
tts-judge --summary outputs/my-run/summary.json --judges-config examples/judges.hosted.json \
  --output-dir outputs/my-run/rejudged
```

## FLOPs and cost profiles

A cost profile lists per-call or per-step TFLOPs per role, bound to an exact model ID and image size:

- [cost-profile.qwen-image.json](../examples/cost-profile.qwen-image.json) and
  [cost-profile.flux.json](../examples/cost-profile.flux.json) hold the paper's image-generator FLOPs per denoising
  step at 512×512 (Qwen-Image-2512 / Qwen-Image-Edit-2511: 22.64 / 39.65 TFLOPs; FLUX.1-dev / FLUX.1-Kontext-dev:
  21.50 / 37.66 TFLOPs). At 50 steps these give the per-call costs in the paper. They count transformer FLOPs with one
  forward per step; text encoding, VAE and CFG duplication are excluded.
- [cost-profile.qwen-image-2.1.json](../examples/cost-profile.qwen-image-2.1.json),
  [cost-profile.qwen-image-2.1-turbo.json](../examples/cost-profile.qwen-image-2.1-turbo.json) and
  [cost-profile.flux-2-klein.json](../examples/cost-profile.flux-2-klein.json) cover the newer presets with the same
  counting. Qwen-Image-2.1 (and its Turbo model) computes the text and input-image context in the first step and
  reuses it afterwards, so its profile gives a first-step cost and a cost per later step: 22.44 + 15.15 TFLOPs per
  later step for generation and 34.16 + 15.57 for editing, i.e. 613.4 / 641.3 TFLOPs per call at 40 steps.
  FLUX.2-klein-4B costs 10.17 / 17.74 TFLOPs per step.
- All profiles assume 512 text-encoder tokens and an edit input image at the output size, which is how the image
  server encodes edits.
- `count_roles` limits the total to the listed roles. The shipped profiles count only `t2i` and `i2i`, like the
  paper's compute axis.
- Without `count_roles`, every call needs a cost, or the total stays unknown: missing costs are never treated as
  zero. [cost-profile.template.json](../examples/cost-profile.template.json) lists the roles you can cost, including
  the LLM/VLM roles.

A per-step cost applies to any number of steps (with an optional `tflops_first_step` when the first step costs
more); a per-call cost for an image model must state the `steps` it was measured at. A cost for a different model ID or size does not apply. Hosted image APIs have no step control, so
report their API cost instead.

## Sampler depth

```json
{"strategies": ["sampler_depth", "parallel", "iterative_refinement"], "budgets": [4, 16],
 "sampler_depth_steps": [50, 100, 200], "seeds": [42], "runner_args": ["--image-preset", "qwen-2512"]}
```

Each depth runs once per prompt and seed as one image call; it is not repeated for every budget. Sampler depth needs
Qwen-Image or FLUX; hosted image APIs are rejected.

## Router

Predict once on the comparison prompts, then add `router` to the strategies:

```bash
tts-router predict --prompts examples/prompts.jsonl --output outputs/router_decisions.jsonl --device cuda
```

```json
{"strategies": ["P-IR", "router"], "budgets": [16],
 "router_decisions": "outputs/router_decisions.jsonl", "runner_args": ["--image-preset", "qwen-2512"]}
```

The planner checks that the decisions match the prompts and budgets. It then runs each prompt's chosen allocation,
reported as strategy `router`, next to the fixed strategies on the same prompts and seeds. Router inference time and
FLOPs are added to its latency and FLOPs, except under a cost profile with `count_roles`, where its FLOPs are
reported separately in the decision file. Use prompts the router was not trained on.
