# tts-visgen: test-time scaling strategies for visual generation

Code for *How Should We Scale Visual Generation at Test Time? Evaluating Depth, Breadth, and Hybrid Strategies*
(NeurIPS 2026, Evaluations and Datasets Track). [Paper](https://arxiv.org/abs/2612.11710) ·
[Project page](https://tts-eval-visgen.github.io)

![How should you spend your test-time compute budget for visual generation? Animated: a budget of 16 Qwen-Image calls spent by parallel sampling (done after 1 round), iterative refinement (16 rounds) and the P-SS-IR hybrid (8 rounds) on three real prompts. On the complex and medium prompts the best parallel sample is wrong while refinement and the hybrid fix it; on a simple prompt all three are correct.](docs/assets/budget.svg)

With this code you can:

- **Run test-time strategies** on one prompt or a batch: sampler-depth scaling, parallel sampling, iterative
  refinement, step-by-step construction, and six hybrids, each spending exactly the image-call budget you set.
- **Use open or closed models**: open-weight image generators on your own GPUs or GPT-Image and Nano Banana through
  their APIs, with any LLM/VLM (local or hosted) as planner, verifier and critic.
- **Compare strategies under several constraints**: image calls, latency, throughput and FLOPs, scored by one or
  more VLM judges, with an interactive Pareto report.
- **Use the adaptive router** from the paper, which picks a depth–breadth allocation per prompt, or **train your own**.

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/shantanuj/tts-visgen.git
cd tts-visgen
python -m venv .venv && source .venv/bin/activate
pip install -e .            # client, strategies, comparisons, reports (CPU only)
pip install -e '.[gemini]'  # Nano-Banana / Gemini models
pip install -e '.[serving]' # serve Qwen-Image or FLUX locally (GPU; separate environment recommended)
pip install -e '.[router]'  # run or train routers (PyTorch; install the CUDA build for your system first)
```

API keys are read from environment variables only and never stored in configuration files:

```bash
export OPENAI_API_KEY=...   # GPT-Image and OpenAI LLMs/VLMs
export GOOGLE_API_KEY=...   # Nano-Banana and Gemini LLMs/VLMs (GEMINI_API_KEY also works)
```

A model entry can name a different variable with `api_key_env`.

## Quickstart: one prompt

Choose the models, the strategies and the budget:

- `--image-preset`: the image model, which generates and edits ([Models](#models));
- `--component-config`: the LLM/VLM that writes the questions, plans, verifies and critiques, plus the final judge;
- `--strategies`: short names from [Strategies](#strategies) (P, IR, SS, P-IR, P-SS, SS-IR, P-SS-IR, SS-P, DoB);
  default P-SS-IR, the hybrid that performs best overall;
- `--budget`: the number of image calls each strategy spends.

### Open models, on your GPUs

Qwen-Image-2.1-Turbo generates and edits; Inkling 2 Mini writes the questions, plans, verifies and critiques.

```bash
CUDA_VISIBLE_DEVICES=0 tts-serve-image --model Qwen/Qwen-Image-2.1-Turbo --port 8008
CUDA_VISIBLE_DEVICES=1 vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini \
  --reasoning-parser inkling --max-model-len 32768 --limit-mm-per-prompt '{"image": 1}' --port 8010

tts-eval --prompt "Exactly two black cats sitting under a yellow umbrella" \
  --image-preset qwen-image-2.1-turbo --component-config examples/component-config.inkling.json \
  --strategies P,IR,P-SS-IR --budget 16
```

Here Inkling also gives the final score, so that score is not independent of the search. For a held-out score,
we recommend a stronger judge: add `--judges-config examples/judges.hosted.json` (GPT-6-Sol, with Gemini 4 as a
second judge), or `examples/judges.local.json` (Gemma 4 31B and Qwen3.6-27B) to keep everything open-weight.

#### Everything on one 48 GB GPU

Both servers fit on a single 48 GB GPU such as an RTX A6000. Start the image server first, with `--cpu-swap`: it keeps
Turbo's text encoder and transformer in pinned CPU memory and copies each to the GPU only while it runs (about 35 GB of
free CPU memory needed). Then give Inkling a fixed 5 GiB KV cache:

```bash
CUDA_VISIBLE_DEVICES=0 tts-serve-image --model Qwen/Qwen-Image-2.1-Turbo --port 8008 --cpu-swap
CUDA_VISIBLE_DEVICES=0 vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini \
  --reasoning-parser inkling --max-model-len 32768 --limit-mm-per-prompt '{"image": 1}' --port 8010 \
  --gpu-memory-utilization 0.55 --kv-cache-memory 5368709120
```

The `tts-eval` command stays the same. On one RTX A6000 it (three strategies, 16 image calls each) finished in
6.5 minutes at the default 512&times;512 (about 3.5 s per image) and in 11.6 minutes with `--size 1024x1024` (about 9 s
per generation and 10.5 s per edit); GPU memory peaked at 43.5 and 44.5 of 48 GiB.

### Closed models, through the OpenAI API

GPT-Image-2.6 (flare) generates and edits; GPT-6-Luna, at medium reasoning effort, writes the questions, plans,
verifies and critiques; GPT-6-Sol, a held-out judge not used in the search, gives the final score.

```bash
export OPENAI_API_KEY=...
tts-eval --prompt "Exactly two black cats sitting under a yellow umbrella" \
  --image-preset gpt-image-2.6-flare --component-config examples/component-config.luna.json \
  --strategies P,IR,P-SS-IR --budget 16
```

Each strategy writes its images, the verifier's answers, critic instructions, per-call timing and a
`strategy_summary.json`; the run's `summary.json` lists the selected image and judge scores per strategy. Outputs go
to `tt_eval_main/tt_eval_runs/<run name>/` (`--output-root` to change). Pass frozen questions with
`--questions-json`.

## Models

`--image-preset` picks the image model, which both generates and edits: `qwen-image-2.1` (default),
`qwen-image-2.1-turbo` and `flux-2-klein` on a local server (`tts-serve-image`), `gpt-image-2.6-flare` /
`gpt-image-2.6-sunburst` (OpenAI API) and `nano-banana-2` (Gemini API), plus the models from the paper's
experiments. The question writer, planner, in-loop verifier, critic and final judges can each be any LLM/VLM behind
an OpenAI-compatible server (e.g. vLLM) or a hosted API, set per role with flags or `--component-config`.

All presets, their default settings, server setup, roles, providers and example configs:
[docs/MODELS.md](docs/MODELS.md).

## Strategies

![A budget of 8 image calls spent five ways: sampler depth (one call with 8x the denoising steps), parallel sampling (8 samples, keep the best), step-by-step construction (plan 8 steps, add one per call), iterative refinement (critique and edit, keep the best) and the P-SS-IR hybrid (2 streams of build and refine).](docs/assets/strategies.svg)

Every strategy spends exactly `--budget` image calls (generations + edits); LLM/VLM calls come on top. Short names:
`P` (parallel sampling), `IR` (iterative refinement), `SS` (step-by-step construction), the hybrids `P-IR`, `P-SS`,
`SS-IR`, `P-SS-IR` (default), `SS-P` and `DoB`, and `sampler_depth`. Options such as `--streams`, `--refinements`,
`--tie-break confidence` and `--streams-per-plan` are described with every strategy's call graph in
[docs/STRATEGIES.md](docs/STRATEGIES.md).

## Batches of prompts and comparisons

`tts-compare` runs every combination of prompts × strategies × budgets × seeds from a JSON config and builds an
offline HTML report:

```bash
tts-compare plan --config examples/comparison.json --prompts examples/prompts.jsonl --output plan.json  # no model calls
tts-compare run  --config examples/comparison.json --prompts examples/prompts.jsonl --output outputs/comparison
# open outputs/comparison/comparison.html
```

Prompt files are JSONL rows with `prompt_id`, `prompt` and `questions`. To generate the questions once for your own
prompts: `tts-compare prepare --prompts my.jsonl --output my_with_questions.jsonl --question-model-config examples/question-model.json`.
The benchmarks used in our paper, ConceptMix and T2I-CompBench, are available at
<https://github.com/princetonvisualai/conceptmix> and <https://github.com/Karine-Huang/T2I-CompBench>.

The report shows accuracy (mean question accuracy and full-solve rate, per judge) against latency, throughput, image
calls or FLOPs, and example outputs: each strategy's selected image with the judge's answer to every question. You
can filter by strategy, budget and judge, set limits on each cost axis, and export CSV or SVG.
Runs resume where they stopped, and `--retry-failed` re-runs failed judges on the frozen images. See
[docs/COMPARISON.md](docs/COMPARISON.md).

To count FLOPs, pass a cost profile in `runner_args`. [examples/cost-profile.qwen-image.json](examples/cost-profile.qwen-image.json)
and [examples/cost-profile.flux.json](examples/cost-profile.flux.json) contain the paper's per-step image-generator
FLOPs (transformer FLOPs at 512×512, one forward per denoising step; text encoder, VAE and CFG duplication
excluded).

## Adaptive router

The released router chooses, for each prompt, one of nine allocations within a maximum budget of 16 image calls:
iterative refinement or a hybrid of 2, 4 or 8 streams, spending 4, 8 or 16 calls. Weights are on the Hugging Face
Hub:

```bash
pip install -e '.[router]'
tts-router download     # into pretrained/nine_action_ensemble, hashes verified
tts-router predict --prompts examples/prompts.jsonl --output outputs/router_decisions.jsonl --device cuda
```

Add `"router"` to a comparison's strategies with `"router_decisions": "outputs/router_decisions.jsonl"` to run
each prompt's chosen allocation next to fixed strategies.

To train a router for your own generator, prompts or objective, `tts-router-workflow` collects rollouts of a set of
allocations, labels each prompt with its best allocation under your constraints, and trains a Qwen3.5-2B LoRA
router, either a classifier (as released) or a generative router that writes the allocation name. From
exported rollouts, either type trains with one command:

```bash
tts-router train --data outputs/router-data --output outputs/router-classifier --router-type classifier --device cuda
tts-router train --data outputs/router-data --output outputs/router-generative --router-type generative --device cuda
```

Both save the same bundle format and work with `tts-router predict` and comparisons. See
[docs/ROUTERS.md](docs/ROUTERS.md).

## Citation

```bibtex
@inproceedings{jaiswal2026how,
  title={How Should We Scale Visual Generation at Test Time? Evaluating Depth, Breadth, and Hybrid Strategies},
  author={Jaiswal, Shantanu and Prabhudesai, Mihir and Bhardwaj, Nikash and Qin, Zheyang and Zadeh, Amir and Li, Chuan and Fragkiadaki, Katerina and Pathak, Deepak},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  eprint={2612.11710},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.11710}
}
```

## License

MIT; see [LICENSE](LICENSE). Model weights you download (for example Qwen-Image, FLUX, Inkling 2 Mini, Gemma 4 and
the Qwen3.5 router backbone) are under their own licenses, and hosted APIs under their providers' terms.
