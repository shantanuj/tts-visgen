# Models

## Image generators

| Preset (`--image-preset`) | Text-to-image | Image editing | Runs on |
| --- | --- | --- | --- |
| `qwen-image-2.1` (default) | `Qwen/Qwen-Image-2.1` | same model | local server |
| `qwen-image-2.1-turbo` | `Qwen/Qwen-Image-2.1-Turbo` (8 steps) | same model | local server |
| `flux-2-klein` | `black-forest-labs/FLUX.2-klein-4B` (4 steps) | same model | local server |
| `gpt-image-2.6-flare` | `gpt-image-2.6-flare` | same model | OpenAI API |
| `gpt-image-2.6-sunburst` | `gpt-image-2.6-sunburst` | same model | OpenAI API |
| `nano-banana-2` | `gemini-3.1-flash-image` | same model | Gemini API |
| `qwen-2512` (paper) | `Qwen/Qwen-Image-2512` | `Qwen/Qwen-Image-Edit-2511` | local server |
| `qwen-original` | `Qwen/Qwen-Image` | `Qwen/Qwen-Image-Edit` | local server |
| `flux-dev` (paper) | `black-forest-labs/FLUX.1-dev` | `black-forest-labs/FLUX.1-Kontext-dev` | local server |
| `gpt-image` (paper) | `gpt-image-1.5` | `gpt-image-1.5` | OpenAI API |
| `gemini-image` (paper) | `gemini-2.5-flash-image` | `gemini-2.5-flash-image` | Gemini API |

For the open-weight models, start a local server. Qwen-Image-2.1 and FLUX.2-klein generate and edit with one model,
so one server handles both; the paper's presets use separate generation and editing models, one server each.
`--device-map balanced` (default) spreads a model over the visible GPUs. `--cpu-swap` instead keeps the large
components in pinned CPU memory and moves each to the GPU only while it runs, so the image server can share one 48 GB
GPU with the VLM server (see "Everything on one 48 GB GPU" in the README).

```bash
CUDA_VISIBLE_DEVICES=0 tts-serve-image --model Qwen/Qwen-Image-2.1 --port 8008

# paper setup (--image-preset qwen-2512)
CUDA_VISIBLE_DEVICES=0 tts-serve-image --model Qwen/Qwen-Image-2512 --port 8008
CUDA_VISIBLE_DEVICES=1 tts-serve-image --model Qwen/Qwen-Image-Edit-2511 --port 8009
```

### Where requests go

The client sends generation to `--t2i-base-url` (default `http://127.0.0.1:8008`) and editing to `--i2i-base-url`
(default `http://127.0.0.1:8009`, or the generation server for single-model presets such as Qwen-Image-2.1,
Qwen-Image-2.1-Turbo and FLUX.2-klein).

`tts-serve-image` speaks OpenAI-style `/v1/images/generations` and `/v1/images/edits` and returns images as base64,
so client and server need no shared filesystem.

### Default settings per preset

| Preset | Denoising steps | Guidance |
| --- | --- | --- |
| `qwen-image-2.1` | 40 | no true CFG |
| `qwen-image-2.1-turbo` | 8 (built-in schedule) | no true CFG |
| `flux-2-klein` | 4 | no true CFG |
| `qwen-2512` (paper) | 50 | true CFG scale 5.0 |
| `flux-dev` (paper) | 50 | FLUX distilled guidance 3.5 for generation, 2.5 for Kontext edits; no true CFG (both models are guidance-distilled) |

Hosted presets (GPT-Image, Nano Banana, Gemini) have no step or guidance controls; GPT-Image takes `--size`, while
Nano Banana and Gemini choose their own output size.

### Overriding them

- `--generation-steps`, `--edit-steps`: denoising steps for generation and editing.
- `--true-cfg-scale`: true classifier-free guidance scale.
- `--t2i-guidance-scale`, `--i2i-guidance-scale`: distilled guidance for generation and editing.
- `--size`: image size (default 512×512).
- `--t2i-model`, `--i2i-model`, `--image-model`, `--image-edit-model`: swap a preset's models.

## LLM/VLM roles

| Role | Model | Used for | Flags / config key |
| --- | --- | --- | --- |
| `question` | LLM | turns a prompt into yes/no questions (skipped when questions are supplied) | `--question-*` |
| `planner` | LLM | step plans for step-by-step construction | `--planner-*` |
| `tt_verifier` | VLM | in-loop verifier: answers the questions for each image; the score selects images | `--tt-verifier-*` |
| `feedback` | VLM | critic: writes the edit instruction for refinement | `--feedback-*` |
| final judges | VLM | score the selected image independently of the search | `--judges-config` |

Providers: `local_openai` (any OpenAI-compatible server, e.g. vLLM serving Qwen3.6 or Gemma 4), `openai`
(Chat Completions), `openai_responses` (Responses API) and `gemini`. Set models per role with flags or a
`--component-config` JSON file:

- [examples/component-config.inkling.json](../examples/component-config.inkling.json): Inkling 2 Mini on a local vLLM
  server for every role (the open-weight setup of the quickstart).
- [examples/component-config.luna.json](../examples/component-config.luna.json): GPT-6-Luna (medium reasoning effort) for
  every search role and GPT-6-Sol as the final judge.
- [examples/component-config.json](../examples/component-config.json): an open VLM (Qwen3.6-35B-A3B) on a local
  vLLM server.
- [examples/component-config.hosted.json](../examples/component-config.hosted.json): GPT-6-Sol as verifier, critic,
  planner and question writer.
- [examples/component-config.paper.json](../examples/component-config.paper.json): the paper's main setup, GPT-4o as
  verifier, critic and planner and gpt-4o-mini for questions.
- [examples/judges.local.json](../examples/judges.local.json) (Gemma 4 31B and Qwen3.6-27B) and
  [examples/judges.hosted.json](../examples/judges.hosted.json) (GPT-6-Sol and Gemini 4): panels of final judges.
