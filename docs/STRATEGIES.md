# Strategies

All image-call strategies spend **exactly** the budget `B` (`--budget`): `B` image-generation calls, counting
text-to-image generations and image edits alike. A strategy never stops early because the verifier is satisfied, so
strategies at the same budget make the same number of image calls. Planner, verifier and critic calls are LLM/VLM calls
on top of `B`; the run's telemetry records them.

- **Selection.** Verified strategies score every image they produce with the in-loop verifier and return the
  best-scoring one over all `B` images (the earliest on ties; with `--tie-break confidence`, the tied image the
  verifier is most confident about). `step_by_step_noverifier` returns its last image.
- **Final judges** score the selected image after the search and never influence which image is selected. We
  recommend using held-out final judges, i.e. models not used in the search (`--judges-config`). They use the
  in-loop verifier's question list unless a separate, held-out list is given with `--final-questions-json`.
- **Critic actions.** The critic writes an edit instruction. If it answers `STOP` or `FRESH_START`, its instruction
  is still applied as an in-place edit, so the budget is spent exactly.
- **Seeds.** Image `k` of stream or candidate `s` uses seed `--seed + 40000·s + k`.

## Overview and options

![A budget of 8 image calls spent five ways: sampler depth (one call with 8x the denoising steps), parallel sampling (8 samples, keep the best), step-by-step construction (plan 8 steps, add one per call), iterative refinement (critique and edit, keep the best) and the P-SS-IR hybrid (2 streams of build and refine).](assets/strategies.svg)

| Name | Long form | What it does at budget B |
| --- | --- | --- |
| `P` | `parallel` | B independent samples |
| `IR` | `iterative_refinement` | one sample, then B−1 critic-guided edits |
| `SS` | `step_by_step` | a B-step plan: one generation, then B−1 edits, one per step |
| `P-IR` | `parallel(iterative_refinement)` | `--streams` independent IR chains |
| `P-SS` | `parallel(step_by_step)` | `--streams` independent SS chains sharing one plan (see `--streams-per-plan`) |
| `SS-IR` | `step_by_step(iterative_refinement)` | each construction step followed by `--refinements` edits |
| `P-SS-IR` | `parallel(step_by_step(iterative_refinement))` | `--streams` independent SS-IR chains |
| `SS-P` | `step_by_step(parallel)` | each construction step tried `--candidates` times; the best continues |
| `DoB` | `iterative_refinement(parallel)` | `--candidates` roots, then `--candidates` edits per round; the best continues |
| `sampler_depth` | | one generation with more denoising steps (`--sampler-depth-steps`) |

Defaults (`--streams 2`, `--candidates 2`, refinements 1 per step for chains of 4 images and 3 for longer chains)
give the paper's schedules. A configuration that cannot spend the budget exactly is rejected before any model call.
`--step-prompt full` (default) gives each construction step the full prompt plus the step instruction;
`--step-prompt step` gives the step instruction only. The sections below give every call graph, including the
paper's ablations such as SS without the verifier.

Two options, both off by default:

- `--tie-break confidence`: when several images share the best verifier score, keep the one the test-time verifier
  is most confident about: for each question it answers in one word with no reasoning, and the log-probabilities of
  "yes" are summed (sums within 1e-6 count as equal, and the earliest image wins). This needs a vLLM-served verifier
  that returns token log-probabilities; `confidence_template_kwargs` in the verifier's options sets its
  chat-template variables for these requests (for Inkling, `{"reasoning_effort": "none"}`, as in
  `examples/component-config.inkling.json`). The extra calls are recorded in the strategy summary.
- `--streams-per-plan N` (P-SS and P-SS-IR): every N streams share a plan, so more streams also try more plans,
  for example `--budget 32 --streams 4 --streams-per-plan 2`. Plans differ only if the planner samples
  (temperature above 0).

## Base strategies

| Strategy | Short | Image calls at budget B | Verifier | Critic | Planner |
| --- | --- | --- | --- | --- | --- |
| `parallel` | P | B generations | B | 0 | 0 |
| `iterative_refinement` | IR | 1 generation + B−1 edits | B | B−1 | 0 |
| `step_by_step` | SS | 1 generation + B−1 edits, one per plan step | B | 0 | 1 |
| `step_by_step_noverifier` | | as SS | 0 | 0 | 1 |
| `sampler_depth` | | 1 generation with `--sampler-depth-steps` denoising steps | 1 | 0 | 0 |

**Step-by-step construction.** The planner splits the prompt into `B` steps. The first step is generated, and each
later step is applied as an edit of the previous image. `--step-prompt full` (default, as in the paper) gives the
generator or editor the full prompt together with the step instruction, so the first image already contains the
main objects of the scene; `--step-prompt step` gives only the step instruction.

**Sampler depth** spends compute inside one generation instead of across calls. It needs a backend with step
controls (Qwen-Image or FLUX), and in comparisons it runs once per depth listed in `sampler_depth_steps`.

## Hybrids

Hybrid names read **`outer(inner)`**: the outer operation drives the loop, and the inner one runs inside it.

| Strategy | Short | Schedule at budget B |
| --- | --- | --- |
| `parallel(iterative_refinement)` | P-IR | `--streams` chains, each 1 generation + (B/streams − 1) edits |
| `parallel(step_by_step)` | P-SS | `--streams` construction chains of B/streams steps, sharing one plan (one per `--streams-per-plan` streams if set) |
| `step_by_step(iterative_refinement)` | SS-IR | B/(1+R) construction steps, each followed by R critic-guided edits |
| `parallel(step_by_step(iterative_refinement))` | P-SS-IR | `--streams` SS-IR chains of B/streams images, sharing one plan (one per `--streams-per-plan` streams if set) |
| `step_by_step(parallel)` | SS-P | B/K planned steps; each step makes K candidates from the current image and keeps the best |
| `iterative_refinement(parallel)` | DoB (IR-P) | K roots; then per round one critic call and K candidate edits of the current best; the best continues |

`R` is `--refinements` (default: 3 for chains of 8 or more images that are divisible by 4, otherwise 1 for even
chains, which gives the paper's schedules), and `K` is `--candidates` (default 2). `--streams` defaults to 2. A setting that cannot spend `B` exactly, for
example 3 streams at `B = 16`, is rejected before any model call; comparisons list such cells as skipped.

With the defaults, the hybrids make these calls (as in the paper's comparison of hybrid designs):

| Hybrid | Roots (T2I) at B4 / B16 | Critic calls at B4 / B16 | Planner calls |
| --- | --- | --- | --- |
| P-IR | 2 / 2 | 2 / 14 | 0 |
| P-SS | 2 / 2 | 0 / 0 | 1 |
| SS-IR | 1 / 1 | 2 / 12 | 1 |
| P-SS-IR | 2 / 2 | 2 / 12 | 1 |
| SS-P | 2 / 2 | 0 / 0 | 1 |
| DoB | 2 / 2 | 1 / 7 | 0 |

Every other image call is an edit, and the verifier scores all `B` images.

### Outer versus inner

With parallel **outside** refinement (P-IR), chains stay independent, each with its own parent and critique. With
parallel **inside** refinement (DoB), candidates compete every round, and only the winner becomes the next parent.

```mermaid
flowchart LR
    subgraph A["parallel(iterative_refinement): independent chains"]
        direction LR
        A1["Generate root A"] --> A2["Edit A"]
        B1["Generate root B"] --> B2["Edit B"]
    end
    subgraph B["iterative_refinement(parallel): compete each round"]
        direction LR
        C1["Generate root A"] --> S{"Keep best"}
        C2["Generate root B"] --> S
        S --> D1["Candidate edit 1"]
        S --> D2["Candidate edit 2"]
    end
```

In SS-IR the refinements follow **each** construction step:

```text
step_by_step(iterative_refinement)
  step 1 → R edits → step 2 → R edits → …
parallel(step_by_step(iterative_refinement))
  chain A: step 1 → R edits → step 2 → R edits → …
  chain B: step 1 → R edits → step 2 → R edits → …
```

## Names

Each strategy accepts its display name (as above), its short name, or its stored identifier, case-insensitively.
Quote names with parentheses in a shell.

| Display name | Short | Stored identifier |
| --- | --- | --- |
| `parallel` | P | `parallel_sampling` |
| `iterative_refinement` | IR | `iterative_refinement` |
| `step_by_step` | SS | `step_by_step` |
| `parallel(iterative_refinement)` | P-IR | `parallel_iterative` |
| `parallel(step_by_step)` | P-SS | `parallel_step_by_step` |
| `step_by_step(iterative_refinement)` | SS-IR | `step_by_step_refinement` |
| `parallel(step_by_step(iterative_refinement))` | P-SS-IR | `parallel_step_by_step_refinement` |
| `step_by_step(parallel)` | SS-P | `step_by_step_parallel` |
| `iterative_refinement(parallel)` | DoB, IR-P | `depth_outside_breadth` |

The router's actions are fixed allocations of P-IR: `b16_hybrid_p4d3` means 4 chains of 1 generation + 3 edits,
and `b8_iterative` means one chain of 8 images. Running one of these IDs as a strategy executes that allocation.

## Examples

```bash
# P-SS-IR with four chains of four images and one refinement per construction step:
tts-eval --prompt "A red cube beside a blue sphere" --strategies P-SS-IR --budget 16 --streams 4 --refinements 1
# SS-P and DoB with four candidates per step (--streams 3 would be rejected: 16 images do not split into 3 chains):
tts-eval --prompt "A red cube beside a blue sphere" --strategies 'step_by_step(parallel),DoB' --budget 16 --candidates 4
```

In a comparison config, list strategies the same way and set `--streams`, `--candidates`, `--refinements` or
`--step-prompt` in `runner_args`.
