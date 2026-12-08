# tt_eval_main

Generation, strategies, judging and comparisons; see the [README](../README.md) and [docs/](../docs).

| Module | Purpose |
| --- | --- |
| `tt_eval/runner.py` | `tts-eval`: run strategies on one prompt |
| `compare.py`, `tt_eval/comparison.py` | `tts-compare`: plan, run and report comparisons |
| `evaluate_outputs.py`, `tt_eval/evaluation.py` | `tts-judge`: final judge panels and rejudging |
| `tt_eval/schedules.py` | Exact-budget call schedules of all strategies |
| `tt_eval/strategies.py` | Strategy configuration and dispatch, sampler depth |
| `tt_eval/components.py`, `tt_eval/templates.py` | Question generator, planner, verifier and critic, with their prompts |
| `tt_eval/image_backends.py` | Local (Qwen-Image, FLUX), OpenAI and Gemini image clients and presets |
| `tt_eval/llm_clients.py` | OpenAI-compatible, OpenAI Responses and Gemini VLM clients |
| `tt_eval/telemetry.py` | Per-call timing and FLOP accounting from cost profiles |
| `tt_eval/viewer.py`, `tt_eval/viewer.html` | Offline comparison report |
| `serving/serve_image.py` | `tts-serve-image`: OpenAI-style image server for Qwen-Image and FLUX |
