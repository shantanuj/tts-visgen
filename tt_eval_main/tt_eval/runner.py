from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .components import FeedbackProvider, Planner, QuestionGenerator, QuestionVerifier
from .evaluation import (
    JudgePanel,
    StructuredQuestionVerifier,
    attach_judgments,
    client_from_spec,
    load_panel,
    load_questions,
    validate_model_spec,
)
from .image_backends import (
    IMAGE_PRESETS,
    apply_image_defaults,
    build_image_backend,
    image_step_controls,
    resolve_image_settings,
)
from .json_utils import ensure_dir_symlink, now_run_name, slugify, write_json
from .llm_clients import LOCAL_PROVIDERS
from .schedules import BUDGETED_NAMES, normalize_name, schedule_for
from .strategies import STRATEGY_NAMES, StrategyConfig, StrategyContext, run_strategy, strategy_config_dict
from .telemetry import Recorder, load_cost_profile, summarize

DEFAULT_QWEN_VL_MODEL = "Qwen/Qwen3.6-35B-A3B"
# Qwen3.6 thinks by default; the roles' token limits are sized for direct answers, so turn thinking off.
DEFAULT_QWEN_VL_OPTIONS = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
DEFAULT_T2I_MODEL = "Qwen/Qwen-Image-2512"
DEFAULT_I2I_MODEL = "Qwen/Qwen-Image-Edit-2511"
DEFAULT_SYMLINK_ROOT = "tt_eval_main/tt_eval_run_links"


@dataclass
class ProviderSettings:
    llm_provider: str
    llm_model: str
    llm_base_url: str | None
    llm_api_key_env: str | None
    question_provider: str | None
    question_model: str | None
    question_base_url: str | None
    planner_provider: str | None
    planner_model: str | None
    planner_base_url: str | None
    tt_verifier_provider: str
    tt_verifier_model: str
    tt_verifier_base_url: str | None
    feedback_provider: str | None
    feedback_model: str | None
    feedback_base_url: str | None
    final_verifier_provider: str
    final_verifier_model: str
    final_verifier_base_url: str | None
    image_provider: str
    image_model: str | None
    image_api_key_env: str | None
    t2i_base_url: str
    i2i_base_url: str
    t2i_model: str
    i2i_model: str
    image_edit_model: str | None
    image_base_url: str | None
    image_quality: str
    t2i_guidance_scale: float | None = None
    i2i_guidance_scale: float | None = None


def run_prompt(args: argparse.Namespace) -> dict[str, Any]:
    recorder = Recorder()
    cost_profile = load_cost_profile(args.cost_profile)
    prompt = _read_prompt(args)
    run_name = args.run_name or f"{now_run_name()}_{slugify(prompt, 40)}"
    output_root = Path(args.output_root).resolve()
    run_dir = output_root / run_name
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run-name must be a single directory name")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(
            "Run directory is not empty; use a new run-name or evaluate_outputs.py for rejudging"
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    provider_settings = _provider_settings_from_args(args)
    strategy_config = _strategy_config_from_args(args)
    selected_strategies = _parse_strategies(args.strategies)
    if "sampler_depth" in selected_strategies:
        if strategy_config.sampler_depth_steps < 1:
            raise ValueError("sampler_depth_steps must be a positive integer")
        if not image_step_controls(args):
            raise ValueError("sampler_depth requires an image backend with denoising-step controls")
    for name in selected_strategies:
        if name in BUDGETED_NAMES:
            schedule_for(name, strategy_config)  # fail before any model call if B does not fit
    component_specs = _component_specs(args, provider_settings)
    if strategy_config.tie_break == "confidence":
        provider = component_specs["tt_verifier"]["provider"].lower().replace("-", "_")
        if provider not in LOCAL_PROVIDERS:
            raise ValueError("--tie-break confidence needs a local (vLLM) test-time verifier; got provider " + provider)
    if args.judges_config:
        judge_specs, primary = load_panel(Path(args.judges_config))
    else:
        judge_specs = [{**component_specs["final_verifier"], "name": "final_verifier"}]
        primary = "final_verifier"
    panel = JudgePanel(judge_specs, primary, args.timeout)
    model_details = {
        **component_specs,
        "final_verifier": next(spec for spec in judge_specs if spec["name"] == primary),
        "judges": judge_specs,
        "image_generator_editor": _resolved_image_details(provider_settings),
    }
    frozen_questions = load_questions(Path(args.questions_json)) if args.questions_json else None
    final_questions = load_questions(Path(args.final_questions_json)) if args.final_questions_json else None
    _log(args, f"[run] run_dir={run_dir}")
    _log(args, f"[run] symlink_root={args.symlink_root}")
    _log(args, f"[run] strategies={', '.join(selected_strategies)}")
    _log(args, "[run] providers/models:")
    for component, details in model_details.items():
        _log(args, f"  - {component}: {details}")
    write_json(
        run_dir / "config.json",
        {
            "prompt": prompt,
            "strategies": selected_strategies,
            "providers": asdict(provider_settings),
            "resolved_models": model_details,
            "strategy_config": strategy_config_dict(strategy_config),
            "primary_judge": primary,
        },
    )

    image_backend = build_image_backend(
        provider=provider_settings.image_provider,
        t2i_base_url=provider_settings.t2i_base_url,
        i2i_base_url=provider_settings.i2i_base_url,
        t2i_model=provider_settings.t2i_model,
        i2i_model=provider_settings.i2i_model,
        image_model=provider_settings.image_model,
        api_key_env=provider_settings.image_api_key_env,
        timeout=args.timeout,
        image_edit_model=provider_settings.image_edit_model,
        image_base_url=provider_settings.image_base_url,
        image_quality=provider_settings.image_quality,
        t2i_guidance_scale=provider_settings.t2i_guidance_scale,
        i2i_guidance_scale=provider_settings.i2i_guidance_scale,
    )
    image_backend = recorder.wrap(
        image_backend,
        "image",
        {
            "t2i": provider_settings.t2i_model or provider_settings.image_model,
            "i2i": provider_settings.i2i_model or provider_settings.image_edit_model,
        },
    )
    if args.wait_for_servers:
        _log(args, "[run] waiting for image backend health")
        _wait_for_image_backend(image_backend, args.wait_timeout_sec)
        _log(args, "[run] image backend healthy")

    clients = {
        role: client_from_spec(spec, args.timeout)
        for role, spec in component_specs.items()
        if role != "final_verifier"
    }
    if args.wait_for_servers:
        _log(args, "[run] waiting for LLM/VLM health")
        _wait_for_llms(
            list(clients.values()) + [v.vlm for v in panel.verifiers.values()], args.wait_timeout_sec
        )

    clients = {
        role: recorder.wrap(client, role, component_specs[role]["model"]) for role, client in clients.items()
    }
    for spec in judge_specs:
        verifier = panel.verifiers[spec["name"]]
        verifier.vlm = recorder.wrap(verifier.vlm, "judge:" + spec["name"], spec["model"])
    setup_started = time.monotonic()
    _log(args, "[questions] loading/generating verifier questions")
    question_payload = (
        {"questions": frozen_questions, "source": str(Path(args.questions_json).resolve())}
        if frozen_questions
        else QuestionGenerator(clients["question"]).generate(prompt)
    )
    questions = question_payload["questions"]
    write_json(run_dir / "questions.json", question_payload)
    final_questions = final_questions or questions
    write_json(run_dir / "final_questions.json", {"questions": final_questions})
    _log(args, f"[questions] {len(questions)} questions")
    for index, question in enumerate(questions, start=1):
        _log(args, f"  {index}. {question}")

    verifier_class = (
        QuestionVerifier
        if component_specs["tt_verifier"].get("format") == "legacy"
        else StructuredQuestionVerifier
    )
    context = StrategyContext(
        prompt=prompt,
        questions=questions,
        image_backend=image_backend,
        tt_verifier=verifier_class(clients["tt_verifier"], name="test_time_verifier"),
        feedback_provider=FeedbackProvider(clients["feedback"], name="feedback"),
        planner=Planner(clients["planner"]),
        final_verifier=panel.verifiers[primary],
        config=strategy_config,
    )

    setup_seconds = time.monotonic() - setup_started
    setup_telemetry = summarize(list(recorder.events), cost_profile)
    strategy_summaries = []
    for strategy in selected_strategies:
        event_start = len(recorder.events)
        started = time.monotonic()
        summary = run_strategy(strategy, context, run_dir / "strategies")
        summary["elapsed_sec"] = time.monotonic() - started
        summary["generation_telemetry"] = summarize(recorder.events[event_start:], cost_profile)
        summary["selection_score"] = summary["final_score"]
        summary["final_image"] = str(Path(summary["final_image"]).resolve())
        strategy_summaries.append(summary)
        write_json(run_dir / "latest_summary.json", {"completed": strategy_summaries})
        _log(
            args,
            f"[strategy] done {summary['strategy']} selection_score={summary.get('selection_score')} final_image={summary.get('final_image')}",
        )

    # Freeze each strategy's selection before any held-out judge is consulted.
    for summary in strategy_summaries:
        strategy_dir = run_dir / "strategies" / summary["strategy"]
        event_start = len(recorder.events)
        started = time.monotonic()
        judgments = panel.evaluate(
            image_path=Path(summary["final_image"]),
            prompt=prompt,
            questions=final_questions,
            output_dir=strategy_dir / "judges",
        )
        summary["evaluation_seconds"] = time.monotonic() - started
        summary["evaluation_telemetry"] = summarize(recorder.events[event_start:], cost_profile)
        summary["end_to_end_seconds"] = setup_seconds + summary["elapsed_sec"] + summary["evaluation_seconds"]
        attach_judgments(summary, judgments, primary)
        write_json(strategy_dir / "strategy_summary.json", summary)
    successful = [s for s in strategy_summaries if s["final_score"] is not None]
    best_summary = max(successful, key=lambda s: s["final_score"]) if successful else None
    evaluation_status = (
        "ok"
        if all(j["status"] == "ok" for s in strategy_summaries for j in s["judgments"].values())
        else "partial_error"
    )
    aggregate = {
        "prompt": prompt,
        "setup_seconds": setup_seconds,
        "setup_telemetry": setup_telemetry,
        "cost_profile": cost_profile,
        "questions": questions,
        "final_questions": final_questions,
        "primary_judge": primary,
        "evaluation_status": evaluation_status,
        "run_dir": str(run_dir),
        "selected_strategies": selected_strategies,
        "providers": asdict(provider_settings),
        "resolved_models": model_details,
        "strategy_config": strategy_config_dict(strategy_config),
        "strategies": strategy_summaries,
        "best_strategy": best_summary["strategy"] if best_summary else None,
        "best_final_image": best_summary["final_image"] if best_summary else None,
        "best_final_score": best_summary["final_score"] if best_summary else None,
    }
    write_json(run_dir / "summary.json", aggregate)
    write_json(run_dir / "latest_summary.json", {"completed": strategy_summaries})
    symlink_root = Path(args.symlink_root)
    symlink_path = ensure_dir_symlink(run_dir, symlink_root, run_name)
    aggregate["symlink_path"] = str(symlink_path)
    write_json(run_dir / "summary.json", aggregate)
    print(
        json.dumps(
            {
                "summary_path": str(run_dir / "summary.json"),
                "symlink_path": str(symlink_path),
                "best_strategy": aggregate["best_strategy"],
                "best_final_score": aggregate["best_final_score"],
                "best_final_image": aggregate["best_final_image"],
            },
            indent=2,
        ),
        flush=True,
    )
    return aggregate


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run modular test-time image-generation strategies.")
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-file")
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", default="tt_eval_main/tt_eval_runs")
    parser.add_argument("--symlink-root", default=DEFAULT_SYMLINK_ROOT)
    parser.add_argument(
        "--strategies",
        default="P-SS-IR",
        help=(
            "Comma-separated strategies (default: the P-SS-IR hybrid) by short name: P (parallel sampling), IR (iterative refinement), "
            "SS (step-by-step construction) and the hybrids P-IR, P-SS, SS-IR, P-SS-IR, SS-P and DoB; also "
            "sampler_depth and step_by_step_noverifier. Case-insensitive. Long forms such as "
            "parallel(step_by_step(iterative_refinement)) also work; quote parentheses in your shell."
        ),
    )
    parser.add_argument(
        "--cost-profile", help="JSON model/geometry-bound per-call or per-step FLOP estimates."
    )
    parser.add_argument("--judges-config", help="JSON panel of final judges; overrides final-verifier flags.")
    parser.add_argument(
        "--component-config", help="JSON per-role model overrides, including provider-specific options."
    )
    parser.add_argument(
        "--questions-json",
        help="Frozen search questions (list or {questions: [...]}); skips question generation.",
    )
    parser.add_argument(
        "--final-questions-json", help="Frozen final-evaluation questions; defaults to search questions."
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=16,
        help="Image-generation calls (T2I + I2I) per prompt; every strategy spends exactly this many.",
    )
    parser.add_argument(
        "--streams", type=int, default=2, help="Independent chains in P-IR, P-SS and P-SS-IR (must divide the budget)."
    )
    parser.add_argument(
        "--candidates", type=int, default=2, help="Candidates per step in SS-P and DoB (must divide the budget)."
    )
    parser.add_argument(
        "--refinements",
        type=int,
        default=None,
        help="Critic-guided edits after each construction step in SS-IR and P-SS-IR (default: 1, or 3 for chains of >=8 calls).",
    )
    parser.add_argument(
        "--streams-per-plan",
        type=int,
        default=None,
        help="P-SS and P-SS-IR: streams that share one plan; more streams then try several plans "
        "(default: one plan for all streams). Different plans need a planner that samples (temperature > 0).",
    )
    parser.add_argument(
        "--tie-break",
        choices=("earliest", "confidence"),
        default="earliest",
        help="Final pick among images with the same verifier score: the earliest (default), or the one the "
        "test-time verifier is most confident about (sum of log P(yes) over the questions, one-word answers). "
        "'confidence' needs a vLLM-served verifier that returns token log-probabilities.",
    )
    parser.add_argument(
        "--step-prompt",
        choices=("full", "step"),
        default="full",
        help="Construction prompts: the full prompt plus the step instruction (default), or the step instruction only.",
    )
    parser.add_argument("--size", default="512x512", help="Output image size for open-weight backends.")
    parser.add_argument(
        "--generation-steps",
        type=int,
        default=None,
        help="Denoising steps of text-to-image calls (open-weight backends; default: the preset's, else 50).",
    )
    parser.add_argument(
        "--sampler-depth-steps",
        type=int,
        default=100,
        help="Denoising steps for one sampler_depth generation (requires a backend with step controls).",
    )
    parser.add_argument(
        "--edit-steps",
        type=int,
        default=None,
        help="Denoising steps of image-editing calls (open-weight backends; default: the preset's, else 50).",
    )
    parser.add_argument(
        "--true-cfg-scale",
        type=float,
        default=None,
        help="True classifier-free guidance scale (open-weight backends; default: the preset's, else 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed; strategies add deterministic offsets for candidates/steps.",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help="Concurrent independent streams/candidates; steps within a stream stay sequential.",
    )
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--wait-for-servers", action="store_true")
    parser.add_argument("--wait-timeout-sec", type=int, default=1800)
    parser.add_argument("--quiet", action="store_true", help="Only print the final JSON result.")

    parser.add_argument("--llm-provider", default="local_openai")
    parser.add_argument("--llm-model", default=DEFAULT_QWEN_VL_MODEL)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key-env", default=None)
    parser.add_argument("--question-provider", default=None)
    parser.add_argument("--question-model", default=None)
    parser.add_argument("--question-base-url", default=None)
    parser.add_argument("--planner-provider", default=None)
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--planner-base-url", default=None)
    parser.add_argument("--tt-verifier-provider", default="local_openai")
    parser.add_argument("--tt-verifier-model", default=DEFAULT_QWEN_VL_MODEL)
    parser.add_argument("--tt-verifier-base-url", default=None)
    parser.add_argument("--feedback-provider", default=None)
    parser.add_argument("--feedback-model", default=None)
    parser.add_argument("--feedback-base-url", default=None)
    parser.add_argument("--final-verifier-provider", default="local_openai")
    parser.add_argument("--final-verifier-model", default=DEFAULT_QWEN_VL_MODEL)
    parser.add_argument("--final-verifier-base-url", default=None)

    parser.add_argument(
        "--image-provider",
        default=None,
        help="Image backend: qwen, flux (local servers), openai (GPT-Image), or gemini (Nano-Banana).",
    )
    parser.add_argument(
        "--image-model",
        default=None,
        help="Optional image model override. Defaults are provider-specific.",
    )
    parser.add_argument(
        "--image-preset",
        choices=sorted(IMAGE_PRESETS),
        help="Model pair preset; explicit model flags override it.",
    )
    parser.add_argument("--image-edit-model", help="Separate hosted edit model; defaults to image-model.")
    parser.add_argument("--image-base-url", help="OpenAI-compatible image API base URL, including /v1.")
    parser.add_argument("--image-quality", choices=("auto", "low", "medium", "high"), default="auto")
    parser.add_argument("--image-api-key-env", default=None)
    parser.add_argument("--t2i-base-url", default=None, help="Text-to-image server (default http://127.0.0.1:8008).")
    parser.add_argument(
        "--i2i-base-url",
        default=None,
        help="Editing server (default http://127.0.0.1:8009; the --t2i-base-url server for unified models).",
    )
    parser.add_argument("--t2i-model", default=None)
    parser.add_argument("--i2i-model", default=None)
    parser.add_argument(
        "--t2i-guidance-scale",
        type=float,
        default=None,
        help="Distilled guidance of generation calls (FLUX.1-dev; default: the preset's, else the server's).",
    )
    parser.add_argument(
        "--i2i-guidance-scale",
        type=float,
        default=None,
        help="Distilled guidance of editing calls (FLUX.1-Kontext; default: the preset's, else the server's).",
    )
    return parser


def main() -> None:
    result = run_prompt(build_arg_parser().parse_args())
    if result["evaluation_status"] != "ok":
        raise SystemExit(1)


def _provider_settings_from_args(args: argparse.Namespace) -> ProviderSettings:
    apply_image_defaults(args)
    image = resolve_image_settings(args)
    return ProviderSettings(
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=_endpoint(args.llm_provider, args.llm_base_url),
        llm_api_key_env=args.llm_api_key_env,
        question_provider=args.question_provider,
        question_model=args.question_model,
        question_base_url=args.question_base_url,
        planner_provider=args.planner_provider,
        planner_model=args.planner_model,
        planner_base_url=args.planner_base_url,
        tt_verifier_provider=args.tt_verifier_provider,
        tt_verifier_model=args.tt_verifier_model,
        tt_verifier_base_url=_endpoint(args.tt_verifier_provider, args.tt_verifier_base_url),
        feedback_provider=args.feedback_provider,
        feedback_model=args.feedback_model,
        feedback_base_url=args.feedback_base_url,
        final_verifier_provider=args.final_verifier_provider,
        final_verifier_model=args.final_verifier_model,
        final_verifier_base_url=_endpoint(args.final_verifier_provider, args.final_verifier_base_url),
        image_provider=image["provider"],
        image_model=image["image_model"],
        image_api_key_env=args.image_api_key_env,
        t2i_base_url=args.t2i_base_url,
        i2i_base_url=args.i2i_base_url,
        t2i_model=image["t2i_model"],
        i2i_model=image["i2i_model"],
        image_edit_model=image["image_edit_model"],
        image_base_url=args.image_base_url,
        image_quality=args.image_quality,
        t2i_guidance_scale=image["t2i_guidance_scale"],
        i2i_guidance_scale=image["i2i_guidance_scale"],
    )


def _strategy_config_from_args(args: argparse.Namespace) -> StrategyConfig:
    apply_image_defaults(args)
    return StrategyConfig(
        budget=args.budget,
        size=args.size,
        generation_steps=args.generation_steps,
        sampler_depth_steps=args.sampler_depth_steps,
        edit_steps=args.edit_steps,
        true_cfg_scale=args.true_cfg_scale,
        seed=args.seed,
        parallel_workers=args.parallel_workers,
        streams=args.streams,
        candidates=args.candidates,
        refinements=args.refinements,
        step_prompt=args.step_prompt,
        streams_per_plan=args.streams_per_plan,
        tie_break=args.tie_break,
        verbose=not args.quiet,
    )


def _endpoint(provider: str, base_url: str | None) -> str | None:
    if base_url:
        return base_url
    if provider.lower().replace("-", "_") in {"openai", "gpt", "responses", "openai_responses"}:
        return "https://api.openai.com/v1"
    if provider == "gemini":
        return None
    return "http://127.0.0.1:8010/v1"


def _component_specs(args, settings) -> dict[str, dict[str, Any]]:
    specs = {}
    for role in ("question", "planner", "tt_verifier", "feedback", "final_verifier"):
        provider = getattr(settings, role + "_provider") or settings.llm_provider
        base_url = getattr(settings, role + "_base_url")
        if base_url is None and provider == settings.llm_provider:
            base_url = settings.llm_base_url
        specs[role] = {
            "provider": provider,
            "model": getattr(settings, role + "_model") or settings.llm_model,
            "base_url": _endpoint(provider, base_url),
            "api_key_env": settings.llm_api_key_env,
            "format": "structured",
        }
        if specs[role]["model"] == DEFAULT_QWEN_VL_MODEL:
            specs[role]["options"] = copy.deepcopy(DEFAULT_QWEN_VL_OPTIONS)
    if args.component_config:
        overrides = json.loads(Path(args.component_config).read_text())
        if not isinstance(overrides, dict) or set(overrides) - set(specs):
            raise ValueError(
                "Component config roles: question, planner, tt_verifier, feedback, final_verifier"
            )
        for role, override in overrides.items():
            # Complete specs prevent inherited endpoints/credentials targeting the wrong provider.
            specs[role] = validate_model_spec(override)
    return specs


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if args.prompt:
        return args.prompt.strip()
    raise SystemExit("Provide --prompt or --prompt-file.")


def _parse_strategies(raw: str) -> list[str]:
    names = [normalize_name(item) for item in raw.split(",") if item.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError("Select at least one strategy, without duplicate names/aliases")
    from .router_contract import ACTION_IDS

    unknown = set(names) - set(STRATEGY_NAMES) - set(ACTION_IDS)
    if unknown:
        raise ValueError(f"Unknown strategies: {sorted(unknown)}")
    return names


def _resolved_image_details(settings: ProviderSettings) -> dict[str, Any]:
    """Record only the settings the selected image backend uses."""
    provider = settings.image_provider.lower().replace("-", "_")
    if provider in {"qwen", "flux", "local"}:
        keys = ("t2i_model", "i2i_model", "t2i_base_url", "i2i_base_url", "t2i_guidance_scale", "i2i_guidance_scale")
    elif provider in {"gemini", "google", "nano", "nanobanana", "nano_banana"}:
        keys = ("image_model", "image_edit_model")
    else:
        keys = ("image_model", "image_edit_model", "image_base_url", "image_quality")
    return {"image_provider": settings.image_provider, **{key: getattr(settings, key) for key in keys}}


def _log(args: argparse.Namespace, message: str) -> None:
    if not args.quiet:
        print(message, flush=True)


def _wait_for_image_backend(image_backend, timeout_sec: int) -> None:
    started = time.time()
    while time.time() - started < timeout_sec:
        health = image_backend.health()
        if all(health.values()):
            return
        time.sleep(5)
    raise RuntimeError(f"Image backend not healthy: {image_backend.health()}")


def _wait_for_llms(clients: list[Any], timeout_sec: int) -> None:
    started = time.time()
    while time.time() - started < timeout_sec:
        if all(client.health() for client in clients):
            return
        time.sleep(5)
    raise RuntimeError("One or more LLM/VLM clients did not become healthy.")


if __name__ == "__main__":
    main()
