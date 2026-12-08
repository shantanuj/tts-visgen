"""Strategy configuration, context and dispatch.

All image-call strategies are exact-budget schedules (``schedules.py``).
``sampler_depth`` instead spends compute inside one generation by raising the
number of denoising steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .components import FeedbackProvider, Planner, QuestionVerifier
from .image_backends import ImageBackend
from .json_utils import link_or_copy_file, write_json
from .router_contract import ACTION_IDS, action_shape
from .schedules import BUDGETED_NAMES, normalize_name, run_schedule


@dataclass
class StrategyConfig:
    budget: int = 16  # image-generation calls (T2I + I2I) per prompt
    size: str = "512x512"
    generation_steps: int = 50
    edit_steps: int = 50
    sampler_depth_steps: int = 100
    true_cfg_scale: float = 5.0
    seed: int = 42
    parallel_workers: int = 1
    streams: int = 2  # independent chains in P-IR, P-SS and P-SS-IR
    candidates: int = 2  # candidates per step in SS-P and DoB
    refinements: int | None = None  # edits after each construction step in SS-IR/P-SS-IR (None: 1 or 3)
    step_prompt: str = "full"  # "full": full prompt + step instruction; "step": step instruction only
    streams_per_plan: int | None = None  # P-SS / P-SS-IR: streams sharing one plan (None: one plan for all)
    tie_break: str = "earliest"  # final pick among equal scores: "earliest" or "confidence" (verifier's P(yes))
    verbose: bool = True


@dataclass
class StrategyContext:
    prompt: str
    questions: list[str]
    image_backend: ImageBackend
    tt_verifier: QuestionVerifier
    feedback_provider: FeedbackProvider
    planner: Planner
    final_verifier: QuestionVerifier
    config: StrategyConfig


STRATEGY_NAMES = ("sampler_depth",) + BUDGETED_NAMES


def run_sampler_depth(context: StrategyContext, output_dir: Path) -> dict[str, Any]:
    total_steps = context.config.sampler_depth_steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("sampler_depth_steps must be a positive integer")
    if not getattr(context.image_backend, "supports_step_controls", True):
        raise ValueError("sampler_depth requires an image backend with denoising-step controls")
    strategy_dir = output_dir / "sampler_depth"
    images_dir = strategy_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    final_image_path = images_dir / f"steps_{total_steps:03d}.png"
    _log(context, f"[sampler_depth] generating {final_image_path} with {total_steps} steps")
    context.image_backend.generate(
        prompt=context.prompt,
        output_path=final_image_path,
        size=context.config.size,
        steps=total_steps,
        true_cfg_scale=context.config.true_cfg_scale,
        seed=context.config.seed,
    )
    verification = context.tt_verifier.verify(
        image_path=final_image_path, prompt=context.prompt, questions=context.questions
    )
    write_json(strategy_dir / "json" / "verification.json", verification)
    link_or_copy_file(final_image_path, strategy_dir / "final.png")
    _log(context, f"[sampler_depth] score={verification['mean_score']:.3f}")
    summary = {
        "strategy": "sampler_depth",
        "description": "Single generation at the requested denoising depth.",
        "budget": 1,
        "final_image": str(final_image_path),
        "final_score": verification["mean_score"],
        "sampler_depth_steps": total_steps,
    }
    write_json(strategy_dir / "strategy_summary.json", summary)
    return summary


def run_strategy(name: str, context: StrategyContext, output_dir: Path) -> dict[str, Any]:
    key = normalize_name(name)
    if key in ACTION_IDS:
        budget, roots, edits = action_shape(key)
        return run_schedule(key, context, output_dir, budget=budget, allocation=(roots, edits))
    if key == "sampler_depth":
        return run_sampler_depth(context, output_dir)
    if key not in BUDGETED_NAMES:
        raise ValueError(f"Unknown strategy '{name}'. Choices: {', '.join(STRATEGY_NAMES)}")
    _log(context, f"[strategy] start {key} B={context.config.budget}")
    return run_schedule(key, context, output_dir)


def strategy_config_dict(config: StrategyConfig) -> dict[str, Any]:
    return asdict(config)


def _log(context: StrategyContext, message: str) -> None:
    if context.config.verbose:
        print(message, flush=True)
