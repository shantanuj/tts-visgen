"""Exact-budget test-time strategies.

Every strategy here spends exactly ``B`` image-generation calls (T2I + I2I) per
prompt; the budget is never cut short when the verifier is already satisfied.
Planner, critic and verifier calls are VLM calls on top of ``B``.

Names follow the paper:

* ``parallel_sampling`` (P): ``B`` independent samples.
* ``iterative_refinement`` (IR): one sample, then ``B - 1`` critic-guided edits.
* ``step_by_step`` (SS): a ``B``-step plan built by one generation and ``B - 1``
  edits; ``step_by_step_noverifier`` returns the last image without in-loop
  verification.
* Hybrids: ``parallel_iterative`` (P-IR), ``parallel_step_by_step`` (P-SS),
  ``step_by_step_refinement`` (SS-IR), ``parallel_step_by_step_refinement``
  (P-SS-IR), ``step_by_step_parallel`` (SS-P) and ``depth_outside_breadth``
  (DoB, also written IR-P).

Verified strategies return the highest-scoring state over all ``B`` states
(earliest state on ties).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from .json_utils import append_jsonl, link_or_copy_file, write_json

STREAM_OFFSET = 40_000  # seed offset between independent streams/candidates

BASE_NAMES = ("parallel_sampling", "iterative_refinement", "step_by_step", "step_by_step_noverifier")
HYBRID_NAMES = (
    "parallel_iterative",
    "parallel_step_by_step",
    "step_by_step_refinement",
    "parallel_step_by_step_refinement",
    "step_by_step_parallel",
    "depth_outside_breadth",
)
BUDGETED_NAMES = BASE_NAMES + HYBRID_NAMES

DISPLAY_NAMES = {
    "sampler_depth": "sampler_depth",
    "parallel_sampling": "parallel",
    "iterative_refinement": "iterative_refinement",
    "step_by_step": "step_by_step",
    "step_by_step_noverifier": "step_by_step_noverifier",
    "parallel_iterative": "parallel(iterative_refinement)",
    "parallel_step_by_step": "parallel(step_by_step)",
    "step_by_step_refinement": "step_by_step(iterative_refinement)",
    "parallel_step_by_step_refinement": "parallel(step_by_step(iterative_refinement))",
    "step_by_step_parallel": "step_by_step(parallel)",
    "depth_outside_breadth": "iterative_refinement(parallel)",
    "router": "router",
}
SHORT_NAMES = {
    "parallel_sampling": "P",
    "iterative_refinement": "IR",
    "step_by_step": "SS",
    "parallel_iterative": "P-IR",
    "parallel_step_by_step": "P-SS",
    "step_by_step_refinement": "SS-IR",
    "parallel_step_by_step_refinement": "P-SS-IR",
    "step_by_step_parallel": "SS-P",
    "depth_outside_breadth": "DoB",
}
ALIASES = {
    "parallel": "parallel_sampling",
    "iterative": "iterative_refinement",
    "ir_p": "depth_outside_breadth",
    **{label: identifier for identifier, label in DISPLAY_NAMES.items() if "(" in label},
    **{short.lower().replace("-", "_"): identifier for identifier, short in SHORT_NAMES.items()},
}


def normalize_name(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    if "(" in key:
        key = "".join(key.split())
    return ALIASES.get(key, key)


def default_refinements(chain_budget: int) -> int:
    """Refinements after each construction step when not configured.

    Reproduces the paper's SS-IR / P-SS-IR schedules: one refinement per step
    for short chains (B=4) and three for long chains (B=16).
    """
    if chain_budget >= 8 and chain_budget % 4 == 0:
        return 3
    if chain_budget % 2 == 0:
        return 1
    return chain_budget - 1


@dataclass(frozen=True)
class Schedule:
    """How a strategy spends its budget.

    ``chains``: ``streams`` independent chains; each has ``construction`` planned
    stages (0 means one root generated from the full prompt), and each stage is
    followed by ``refinements`` critic-guided edits.
    ``best_of``: one trajectory of ``steps`` steps; every step makes
    ``candidates`` images from the same parent and keeps the verifier's best.
    SS-P plans its steps; DoB starts from ``candidates`` roots and asks the
    critic once per later step.
    """

    kind: str
    budget: int
    streams: int = 1
    construction: int = 0
    refinements: int = 0
    candidates: int = 1
    steps: int = 0
    planned: bool = False
    verify: bool = True
    plans: int = 1  # P-SS / P-SS-IR: independent plans, each shared by a group of streams

    def counts(self) -> dict[str, int]:
        if self.kind == "chains":
            roots = self.streams
            critic = self.streams * max(1, self.construction) * self.refinements
        else:
            roots = self.candidates
            critic = 0 if self.planned else self.steps - 1
        return {
            "t2i": roots,
            "i2i": self.budget - roots,
            "verifier": self.budget if self.verify else 0,
            "critic": critic,
            "planner": self.plans if self.planned else 0,
            "total_visual": self.budget,
        }


def _divide(budget: int, parts: int, what: str) -> int:
    if parts < 1 or budget % parts:
        raise ValueError(f"Budget {budget} cannot be split evenly into {parts} {what}")
    return budget // parts


def schedule(
    name: str,
    budget: int,
    *,
    streams: int = 2,
    candidates: int = 2,
    refinements: int | None = None,
    allocation: tuple[int, int] | None = None,
    streams_per_plan: int | None = None,
) -> Schedule:
    """Return the call schedule of ``name`` at budget ``budget``; raise ValueError if infeasible."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Budget must be a positive integer")
    for label, value in (("streams", streams), ("candidates", candidates)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    if refinements is not None and (type(refinements) is not int or refinements < 0):
        raise ValueError("refinements must be a nonnegative integer")
    if streams_per_plan is not None and (type(streams_per_plan) is not int or streams_per_plan < 1):
        raise ValueError("streams_per_plan must be a positive integer")
    name = normalize_name(name)
    if allocation is not None:
        roots, depth = allocation
        if roots < 1 or depth < 0 or roots * (depth + 1) != budget:
            raise ValueError("Allocation must spend the budget exactly: roots * (1 + edits) = B")
        return Schedule("chains", budget, streams=roots, refinements=depth)
    if name == "parallel_sampling":
        return Schedule("chains", budget, streams=budget)
    if name == "iterative_refinement":
        return Schedule("chains", budget, refinements=budget - 1)
    if name in ("step_by_step", "step_by_step_noverifier"):
        return Schedule("chains", budget, construction=budget, planned=True, verify=name == "step_by_step")
    if name == "parallel_iterative":
        chain = _divide(budget, streams, "streams")
        return Schedule("chains", budget, streams=streams, refinements=chain - 1)
    plans = -(-streams // streams_per_plan) if streams_per_plan else 1  # ceil: last group may be smaller
    if name == "parallel_step_by_step":
        chain = _divide(budget, streams, "streams")
        return Schedule("chains", budget, streams=streams, construction=chain, planned=True, plans=plans)
    if name in ("step_by_step_refinement", "parallel_step_by_step_refinement"):
        count = 1 if name == "step_by_step_refinement" else streams
        chain = _divide(budget, count, "streams")
        per_stage = default_refinements(chain) if refinements is None else refinements
        stages = _divide(chain, 1 + per_stage, f"construction stages of 1 + {per_stage} refinements")
        return Schedule(
            "chains", budget, streams=count, construction=stages, refinements=per_stage, planned=True,
            plans=plans if name == "parallel_step_by_step_refinement" else 1,
        )
    if name in ("step_by_step_parallel", "depth_outside_breadth"):
        steps = _divide(budget, candidates, "candidates per step")
        return Schedule(
            "best_of", budget, candidates=candidates, steps=steps, planned=name == "step_by_step_parallel"
        )
    raise ValueError(f"Unknown budgeted strategy: {name}")


def schedule_for(name: str, config, budget: int | None = None, allocation=None) -> Schedule:
    return schedule(
        name,
        budget or config.budget,
        streams=config.streams,
        candidates=config.candidates,
        refinements=config.refinements,
        allocation=allocation,
        streams_per_plan=getattr(config, "streams_per_plan", None),
    )


def construction_prompt(target: str, step: str, *, first: bool, mode: str = "full") -> str:
    """Prompt for one planned construction step.

    ``full`` (default, as in the paper) gives the full target prompt together with the
    step instruction; ``step`` gives only the step instruction.
    """
    if mode not in ("full", "step"):
        raise ValueError("step_prompt must be 'full' or 'step'")
    head = f"Full target image: {target}\n" if mode == "full" else ""
    if first:
        return (
            head
            + f"Construction step 1: {step}\nEstablish this composition while reserving room for later steps."
        )
    return (
        head
        + f"Apply this construction step to the current image: {step}\n"
        + "Preserve all already-correct content and composition."
    )


def run_schedule(name: str, context, output_root: Path, *, budget=None, allocation=None) -> dict[str, Any]:
    """Execute one exact-budget strategy (or router action) and write its summary."""
    config = context.config
    if type(config.parallel_workers) is not int or config.parallel_workers < 1:
        raise ValueError("parallel_workers must be a positive integer")
    plan_ = schedule_for(name, config, budget, allocation)
    name = name if allocation is not None else normalize_name(name)
    budget = plan_.budget
    expected = plan_.counts()
    directory = output_root / name
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(expected, 0)
    # Reserve logical indices before dispatch. Completion order must not change
    # state identities, feedback filenames, or the earliest-state tie break.
    states: list[dict[str, Any] | None] = [None] * budget
    feedbacks: list[dict[str, Any] | None] = [None] * expected["critic"]
    plan: dict[str, Any] | None = None
    extra_plans: list[dict[str, Any]] = []
    record_lock = Lock()

    def increment(role):
        with record_lock:
            counts[role] += 1

    def dispatch(function, items):
        items = list(items)
        workers = min(config.parallel_workers, len(items))
        if workers <= 1:
            return [function(item) for item in items]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(function, items))

    def image_step(*, index, prompt, parent, seed, stream, kind):
        path = images / f"state_{index:03d}_{kind}.png"
        kwargs = {
            "prompt": prompt, "output_path": path, "size": config.size,
            "true_cfg_scale": config.true_cfg_scale, "seed": seed,
        }
        if parent is None:
            context.image_backend.generate(**kwargs, steps=config.generation_steps)
            increment("t2i")
        else:
            context.image_backend.edit(
                **kwargs, steps=config.edit_steps, input_image_path=Path(parent["image_path"])
            )
            increment("i2i")
        if not path.is_file():
            raise RuntimeError(f"Image backend did not write {path}")
        value = None
        if plan_.verify:
            value = context.tt_verifier.verify(
                image_path=path, prompt=context.prompt, questions=context.questions
            )
            increment("verifier")
            if (
                len(value.get("checks", [])) != len(context.questions)
                or any(c.get("rationale") == "unparsed" for c in value["checks"])
                or not isinstance(value.get("mean_score"), (int, float))
                or not 0 <= value["mean_score"] <= 1
            ):
                raise ValueError("Invalid in-loop verification; cannot select a state")
        record = {
            "index": index,
            "kind": kind,
            "stream": stream,
            "seed": seed,
            "prompt": prompt,
            "image_path": str(path.resolve()),
            "parent_index": parent["index"] if parent else None,
            "verification": value,
            "test_time_score": value["mean_score"] if value is not None else None,
        }
        states[index] = record
        write_json(directory / "json" / f"state_{index:03d}.json", record)
        with record_lock:
            event = "image_verified" if plan_.verify else "image_generated"
            append_jsonl(directory / "events.jsonl", {"event": event, **record})
        return record

    def critique(parent, history, step, horizon, feedback_index):
        raw = context.feedback_provider.propose(
            image_path=Path(parent["image_path"]),
            prompt=context.prompt,
            verification=parent["verification"],
            prompt_history=list(history),
            step_index=step,
            max_steps=horizon,
        )
        increment("critic")
        edit = str(raw.get("edit_prompt") or "").strip()
        if not edit:
            failed = [c["question"] for c in parent["verification"]["checks"] if c.get("score") != 1]
            edit = "Repair the image while preserving correct content. Target: " + (
                "; ".join(failed) if failed else context.prompt
            )
        # The budget is fixed: STOP/FRESH_START never become fewer image calls
        # or new roots. The critic's instruction is kept as an in-place edit.
        action = str(raw.get("action") or "").upper()
        if action != "CONTINUE":
            edit = "Continue editing this image in place; preserve its composition. " + edit
        record = {
            "index": feedback_index,
            "parent_index": parent["index"],
            "original_feedback": raw,
            "action": "CONTINUE",
            "edit_prompt": edit,
            "normalized": action != "CONTINUE",
        }
        feedbacks[feedback_index] = record
        write_json(directory / "json" / f"feedback_{feedback_index:03d}.json", record)
        return edit

    def best(items):
        return max(items, key=lambda s: s["test_time_score"])  # first maximum = earliest state

    def make_plan(steps_needed, number=0):
        nonlocal plan
        reply = context.planner.plan_exact(context.prompt, steps_needed)
        increment("planner")
        if number == 0:
            plan = reply
        else:
            extra_plans.append(reply)
        steps = reply.get("steps")
        if (
            not isinstance(steps, list)
            or len(steps) != steps_needed
            or any(not isinstance(s, str) or not s.strip() for s in steps)
        ):
            raise ValueError("Planner must return the exact construction-step count")
        write_json(directory / "json" / ("shared_plan.json" if number == 0 else f"plan_{number:02d}.json"), reply)
        return steps

    def stage_prompt(steps, stage):
        return construction_prompt(context.prompt, steps[stage], first=stage == 0, mode=config.step_prompt)

    if plan_.kind == "best_of":
        width, depth = plan_.candidates, plan_.steps
        if plan_.planned:  # SS-P: best-of-width candidates at every planned construction step
            steps = make_plan(depth)
            parent = None
            for stage in range(depth):
                prompt = stage_prompt(steps, stage)
                children = dispatch(
                    lambda s, stage=stage, prompt=prompt, parent=parent: image_step(
                        index=stage * width + s,
                        prompt=prompt,
                        parent=parent,
                        seed=config.seed + s * STREAM_OFFSET + stage,
                        stream=s,
                        kind="construction_candidate",
                    ),
                    range(width),
                )
                parent = best(children)
            topology = {
                "candidates_per_step": width,
                "construction_steps": depth,
                "nesting": "step_by_step(parallel)",
            }
        else:  # DoB: best-of-width roots, then best-of-width edits per critic step
            roots = dispatch(
                lambda s: image_step(
                    index=s,
                    prompt=context.prompt,
                    parent=None,
                    seed=config.seed + s * STREAM_OFFSET,
                    stream=s,
                    kind="root",
                ),
                range(width),
            )
            parent = best(roots)
            history = [context.prompt]
            for step in range(1, depth):
                edit = critique(parent, history, step - 1, depth - 1, step - 1)
                children = dispatch(
                    lambda s, step=step, edit=edit, parent=parent: image_step(
                        index=step * width + s,
                        prompt=edit,
                        parent=parent,
                        seed=config.seed + s * STREAM_OFFSET + step,
                        stream=s,
                        kind="candidate_edit",
                    ),
                    range(width),
                )
                history.append(edit)
                parent = best(children)
            topology = {
                "candidates_per_step": width,
                "depths": depth,
                "nesting": "iterative_refinement(parallel)",
            }
        concurrent = width
    else:
        streams, construction, per_stage = plan_.streams, plan_.construction, plan_.refinements
        # Streams are split into plan_.plans groups of consecutive streams; each group shares one plan.
        group = -(-streams // plan_.plans)
        plan_steps = [make_plan(construction, k) for k in range(plan_.plans)] if construction else None
        states_per_stream = budget // streams
        feedbacks_per_stream = expected["critic"] // streams
        horizon = max(1, construction) * per_stage

        def run_stream(stream):
            parent = None
            history = []
            stream_seed = config.seed + stream * STREAM_OFFSET
            local_index = 0
            steps = plan_steps[stream // group] if construction else None
            for stage in range(max(1, construction)):
                instruction = stage_prompt(steps, stage) if construction else context.prompt
                parent = image_step(
                    index=stream * states_per_stream + local_index,
                    prompt=instruction,
                    parent=parent,
                    seed=stream_seed + local_index,
                    stream=stream,
                    kind="construction" if construction else "root",
                )
                history.append(instruction)
                local_index += 1
                for refinement in range(per_stage):
                    step = stage * per_stage + refinement
                    edit = critique(parent, history, step, horizon, stream * feedbacks_per_stream + step)
                    parent = image_step(
                        index=stream * states_per_stream + local_index,
                        prompt=edit,
                        parent=parent,
                        seed=stream_seed + local_index,
                        stream=stream,
                        kind="refinement",
                    )
                    history.append(edit)
                    local_index += 1
            if local_index != states_per_stream:
                raise RuntimeError("Stream did not spend its reserved budget")

        dispatch(run_stream, range(streams))
        topology = {
            "streams": streams,
            "construction_stages_per_stream": construction,
            "refinements_per_stage": per_stage,
            "ordering": "each construction stage is followed by its refinement block",
        }
        if plan_.plans > 1:
            topology["plans"] = plan_.plans
            topology["streams_per_plan"] = group
        concurrent = streams
    counts["total_visual"] = counts["t2i"] + counts["i2i"]
    if counts != expected:
        raise RuntimeError(f"Call budget mismatch: {counts} != {expected}")
    if any(state is None for state in states) or any(feedback is None for feedback in feedbacks):
        raise RuntimeError("A reserved state or feedback record is missing")
    selected = best(states) if plan_.verify else states[-1]
    tie_break = None
    if plan_.verify and getattr(config, "tie_break", "earliest") == "confidence":
        selected, tie_break = confidence_tie_break(states, selected, context)
    final = directory / "final.png"
    link_or_copy_file(Path(selected["image_path"]), final)
    summary = {
        "strategy": name,
        "budget": budget,
        "schedule": asdict(plan_),
        "topology": topology,
        "step_prompt": config.step_prompt,
        "parallel_workers": config.parallel_workers,
        "max_concurrent_streams": min(config.parallel_workers, concurrent),
        "states": states,
        "feedback": feedbacks,
        "plan": plan,
        "call_counts": counts,
        "selection_score": selected["test_time_score"],
        "final_score": selected["test_time_score"],
        "final_image": str(final.resolve()),
    }
    if extra_plans:
        summary["plans"] = [plan] + extra_plans
    if tie_break is not None:
        summary["tie_break"] = tie_break
    if plan_.verify:
        summary["best_state_index"] = selected["index"]
    else:
        summary.update(selection_rule="last_construction_state", selected_state_index=selected["index"])
    write_json(directory / "strategy_summary.json", summary)
    return summary


CONFIDENCE_TOLERANCE = 1e-6  # in summed log-probability


def confidence_tie_break(states, selected, context):
    """Among states tied at the top score, prefer the one the test-time verifier is most confident about.

    Confidence = sum over the questions of log P("yes"), each from a one-word answer without reasoning
    (``yes_probability`` on the verifier's client; needs a vLLM-style server with token log-probabilities).
    Confidences within ``CONFIDENCE_TOLERANCE`` of the best count as equal and keep the earliest state.
    Returns (selected state, tie-break record or None).
    """
    top = selected["test_time_score"]
    tied = [s for s in states if s["test_time_score"] == top]
    if len(tied) < 2:
        return selected, None
    client = context.tt_verifier.vlm
    pairs = [(state, q) for state in tied for q in context.questions]
    with ThreadPoolExecutor(max_workers=min(8, len(pairs))) as executor:
        probabilities = list(
            executor.map(lambda p: client.yes_probability(question=p[1], image_path=Path(p[0]["image_path"])), pairs)
        )
    n = len(context.questions)
    scores = [sum(math.log(max(p, 1e-12)) for p in probabilities[k * n:(k + 1) * n]) for k in range(len(tied))]
    best_score = max(scores)
    # Differences below the tolerance are server rounding noise (they change with batching); the earliest of the
    # states within it wins, so a verifier that is certain about every tied image keeps the earliest one.
    winner = next(s for s, score in zip(tied, scores) if score >= best_score - CONFIDENCE_TOLERANCE)
    record = {
        "rule": "confidence",
        "tied_state_indices": [s["index"] for s in tied],
        "log_p_yes": scores,
        "yes_probability_calls": len(tied) * len(context.questions),
    }
    return winner, record

