"""Fixed input/action contract of the released nine-action router (do not change: the weights depend on it)."""

from __future__ import annotations

import re

ACTION_IDS = (
    "b4_hybrid_p2d1",
    "b4_iterative",
    "b8_hybrid_p2d3",
    "b8_hybrid_p4d1",
    "b8_iterative",
    "b16_hybrid_p2d7",
    "b16_hybrid_p4d3",
    "b16_hybrid_p8d1",
    "b16_iterative",
)
SUPPORTED_BUDGETS = (4, 8, 16)
SYSTEM_PROMPT = (
    "You are an adaptive compute router for a text-to-image system. Choose "
    "exactly one allowed action using the prompt and maximum visual-call "
    "budget. Never use fewer than four visual calls. Easy prompts may use B4; "
    "harder prompts may use B8 or B16. A bN_iterative action uses one root and "
    "N-1 sequential edits. A bN_hybrid_pXdY action uses X independent roots "
    "and Y refinements per root, for exactly X*(1+Y)=N visual calls. Return "
    "only the action ID."
)


def allowed_actions(max_budget: int) -> list[str]:
    if max_budget not in SUPPORTED_BUDGETS:
        raise ValueError(f"unsupported maximum budget: {max_budget}")
    return [action for action in ACTION_IDS if int(action[1:].split("_", 1)[0]) <= max_budget]


def routing_text(prompt: str, max_budget: int) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\nImage prompt: {prompt.strip()}\n"
        f"Maximum visual-call budget: {max_budget}\n"
        f"Allowed actions: {', '.join(allowed_actions(max_budget))}\nAction:"
    )


def action_shape(action):
    if action not in ACTION_IDS:
        raise ValueError(f"Unsupported router action: {action}")
    budget = int(action[1:].split("_", 1)[0])
    if action.endswith("_iterative"):
        return budget, 1, budget - 1
    roots, depth = map(int, re.search(r"_p(\d+)d(\d+)$", action).groups())
    if roots * (depth + 1) != budget:
        raise ValueError("Invalid action shape")
    return budget, roots, depth
