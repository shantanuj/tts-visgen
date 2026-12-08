from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .json_utils import coerce_string_list, parse_json_list, parse_json_object
from .llm_clients import MultimodalLLMClient
from .templates import (
    FEEDBACK_SYSTEM,
    FEEDBACK_USER,
    PLANNER_SYSTEM,
    PLANNER_USER,
    QUESTION_BREAKDOWN_SYSTEM,
    QUESTION_BREAKDOWN_USER,
    VERIFIER_SYSTEM,
    VERIFIER_USER,
)

ACTION_WORDS = ("CONTINUE", "FRESH_START", "STOP")


class QuestionGenerator:
    def __init__(self, llm: MultimodalLLMClient) -> None:
        self.llm = llm

    def generate(self, prompt: str) -> dict[str, Any]:
        raw = self.llm.chat(
            system_prompt=QUESTION_BREAKDOWN_SYSTEM,
            user_prompt=QUESTION_BREAKDOWN_USER.format(prompt=prompt),
            max_tokens=1024,
            temperature=0.0,
        )
        payload = parse_json_object(raw)
        questions = coerce_string_list(payload.get("questions"))
        if not questions:
            questions = [str(item).strip() for item in parse_json_list(raw) if str(item).strip()]
        if not questions:
            questions = [f"Does the image satisfy this prompt: {prompt}?"]
        return {"questions": questions, "raw_response": raw}


class Planner:
    def __init__(self, llm: MultimodalLLMClient) -> None:
        self.llm = llm

    def plan_exact(self, prompt: str, exact_steps: int) -> dict[str, Any]:
        if exact_steps < 1:
            raise ValueError("Construction plan must contain at least one step")
        raw = self.llm.chat(
            system_prompt=PLANNER_SYSTEM,
            user_prompt=PLANNER_USER.format(prompt=prompt, max_steps=exact_steps)
            + f"\nReturn exactly {exact_steps} nonempty construction steps. Do not add refinement steps.",
            max_tokens=4096, temperature=0.0,
        )
        steps = _extract_plan_steps(parse_json_object(raw))
        if len(steps) != exact_steps:
            raise ValueError(f"Expected exactly {exact_steps} construction steps; got {len(steps)}")
        return {"steps": steps, "raw_response": raw}

    def plan(self, prompt: str, max_steps: int) -> dict[str, Any]:
        raw = self.llm.chat(
            system_prompt=PLANNER_SYSTEM,
            user_prompt=PLANNER_USER.format(prompt=prompt, max_steps=max_steps),
            max_tokens=1536,
            temperature=0.0,
        )
        payload = parse_json_object(raw)
        steps = _extract_plan_steps(payload)
        if not steps:
            steps = [prompt]
        if max_steps > 1 and len(steps) == 1:
            steps.append(
                "Add or correct remaining required objects, attributes, counts, text, and "
                "spatial relationships while preserving the composition."
            )
        return {"steps": steps[:max_steps], "raw_response": raw}


class QuestionVerifier:
    """Ask the VLM question-by-question with the rating template that matches
    the original paper experiments. Parses ``<Question>: <yes/no>`` lines."""

    def __init__(self, vlm: MultimodalLLMClient, *, name: str) -> None:
        self.vlm = vlm
        self.name = name

    def verify(self, *, image_path: Path, prompt: str, questions: list[str]) -> dict[str, Any]:
        self.last_raw_response = None
        # Verifier sees only the questions, one per line (matches original).
        questions_str = "\n".join(f"{q}" for q in questions)
        raw = self.vlm.chat(
            system_prompt=VERIFIER_SYSTEM,
            user_prompt=VERIFIER_USER.format(questions=questions_str),
            image_path=image_path,
            max_tokens=1024,
            temperature=0.0,
        )
        self.last_raw_response = raw
        checks = _parse_yes_no_response(raw, questions)
        mean_score = (
            sum(int(c.get("score", 0)) for c in checks) / len(checks) if checks else 0.0
        )
        satisfied = all(int(c.get("score", 0)) == 1 for c in checks) if checks else False
        return {
            "verifier": self.name,
            "image_path": str(image_path),
            "checks": checks,
            "mean_score": mean_score,
            "satisfied": satisfied,
            "raw_response": raw,
        }


class FeedbackProvider:
    """Request the next action (CONTINUE/BACKTRACK/FRESH_START/STOP) and edit
    prompt, using the original critic template with a verifier-scores block
    matching the original image-generation utility behavior.
    """

    def __init__(self, vlm: MultimodalLLMClient, *, name: str) -> None:
        self.vlm = vlm
        self.name = name

    def propose(
        self,
        *,
        image_path: Path,
        prompt: str,
        verification: dict[str, Any],
        prompt_history: list[str],
        step_index: int,
        max_steps: int,
    ) -> dict[str, Any]:
        edit_steps_prompt = _build_edit_steps_prompt(step_index, max_steps)
        with_image_prompt = (
            "previously generated image along with verifier scores (sometimes verifier "
            "can be wrong for attribute counts questions)"
        )
        following_inputs_str = (
            "- Your previously proposed step prompts\n"
            "- The most recently generated image (which is attached for your reference) "
            "along with verifier scores (sometimes verifier can be wrong for attribute "
            "counts questions)"
        )
        system_prompt = FEEDBACK_SYSTEM.format(
            with_image_prompt=with_image_prompt,
            following_inputs_str=following_inputs_str,
            edit_steps_prompt=edit_steps_prompt,
        )
        user_prompt = FEEDBACK_USER.format(
            complex_prompt=prompt,
            step_prompts_history=_format_step_history(prompt_history),
            verifier_scores=_format_verifier_scores(verification.get("checks") or []),
            edit_steps_prompt=edit_steps_prompt,
        )
        raw = self.vlm.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
            max_tokens=1024,
            temperature=0.0,
        )
        action, edit_prompt = _parse_action_and_prompt(raw)
        if action not in ACTION_WORDS:
            action = "STOP" if verification.get("satisfied") else "CONTINUE"
        if action == "CONTINUE" and not edit_prompt:
            edit_prompt = _fallback_edit_prompt(prompt, verification)
        return {
            "feedback_provider": self.name,
            "action": action,
            "edit_prompt": edit_prompt,
            "missing_or_wrong": [],
            "notes": "",
            "raw_response": raw,
        }


# ---- Helpers ----


def _extract_plan_steps(payload: dict[str, Any]) -> list[str]:
    raw_steps = payload.get("steps", [])
    steps: list[str] = []
    if isinstance(raw_steps, list):
        for item in raw_steps:
            if isinstance(item, dict):
                text = str(item.get("prompt") or item.get("step") or item.get("instruction") or "").strip()
            else:
                text = str(item).strip()
            if text:
                steps.append(text)
    return steps


def _parse_yes_no_response(raw: str, questions: list[str]) -> list[dict[str, Any]]:
    """Join legacy answers by exact question text, never by their position."""
    if not questions or len(set(questions)) != len(questions):
        raise ValueError("Legacy verification requires nonempty, unique questions; use structured IDs otherwise")
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
    by_q: dict[str, dict[str, Any]] = {}
    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        while line.startswith(("-", "*", "•")):
            line = line[1:].strip()
        if ":" not in line:
            continue
        q, a = line.rsplit(":", 1)
        answer = a.strip().lower()
        if answer in {"yes", "true", "1"}:
            score = 1
            norm = "yes"
        elif answer in {"no", "false", "0"}:
            score = 0
            norm = "no"
        else:
            continue
        q = q.strip()
        if q not in questions or q in by_q:
            raise ValueError(f"Unknown or duplicate legacy question: {q}")
        by_q[q] = {"question": q, "answer": norm, "score": score, "rationale": ""}
    if set(by_q) != set(questions):
        raise ValueError("Legacy judge must answer every question exactly once")
    return [by_q[q] for q in questions]


def _parse_action_and_prompt(raw: str) -> tuple[str, str]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
    action = ""
    prompt = ""
    m_action = re.search(r"^\s*Action\s*:\s*(.+?)\s*$", cleaned, re.IGNORECASE | re.MULTILINE)
    if m_action:
        candidate = m_action.group(1).strip()
        for word in ACTION_WORDS:
            if word.lower() in candidate.lower():
                action = word
                break
    m_prompt = re.search(
        r"^\s*Prompt\s*:\s*(.+?)(?=^\s*\w+\s*:|\Z)",
        cleaned,
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if m_prompt:
        prompt = m_prompt.group(1).strip()
    return action, prompt


def _format_step_history(prompts: list[str]) -> str:
    out = ""
    for step_num, step_prompt in enumerate(prompts):
        out += f"\tStep {step_num + 1}: {step_prompt}\n"
    return out


def _format_verifier_scores(checks: list[dict[str, Any]]) -> str:
    out = ""
    scores = []
    for c in checks:
        q = c.get("question", "")
        s = int(c.get("score", 0))
        if not q:
            continue
        out += f"\t {q}: {s}\n"
        scores.append(s)
    if scores:
        mean = sum(scores) / len(scores)
        out += f"\t Cumulative mean binary score: {mean:.3f}\n"
    return out


def _build_edit_steps_prompt(num_steps_completed: int, num_max_edit_steps: int) -> str:
    step_number = num_steps_completed + 1  # 1-based
    remaining = num_max_edit_steps - step_number
    if remaining <= 0:
        return (
            "This is the last step of image editing. Decide the next step prompt "
            "accordingly to complete the entire task."
        )
    return (
        f"The maximum number of editing steps is {num_max_edit_steps}. This is step "
        f"{step_number} of image editing and you will have {remaining} steps left "
        f"to complete the task. Decide the next step prompt accordingly."
    )


def _fallback_edit_prompt(prompt: str, verification: dict[str, Any]) -> str:
    failed = [item["question"] for item in verification.get("checks", []) if item.get("score", 0) < 1]
    if not failed:
        return f"Improve the image so it fully satisfies: {prompt}"
    return (
        "Fix the image to satisfy these missing constraints while preserving correct "
        "content: " + "; ".join(failed)
    )
