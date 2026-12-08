"""Independent judge panels over frozen, already-selected images."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .components import QuestionVerifier
from .json_utils import write_json
from .llm_clients import build_chat_client

JUDGE_PROTOCOL = "atomic-visual-questions/v2"
JUDGE_SYSTEM = (
    "Evaluate the attached image against each numbered visual question independently. "
    "Answer yes only when the requested constraint is visibly satisfied; otherwise answer no. "
    "Return a JSON object mapping each question ID to exactly yes or no. "
    "Do not omit, invent, or rename question IDs. Do not include Markdown fences or commentary."
)


def load_questions(path: Path) -> list[str]:
    value = json.loads(path.read_text())
    questions = value.get("questions") if isinstance(value, dict) else value
    if (
        not isinstance(questions, list)
        or not questions
        or any(not isinstance(q, str) or not q.strip() for q in questions)
    ):
        raise ValueError(f"{path}: expected a nonempty list of question strings")
    return questions


class StructuredQuestionVerifier(QuestionVerifier):
    """Strict IDs prevent positional joins and missing answers becoming negative labels."""

    def verify(self, *, image_path: Path, prompt: str, questions: list[str]) -> dict[str, Any]:
        self.last_raw_response = None
        if not questions:
            raise ValueError("Cannot judge an empty question set")
        ids = [f"q{i:04d}" for i in range(len(questions))]
        schema = {
            "type": "object",
            "properties": {k: {"type": "string", "enum": ["yes", "no"]} for k in ids},
            "required": ids,
            "additionalProperties": False,
        }
        raw = self.vlm.chat(
            system_prompt=JUDGE_SYSTEM,
            user_prompt=json.dumps(dict(zip(ids, questions)), ensure_ascii=False),
            image_path=image_path,
            max_tokens=8192,
            temperature=0.0,
            response_schema=schema,
        )
        self.last_raw_response = raw
        try:

            def unique_keys(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError(f"Duplicate answer ID: {key}")
                    result[key] = value
                return result

            # Some local VLMs wrap otherwise valid JSON despite the instruction.
            # Accept only a whole-response fence; never extract a partial object
            # from commentary or repair its IDs/values.
            fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", raw, flags=re.DOTALL)
            answers = json.loads(fenced.group(1) if fenced else raw, object_pairs_hook=unique_keys)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError("Judge returned invalid JSON answers") from exc
        if (
            not isinstance(answers, dict)
            or set(answers) != set(ids)
            or any(value not in ("yes", "no") for value in answers.values())
        ):
            raise ValueError("Judge must return exactly one yes/no answer per question ID")
        checks = [
            {"question_id": k, "question": q, "answer": answers[k], "score": int(answers[k] == "yes")}
            for k, q in zip(ids, questions)
        ]
        return {
            "verifier": self.name,
            "protocol": JUDGE_PROTOCOL,
            "checks": checks,
            "mean_score": sum(c["score"] for c in checks) / len(checks),
            "satisfied": all(c["score"] == 1 for c in checks),
            "raw_response": raw,
            "call": dict(getattr(self.vlm, "last_call", {})),
        }


def validate_model_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError("Model configuration must be an object")
    allowed = {"name", "provider", "model", "base_url", "api_key_env", "options", "revision", "format"}
    if set(spec) - allowed:
        raise ValueError(f"Unknown model configuration fields: {sorted(set(spec) - allowed)}")
    for field in ("provider", "model"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise ValueError(f"Model configuration requires {field}")
    if spec.get("format", "structured") not in {"structured", "legacy"}:
        raise ValueError("Verifier format must be structured or legacy")
    options = spec.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("Model options must be an object")
    allowed_options = {
        "max_output_tokens",
        "temperature",
        "reasoning_effort",
        "image_detail",
        "token_parameter",
        "extra_body",
        "thinking_budget",
        "thinking_level",
        "confidence_template_kwargs",
    }
    if set(options) - allowed_options:
        raise ValueError(f"Unknown model options: {sorted(set(options) - allowed_options)}")
    if "confidence_template_kwargs" in options and not isinstance(options["confidence_template_kwargs"], dict):
        raise ValueError("confidence_template_kwargs must be an object")
    if "max_output_tokens" in options and (
        type(options["max_output_tokens"]) is not int or options["max_output_tokens"] < 1
    ):
        raise ValueError("max_output_tokens must be a positive integer")
    if options.get("image_detail", "auto") not in {"auto", "low", "high", "original"}:
        raise ValueError("Unsupported image_detail")
    return dict(spec)


def client_from_spec(spec: dict[str, Any], timeout: int):
    spec = validate_model_spec(spec)
    return build_chat_client(
        provider=spec["provider"],
        model=spec["model"],
        base_url=spec.get("base_url"),
        api_key_env=spec.get("api_key_env"),
        timeout=timeout,
        options=spec.get("options"),
    )


def load_panel(path: Path) -> tuple[list[dict[str, Any]], str]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or set(payload) - {"judges", "primary"}:
        raise ValueError("Judge panel must contain judges and optional primary")
    specs = payload.get("judges")
    if not isinstance(specs, list) or not specs:
        raise ValueError("Judge panel must contain at least one judge")
    names = []
    for spec in specs:
        validate_model_spec(spec)
        name = spec.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Judge names must be safe, nonempty file names")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("Judge names must be unique")
    primary = payload.get("primary", names[0])
    if primary not in names:
        raise ValueError("Primary judge is not in the panel")
    return specs, primary


class JudgePanel:
    def __init__(self, specs: list[dict[str, Any]], primary: str, timeout: int = 3600):
        self.specs = specs
        self.primary = primary
        self.verifiers = {}
        for spec in specs:
            client = client_from_spec(spec, timeout)
            cls = QuestionVerifier if spec.get("format") == "legacy" else StructuredQuestionVerifier
            self.verifiers[spec["name"]] = cls(client, name=spec["name"])

    def evaluate(
        self, *, image_path: Path, prompt: str, questions: list[str], output_dir: Path
    ) -> dict[str, Any]:
        image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        question_sha = hashlib.sha256(json.dumps(questions, ensure_ascii=False).encode()).hexdigest()
        results = {}
        for spec in self.specs:
            name = spec["name"]
            protocol = "legacy-question-lines/v2-exact" if spec.get("format") == "legacy" else JUDGE_PROTOCOL
            identity = {
                "image_sha256": image_sha,
                "questions_sha256": question_sha,
                "judge": spec,
                "protocol": protocol,
            }
            request_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            path = output_dir / f"{name}.json"
            if path.exists():
                prior = json.loads(path.read_text())
                if prior.get("request_id") != request_id:
                    raise ValueError(f"Existing judge result has a different image/questions/config: {path}")
                if prior.get("status") == "ok":
                    results[name] = prior
                    continue
            verifier = self.verifiers[name]
            record = {
                **identity,
                "request_id": request_id,
                "image_path": str(image_path.resolve()),
                "timestamp": datetime.now(UTC).isoformat(),
            }
            try:
                value = verifier.verify(image_path=image_path, prompt=prompt, questions=questions)
                # Legacy mode keeps its prompt, but incomplete parses are never scored.
                if any(c.get("rationale") == "unparsed" for c in value.get("checks", [])):
                    raise ValueError("Legacy judge has unparsed answers")
                record.update(value, status="ok")
            except Exception as exc:  # noqa: BLE001 - a judge failure is recorded, never scored
                record.update(
                    status="error",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    call=dict(getattr(verifier.vlm, "last_call", {})),
                    raw_response=getattr(verifier, "last_raw_response", None),
                )
            write_json(path, record)
            results[name] = record
        return results


def attach_judgments(summary: dict[str, Any], judgments: dict[str, Any], primary: str) -> None:
    summary.setdefault("selection_score", summary.get("final_score"))
    summary["judgments"] = judgments
    summary["primary_judge"] = primary
    result = judgments[primary]
    summary["final_score"] = result.get("mean_score") if result["status"] == "ok" else None
    summary["full_solve"] = result.get("satisfied") if result["status"] == "ok" else None
