from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests


class MultimodalLLMClient:
    def __init__(self) -> None:
        # One client may serve independent breadth streams concurrently. A
        # shared last_call would attach another stream's usage/model receipt.
        self._call_state = threading.local()

    @property
    def last_call(self) -> dict[str, Any]:
        return getattr(self._call_state, "receipt", {})

    @last_call.setter
    def last_call(self, value: dict[str, Any]) -> None:
        self._call_state.receipt = value

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        raise NotImplementedError

    def health(self) -> bool:
        return True


class OpenAICompatibleChatClient(MultimodalLLMClient):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: int = 3600,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.options = dict(options or {})
        self.last_call: dict[str, Any] = {}

    def health(self) -> bool:
        root = self.base_url.removesuffix("/v1")
        try:
            response = requests.get(f"{root}/health", timeout=3)
            if response.status_code == 200:
                return True
            if response.status_code == 404:
                headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                response = requests.get(f"{self.base_url}/models", headers=headers, timeout=3)
                return response.status_code == 200 and self.model in {
                    row.get("id") for row in response.json().get("data", [])
                }
            return False
        except requests.RequestException:
            return False
        except (ValueError, TypeError, AttributeError):
            return False

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        self.last_call = {}
        content: str | list[dict[str, Any]]
        if image_path is None:
            content = user_prompt
        else:
            content = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url(image_path),
                        "detail": self.options.get("image_detail", "auto"),
                    },
                },
                {"type": "text", "text": user_prompt},
            ]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        payload["temperature"] = self.options.get("temperature", temperature)
        if payload["temperature"] is None:
            payload.pop("temperature")
        cap = self.options.get("max_output_tokens", max_tokens)
        payload["max_tokens"] = cap
        if self.options.get("reasoning_effort") is not None:
            payload["reasoning_effort"] = self.options["reasoning_effort"]
        if self.options.get("token_parameter") == "max_completion_tokens":
            payload.pop("max_tokens")
            payload["max_completion_tokens"] = cap
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "question_answers",
                    "strict": True,
                    "schema": response_schema,
                },
            }
        _add_extra_body(payload, self.options)
        body, receipt = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers,
            self.timeout,
        )
        self.last_call = receipt
        message = body["choices"][0]["message"]
        if message.get("refusal"):
            raise RuntimeError("Judge refused the request")
        if body["choices"][0].get("finish_reason") not in {None, "stop"}:
            raise RuntimeError("Judge response did not finish normally")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Judge returned no final text (possibly exhausted reasoning cap)")
        return text


    def yes_probability(self, *, question: str, image_path: Path) -> float:
        """P("yes") of a one-word answer without reasoning, from the first answer token's log-probabilities.

        Used to break ties between equally scored images. Needs a server that returns ``top_logprobs`` and
        accepts ``continue_final_message`` (vLLM): the assistant turn is started empty and continued, so the
        first generated token is the answer. ``options["confidence_template_kwargs"]`` (for example
        ``{"reasoning_effort": "none"}``) replaces the chat-template variables for this request.
        """
        template_kwargs = self.options.get(
            "confidence_template_kwargs", self.options.get("extra_body", {}).get("chat_template_kwargs")
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": CONFIDENCE_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
                        {"type": "text", "text": f"{question}\nAnswer yes or no."},
                    ],
                },
                {"role": "assistant", "content": ""},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 20,
            "add_generation_prompt": False,
            "continue_final_message": True,
            "skip_special_tokens": False,
        }
        if template_kwargs is not None:
            payload["chat_template_kwargs"] = template_kwargs
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body, _ = _post_json(f"{self.base_url}/chat/completions", payload, headers, self.timeout)
        try:
            top = body["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Server returned no token log-probabilities; confidence tie-break needs vLLM") from exc
        yes = _logsumexp([t["logprob"] for t in top if str(t.get("token", "")).strip().lower() == "yes"])
        no = _logsumexp([t["logprob"] for t in top if str(t.get("token", "")).strip().lower() == "no"])
        return 1.0 / (1.0 + math.exp(min(60.0, max(-60.0, no - yes))))


CONFIDENCE_SYSTEM = "You answer questions about an image. Reply with exactly one word: yes or no."


def _logsumexp(values: list[float]) -> float:
    if not values:
        return -math.inf
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


class OpenAIResponsesClient(OpenAICompatibleChatClient):
    """Responses API transport used by the held-out reasoning judges."""

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        self.last_call = {}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_prompt}]
        if image_path is not None:
            content.insert(
                0,
                {
                    "type": "input_image",
                    "image_url": image_data_url(image_path),
                    "detail": self.options.get("image_detail", "auto"),
                },
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": self.options.get("max_output_tokens", max_tokens),
            "store": False,
        }
        effort = self.options.get("reasoning_effort")
        if effort is not None:
            payload["reasoning"] = {"effort": effort}
        sampling = self.options.get("temperature", None if effort else temperature)
        if sampling is not None:
            payload["temperature"] = sampling
        if response_schema is not None:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "question_answers",
                    "strict": True,
                    "schema": response_schema,
                }
            }
        _add_extra_body(payload, self.options)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body, receipt = _post_json(f"{self.base_url}/responses", payload, headers, self.timeout)
        self.last_call = receipt
        if body.get("status") != "completed":
            raise RuntimeError("Responses request is incomplete or failed")
        parts = []
        for item in body.get("output", []):
            if item.get("type") != "message":
                continue
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    raise RuntimeError("Judge refused the request")
                if part.get("type") == "output_text":
                    parts.append(part["text"])
        if not parts:
            raise RuntimeError("Responses request returned no final text")
        return "".join(parts)


class GeminiChatClient(MultimodalLLMClient):
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        timeout: int = 3600,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.timeout = timeout
        self.options = dict(options or {})
        self.last_call: dict[str, Any] = {}

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("Gemini provider requires GEMINI_API_KEY or GOOGLE_API_KEY.")
        self.last_call = {}
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key, http_options={"timeout": self.timeout * 1000})
        parts: list[Any] = []
        if image_path is not None:
            parts.append(
                types.Part.from_bytes(
                    mime_type=mime_type(image_path),
                    data=image_path.read_bytes(),
                )
            )
        parts.append(types.Part.from_text(text=user_prompt))
        config: dict[str, Any] = {
            "system_instruction": system_prompt,
            "max_output_tokens": self.options.get("max_output_tokens", max_tokens),
        }
        sampling = self.options.get("temperature", temperature)
        if sampling is not None:
            config["temperature"] = sampling
        if response_schema is not None:
            config.update(response_mime_type="application/json", response_json_schema=response_schema)
        if "thinking_budget" in self.options:
            config["thinking_config"] = {"thinking_budget": self.options["thinking_budget"]}
        if "thinking_level" in self.options:
            config["thinking_config"] = {"thinking_level": self.options["thinking_level"]}
        started = time.monotonic()
        response = client.models.generate_content(
            model=self.model,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(**config),
        )
        self.last_call = {
            "model": self.model,
            "resolved_model": getattr(response, "model_version", None),
            "latency_sec": time.monotonic() - started,
            "usage": response.usage_metadata.model_dump(mode="json") if response.usage_metadata else {},
            "options": self.options,
        }
        candidates = response.candidates or []
        if not candidates or str(candidates[0].finish_reason).split(".")[-1] != "STOP":
            raise RuntimeError("Gemini returned an incomplete or blocked response")
        if not response.text:
            raise RuntimeError("Gemini returned no final text")
        return response.text


# Providers served by an OpenAI-compatible local server (vLLM, SGLang, ...).
LOCAL_PROVIDERS = frozenset(
    {"local_openai", "local", "qwen", "qwenvl", "qwen_vl", "qwen3_vl", "qwen3vl", "gemma", "glm", "vllm"}
)


def build_chat_client(
    *,
    provider: str,
    model: str,
    base_url: str | None,
    api_key_env: str | None,
    timeout: int,
    options: dict[str, Any] | None = None,
) -> MultimodalLLMClient:
    normalized = provider.lower().replace("-", "_")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if api_key_env and not api_key:
        raise ValueError(f"Configured API key environment variable is unset: {api_key_env}")
    if normalized in LOCAL_PROVIDERS:
        return OpenAICompatibleChatClient(
            base_url=base_url or "http://127.0.0.1:8010/v1",
            model=model,
            api_key=api_key,
            timeout=timeout,
            options=options,
        )
    if normalized in {"openai_responses", "responses"}:
        return OpenAIResponsesClient(
            base_url=base_url or "https://api.openai.com/v1",
            model=model,
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            timeout=timeout,
            options=options,
        )
    if normalized in {"openai", "gpt"}:
        return OpenAICompatibleChatClient(
            base_url=base_url or "https://api.openai.com/v1",
            model=model,
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            timeout=timeout,
            options=options,
        )
    if normalized == "gemini":
        return GeminiChatClient(model=model, api_key=api_key, timeout=timeout, options=options)
    raise ValueError(f"Unknown LLM/VLM provider: {provider}")


def image_data_url(path: Path) -> str:
    image_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type(path)};base64,{image_b64}"


def mime_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "image/png"


def _add_extra_body(payload: dict[str, Any], options: dict[str, Any]) -> None:
    extra = options.get("extra_body", {})
    allowed = {
        "top_p",
        "top_k",
        "presence_penalty",
        "repetition_penalty",
        "chat_template_kwargs",
        "seed",
        "service_tier",
    }
    if not isinstance(extra, dict) or set(extra) - allowed:
        raise ValueError("extra_body may contain only sampling, template, seed, and service_tier options")
    payload.update(extra)


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.monotonic()
    for attempt in range(4):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException:
            if attempt == 3:
                raise
        else:
            if response.status_code not in {408, 429, 500, 502, 503, 504} or attempt == 3:
                response.raise_for_status()
                body = response.json()
                return body, {
                    "model": payload["model"],
                    "resolved_model": body.get("model"),
                    "response_id": body.get("id"),
                    "usage": body.get("usage", {}),
                    "latency_sec": time.monotonic() - started,
                    "attempts": attempt + 1,
                    "request_sha256": hashlib.sha256(
                        json.dumps(payload, sort_keys=True).encode()
                    ).hexdigest(),
                }
        time.sleep(min(2**attempt, 8))
    raise RuntimeError("Request retries exhausted")
