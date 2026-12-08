from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

from .json_utils import write_image_from_b64, write_image_from_url
from .llm_clients import mime_type


class ImageBackend:
    supports_step_controls = True
    supports_exact_size = True

    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        raise NotImplementedError

    def edit(
        self,
        *,
        prompt: str,
        input_image_path: Path,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        raise NotImplementedError

    def health(self) -> dict[str, bool]:
        return {"generate": True, "edit": True}


class LocalImageBackend(ImageBackend):
    """Open-weight models (Qwen-Image, FLUX) behind OpenAI-style image endpoints.

    ``tt_eval_main/serving/serve_image.py`` serves one model per process; run one
    server for generation and one for editing. Images return base64-encoded, so
    client and server need no shared filesystem.
    """

    def __init__(
        self,
        *,
        t2i_base_url: str = "http://127.0.0.1:8008",
        i2i_base_url: str = "http://127.0.0.1:8009",
        t2i_model: str = "Qwen/Qwen-Image-2512",
        i2i_model: str = "Qwen/Qwen-Image-Edit-2511",
        timeout: int = 3600,
        t2i_guidance_scale: float | None = None,
        i2i_guidance_scale: float | None = None,
    ) -> None:
        self.t2i_guidance_scale = t2i_guidance_scale
        self.i2i_guidance_scale = i2i_guidance_scale
        self.t2i_base_url = t2i_base_url.rstrip("/")
        self.i2i_base_url = i2i_base_url.rstrip("/")
        self.t2i_model = t2i_model
        self.i2i_model = i2i_model
        self.timeout = timeout

    def health(self) -> dict[str, bool]:
        return {
            "generate": _healthy(self.t2i_base_url, self.t2i_model),
            "edit": _healthy(self.i2i_base_url, self.i2i_model),
        }

    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        payload = {
            "model": self.t2i_model,
            "prompt": prompt,
            "size": size,
            "n": 1,
            "response_format": "b64_json",
            "num_inference_steps": steps,
            "true_cfg_scale": true_cfg_scale,
            "seed": seed,
        }
        if self.t2i_guidance_scale is not None:
            payload["guidance_scale"] = self.t2i_guidance_scale
        response = requests.post(f"{self.t2i_base_url}/v1/images/generations", json=payload, timeout=self.timeout)
        return _write_image_response(response, output_path)

    def edit(
        self,
        *,
        prompt: str,
        input_image_path: Path,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        form = {
            "model": self.i2i_model,
            "prompt": prompt,
            "size": size,
            "n": "1",
            "response_format": "b64_json",
            "num_inference_steps": str(steps),
            "true_cfg_scale": str(true_cfg_scale),
            "seed": str(seed),
        }
        if self.i2i_guidance_scale is not None:
            form["guidance_scale"] = str(self.i2i_guidance_scale)
        with input_image_path.open("rb") as image_file:
            files = {"image": (input_image_path.name, image_file, mime_type(input_image_path))}
            response = requests.post(
                f"{self.i2i_base_url}/v1/images/edits", data=form, files=files, timeout=self.timeout
            )
        return _write_image_response(response, output_path)


class OpenAIImageBackend(ImageBackend):
    supports_step_controls = False

    def __init__(
        self,
        *,
        model: str = "gpt-image-1.5",
        api_key: str | None = None,
        timeout: int = 3600,
        edit_model: str | None = None,
        base_url: str | None = None,
        quality: str = "auto",
    ) -> None:
        self.model = model
        self.edit_model = edit_model or model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.quality = quality
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout

    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        response = requests.post(
            f"{self.base_url}/images/generations",
            headers=self._headers(),
            json={"model": self.model, "prompt": prompt, "size": size, "n": 1, "quality": self.quality},
            timeout=self.timeout,
        )
        return _write_image_response(response, output_path)

    def edit(
        self,
        *,
        prompt: str,
        input_image_path: Path,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        with input_image_path.open("rb") as image_file:
            response = requests.post(
                f"{self.base_url}/images/edits",
                headers={"Authorization": f"Bearer {self._require_key()}"},
                data={
                    "model": self.edit_model,
                    "prompt": prompt,
                    "size": size,
                    "n": "1",
                    "quality": self.quality,
                },
                files=[("image", (input_image_path.name, image_file, mime_type(input_image_path)))],
                timeout=self.timeout,
            )
        return _write_image_response(response, output_path)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
        }

    def _require_key(self) -> str:
        if not self.api_key:
            raise RuntimeError("OpenAI image backend requires OPENAI_API_KEY.")
        return self.api_key


class GeminiImageBackend(ImageBackend):
    supports_step_controls = False
    supports_exact_size = False

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash-image",
        api_key: str | None = None,
        edit_model: str | None = None,
        timeout: int = 3600,
    ) -> None:
        self.model = model
        self.edit_model = edit_model or model
        self.timeout = timeout
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        return self._call(prompt=prompt, output_path=output_path)

    def edit(
        self,
        *,
        prompt: str,
        input_image_path: Path,
        output_path: Path,
        size: str,
        steps: int,
        true_cfg_scale: float,
        seed: int,
    ) -> Path:
        return self._call(prompt=prompt, output_path=output_path, input_image_path=input_image_path)

    def _call(self, *, prompt: str, output_path: Path, input_image_path: Path | None = None) -> Path:
        if not self.api_key:
            raise RuntimeError("Gemini image backend requires GEMINI_API_KEY or GOOGLE_API_KEY.")
        from io import BytesIO

        from google import genai
        from PIL import Image

        client = genai.Client(api_key=self.api_key, http_options={"timeout": self.timeout * 1000})
        contents: list[Any] = [prompt]
        if input_image_path is not None:
            contents.append(Image.open(input_image_path))
        response = client.models.generate_content(
            model=self.edit_model if input_image_path else self.model,
            contents=contents,
            config={"response_modalities": ["TEXT", "IMAGE"]},
        )
        if not response.candidates or not response.candidates[0].content:
            raise RuntimeError("Gemini image request returned no candidates")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        for part in response.candidates[0].content.parts:
            if getattr(part, "inline_data", None) is not None:
                image = Image.open(BytesIO(part.inline_data.data))
                image.save(output_path)
                return output_path
        raise RuntimeError("Gemini image backend did not return image data.")


def build_image_backend(
    *,
    provider: str,
    t2i_base_url: str,
    i2i_base_url: str,
    t2i_model: str,
    i2i_model: str,
    image_model: str | None,
    api_key_env: str | None,
    timeout: int,
    image_edit_model: str | None = None,
    image_base_url: str | None = None,
    image_quality: str = "auto",
    t2i_guidance_scale: float | None = None,
    i2i_guidance_scale: float | None = None,
) -> ImageBackend:
    normalized = provider.lower().replace("-", "_")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if api_key_env and not api_key:
        raise ValueError(f"Configured API key environment variable is unset: {api_key_env}")
    if normalized in {"qwen", "flux", "local"}:
        return LocalImageBackend(
            t2i_base_url=t2i_base_url,
            i2i_base_url=i2i_base_url,
            t2i_model=t2i_model,
            i2i_model=i2i_model,
            timeout=timeout,
            t2i_guidance_scale=t2i_guidance_scale,
            i2i_guidance_scale=i2i_guidance_scale,
        )
    if normalized in {"openai", "gpt", "gpt_image", "gpt_image_1"}:
        return OpenAIImageBackend(
            model=image_model or IMAGE_PRESETS[PROVIDER_DEFAULT_PRESETS["openai"]]["image_model"],
            api_key=api_key,
            timeout=timeout,
            edit_model=image_edit_model,
            base_url=image_base_url,
            quality=image_quality,
        )
    if normalized in {"gemini", "google", "nano", "nanobanana", "nano_banana"}:
        return GeminiImageBackend(
            model=image_model or IMAGE_PRESETS[PROVIDER_DEFAULT_PRESETS["gemini"]]["image_model"],
            api_key=api_key,
            edit_model=image_edit_model,
            timeout=timeout,
        )
    raise ValueError(f"Unknown image provider: {provider}")


def _healthy(base_url: str, expected_model: str | None = None) -> bool:
    try:
        response = requests.get(f"{base_url.rstrip('/')}/health", timeout=3)
        if response.status_code != 200:
            return False
        try:
            payload = response.json()
        except ValueError:
            return True  # Some OpenAI-compatible servers return an empty health body.
        if isinstance(payload, dict):
            if payload.get("model_loaded") is False or payload.get("status") in {"loading", "error", "unhealthy"}:
                return False
            served = payload.get("served_model_name") or payload.get("model_name")
            if expected_model and served and expected_model not in {served, payload.get("model_name")}:
                raise ValueError(f"Image server {base_url} serves {served}, requested {expected_model}")
        return True
    except requests.RequestException:
        return False


def _write_image_response(response: requests.Response, output_path: Path) -> Path:
    if response.status_code >= 400:
        try:
            error_body = response.text[:500]
        except Exception:  # noqa: BLE001 - the status code is reported either way
            error_body = "(could not read body)"
        raise RuntimeError(f"Image API returned {response.status_code}: {error_body}")
    response.raise_for_status()
    payload = response.json()
    item = payload["data"][0]
    if item.get("b64_json"):
        return write_image_from_b64(item["b64_json"], output_path)
    if item.get("url"):
        return write_image_from_url(item["url"], output_path)
    raise RuntimeError(f"Image response did not include b64_json or url: {payload.keys()}")


# Presets select model IDs, not server weights. Launch matching servers separately.
# Unified models generate and edit with one set of weights, so one server serves both
# endpoints. "defaults" are the model card's settings; explicit runner flags override them.
# "fixed_steps": the checkpoint ships its own sampling schedule, so step counts cannot change.
# "guidance": distilled guidance scale sent with each generation (t2i) or edit (i2i) request.
IMAGE_PRESETS = {
    "qwen-image-2.1": {
        "provider": "qwen",
        "t2i_model": "Qwen/Qwen-Image-2.1",
        "i2i_model": "Qwen/Qwen-Image-2.1",
        "defaults": {"generation_steps": 40, "edit_steps": 40, "true_cfg_scale": 1.0},
    },
    "qwen-image-2.1-turbo": {
        "provider": "qwen",
        "t2i_model": "Qwen/Qwen-Image-2.1-Turbo",
        "i2i_model": "Qwen/Qwen-Image-2.1-Turbo",
        "defaults": {"generation_steps": 8, "edit_steps": 8, "true_cfg_scale": 1.0},
        "fixed_steps": 8,
    },
    "qwen-2512": {
        "provider": "qwen",
        "t2i_model": "Qwen/Qwen-Image-2512",
        "i2i_model": "Qwen/Qwen-Image-Edit-2511",
    },
    "qwen-original": {
        "provider": "qwen",
        "t2i_model": "Qwen/Qwen-Image",
        "i2i_model": "Qwen/Qwen-Image-Edit",
    },
    "flux-2-klein": {
        "provider": "flux",
        "t2i_model": "black-forest-labs/FLUX.2-klein-4B",
        "i2i_model": "black-forest-labs/FLUX.2-klein-4B",
        "defaults": {"generation_steps": 4, "edit_steps": 4, "true_cfg_scale": 1.0},
    },
    "flux-dev": {
        "provider": "flux",
        "t2i_model": "black-forest-labs/FLUX.1-dev",
        "i2i_model": "black-forest-labs/FLUX.1-Kontext-dev",
        # Guidance-distilled: no true CFG; distilled guidance 3.5 (generation) and 2.5 (Kontext editing).
        "defaults": {"generation_steps": 50, "edit_steps": 50, "true_cfg_scale": 1.0},
        "guidance": {"t2i": 3.5, "i2i": 2.5},
    },
    "gpt-image-2.6-flare": {"provider": "openai", "image_model": "gpt-image-2.6-flare"},
    "gpt-image-2.6-sunburst": {"provider": "openai", "image_model": "gpt-image-2.6-sunburst"},
    "gpt-image": {"provider": "openai", "image_model": "gpt-image-1.5"},
    "nano-banana-2": {"provider": "gemini", "image_model": "gemini-3.1-flash-image"},
    "gemini-image": {"provider": "gemini", "image_model": "gemini-2.5-flash-image"},
}
PROVIDER_DEFAULT_PRESETS = {
    "qwen": "qwen-image-2.1",
    "flux": "flux-2-klein",
    "openai": "gpt-image-2.6-flare",
    "gemini": "nano-banana-2",
}
RUNNER_IMAGE_DEFAULTS = {"generation_steps": 50, "edit_steps": 50, "true_cfg_scale": 5.0}
DEFAULT_T2I_BASE_URL = "http://127.0.0.1:8008"
DEFAULT_I2I_BASE_URL = "http://127.0.0.1:8009"


def resolve_image_settings(args) -> dict[str, Any]:
    aliases = {
        "local_qwen": "qwen",
        "qwen_image": "qwen",
        "gpt": "openai",
        "gpt_image": "openai",
        "gpt_image_1": "openai",
        "google": "gemini",
        "nano": "gemini",
        "nanobanana": "gemini",
        "nano_banana": "gemini",
        "flux_dev": "flux",
    }
    requested = (args.image_provider or "").lower().replace("-", "_")
    provider = aliases.get(requested, requested)
    if args.image_preset:
        preset = IMAGE_PRESETS[args.image_preset]
        if provider and provider != preset["provider"]:
            raise ValueError("image-provider conflicts with image-preset")
    else:
        provider = provider or "qwen"
        if provider not in PROVIDER_DEFAULT_PRESETS:
            raise ValueError(f"Unknown image provider: {provider}")
        preset = IMAGE_PRESETS[PROVIDER_DEFAULT_PRESETS[provider]]
    if preset["provider"] in {"qwen", "flux"} and (args.image_model or args.image_edit_model):
        raise ValueError("Local image backends use t2i-model/i2i-model overrides")
    if preset["provider"] in {"openai", "gemini"} and (args.t2i_model or args.i2i_model):
        raise ValueError("Hosted image backends use image-model/image-edit-model overrides")
    result = {"provider": preset["provider"]}
    for key in ("t2i_model", "i2i_model", "image_model"):
        result[key] = getattr(args, key) or preset.get(key)
    result["image_edit_model"] = args.image_edit_model or result["image_model"]
    custom_models = bool(args.t2i_model or args.i2i_model)
    result["defaults"] = {} if custom_models else dict(preset.get("defaults", {}))
    result["fixed_steps"] = None if custom_models else preset.get("fixed_steps")
    guidance = {} if custom_models else preset.get("guidance", {})
    result["t2i_guidance_scale"] = getattr(args, "t2i_guidance_scale", None)
    result["i2i_guidance_scale"] = getattr(args, "i2i_guidance_scale", None)
    if result["t2i_guidance_scale"] is None:
        result["t2i_guidance_scale"] = guidance.get("t2i")
    if result["i2i_guidance_scale"] is None:
        result["i2i_guidance_scale"] = guidance.get("i2i")
    result["unified"] = result["provider"] in {"qwen", "flux"} and result["t2i_model"] == result["i2i_model"]
    return result


def apply_image_defaults(args) -> None:
    """Fill unset step, guidance and URL flags from the image preset, then the runner defaults.

    Idempotent: flags that are already set are kept. A unified model is served by one
    process, so its edit URL defaults to the generation URL.
    """
    image = resolve_image_settings(args)
    for key, value in RUNNER_IMAGE_DEFAULTS.items():
        if getattr(args, key, None) is None:
            setattr(args, key, image["defaults"].get(key, value))
    if getattr(args, "t2i_base_url", None) is None:
        args.t2i_base_url = DEFAULT_T2I_BASE_URL
    if getattr(args, "i2i_base_url", None) is None:
        args.i2i_base_url = args.t2i_base_url if image["unified"] else DEFAULT_I2I_BASE_URL
    fixed = image["fixed_steps"]
    if fixed is not None:
        steps = {args.generation_steps, args.edit_steps}
        if steps != {fixed}:
            raise ValueError(f"{image['t2i_model']} runs a fixed {fixed}-step schedule; step flags must be {fixed}")


def image_step_controls(args) -> bool:
    """True when the backend honours per-call denoising-step counts (needed by sampler_depth)."""
    image = resolve_image_settings(args)
    return image["provider"] in {"qwen", "flux"} and image["fixed_steps"] is None
