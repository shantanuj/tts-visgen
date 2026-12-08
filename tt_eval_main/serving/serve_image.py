#!/usr/bin/env python
"""Serve one open-weight image model behind OpenAI-style image endpoints.

Supported models (diffusers):
  generation and editing (one model): Qwen/Qwen-Image-2.1, Qwen/Qwen-Image-2.1-Turbo,
                                      black-forest-labs/FLUX.2-klein-4B
  generation: Qwen/Qwen-Image-2512, Qwen/Qwen-Image, black-forest-labs/FLUX.1-dev
  editing:    Qwen/Qwen-Image-Edit-2511, Qwen/Qwen-Image-Edit, black-forest-labs/FLUX.1-Kontext-dev

Endpoints:
  GET  /health
  POST /v1/images/generations  JSON: model, prompt, size, num_inference_steps, true_cfg_scale, seed
  POST /v1/images/edits        multipart: image file + the same fields
Both return {"data": [{"b64_json": ...}]}. Requests are processed one at a time.

Examples:
  CUDA_VISIBLE_DEVICES=0 python -m tt_eval_main.serving.serve_image --model Qwen/Qwen-Image-2.1 --port 8008
  CUDA_VISIBLE_DEVICES=0 python -m tt_eval_main.serving.serve_image --model black-forest-labs/FLUX.2-klein-4B \
      --guidance-scale 1.0 --port 8008
  CUDA_VISIBLE_DEVICES=0 python -m tt_eval_main.serving.serve_image --model Qwen/Qwen-Image-2512 --port 8008
  CUDA_VISIBLE_DEVICES=1 python -m tt_eval_main.serving.serve_image --model Qwen/Qwen-Image-Edit-2511 --port 8009
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import inspect
import io
import sys
import threading
import time
import traceback

from flask import Flask, jsonify, request
from PIL import Image

app = Flask(__name__)
state: dict = {"pipe": None, "args": None, "tasks": set(), "params": set()}
lock = threading.Lock()
# Pipelines that generate without an input image and edit with one.
UNIFIED_PIPELINES = {"QwenImage21Pipeline", "Flux2KleinPipeline", "Flux2Pipeline"}


def _served_name() -> str:
    args = state["args"]
    return args.served_model_name or args.model


def load(args) -> None:
    import torch
    from diffusers import DiffusionPipeline

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    print(f"Loading {args.model} ({args.dtype}, device_map={args.device_map})", flush=True)
    pipe = DiffusionPipeline.from_pretrained(
        args.model, torch_dtype=dtype, device_map=None if args.device_map == "none" else args.device_map
    )
    if args.device_map == "none":
        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    params = set(inspect.signature(pipe.__call__).parameters)
    if args.task == "auto":
        if type(pipe).__name__ in UNIFIED_PIPELINES:
            tasks = {"generate", "edit"}
        else:
            tasks = {"edit"} if "image" in params else {"generate"}
    else:
        tasks = {"generate", "edit"} if args.task == "both" else {args.task}
    if "edit" in tasks and "image" not in params:
        raise ValueError(f"{type(pipe).__name__} takes no input image, so it cannot edit")
    state.update(pipe=pipe, params=params, tasks=tasks)
    print(f"Loaded {type(pipe).__name__} ({_task_label()})", flush=True)


def _task_label() -> str:
    tasks = state["tasks"]
    return "both" if len(tasks) == 2 else next(iter(tasks))


@contextlib.contextmanager
def condition_at_output_size(pipe, width: int, height: int):
    """Encode an edit's input image at the output size, as in the paper and the cost profiles.

    The Qwen-Image-Edit pipelines resize the input image to about 1024x1024 before encoding it, which roughly
    triples the transformer FLOPs of a 512x512 edit. Their resize targets come from the module function
    calculate_dimensions(1024 * 1024, ratio); while this context is active, that target becomes width x height.
    """
    module = sys.modules.get(type(pipe).__module__)
    original = getattr(module, "calculate_dimensions", None)
    if original is None or not type(pipe).__name__.startswith("QwenImageEdit"):
        yield
        return

    def at_output_size(target_area, ratio):
        return original(width * height if target_area == 1024 * 1024 else target_area, ratio)

    module.calculate_dimensions = at_output_size
    try:
        yield
    finally:
        module.calculate_dimensions = original


def _size(value) -> tuple[int, int]:
    if not value or value == "auto":
        return state["args"].width, state["args"].height
    width, height = str(value).lower().split("x", 1)
    return int(width), int(height)


def _run(fields: dict, image: Image.Image | None):
    import torch

    args = state["args"]
    if fields.get("model") and fields["model"] not in {_served_name(), args.model}:
        return jsonify({"error": f"Requested model is not served here: {_served_name()}"}), 400
    prompt = fields.get("prompt") or ""
    if not prompt:
        return jsonify({"error": "missing prompt"}), 400
    task = "generate" if image is None else "edit"
    if task not in state["tasks"]:
        expected = "/v1/images/edits" if task == "generate" else "/v1/images/generations"
        return jsonify({"error": f"This server hosts {args.model}; use {expected}"}), 400
    width, height = _size(fields.get("size"))
    steps = int(fields.get("num_inference_steps") or args.steps)
    seed = int(fields.get("seed") if fields.get("seed") is not None else args.seed)
    kwargs = {
        "prompt": prompt,
        "negative_prompt": fields.get("negative_prompt", args.negative_prompt),
        "num_inference_steps": steps,
        "true_cfg_scale": float(fields.get("true_cfg_scale") or args.true_cfg_scale),
        "width": width,
        "height": height,
        "max_sequence_length": args.max_sequence_length,
        "generator": torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed),
        "_auto_resize": False,  # FLUX.1-Kontext: keep the requested conditioning size
        "max_area": width * height,  # FLUX.1-Kontext rescales the output to 1024x1024 by default
        "output_resolution": round((width * height) ** 0.5),  # Qwen-Image-2.1: input-image size for edits
    }
    guidance = fields.get("guidance_scale")
    if guidance is None:
        guidance = args.guidance_scale
    if guidance is not None:
        kwargs["guidance_scale"] = float(guidance)
    if image is not None:
        kwargs["image"] = image.convert("RGB").resize((width, height), Image.LANCZOS)
    kwargs = {key: value for key, value in kwargs.items() if key in state["params"]}
    started = time.time()
    with lock, torch.inference_mode(), condition_at_output_size(state["pipe"], width, height):
        output = state["pipe"](**kwargs).images[0]
    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    return jsonify(
        {
            "created": int(time.time()),
            "model": _served_name(),
            "data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode()}],
            "seed": seed,
            "num_inference_steps": steps,
            "elapsed_sec": round(time.time() - started, 3),
        }
    )


@app.route("/health", methods=["GET"])
def health():
    loaded = state["pipe"] is not None
    return jsonify(
        {
            "status": "healthy" if loaded else "loading",
            "model_loaded": loaded,
            "model_name": state["args"].model if state["args"] else None,
            "served_model_name": _served_name() if state["args"] else None,
            "task": _task_label() if loaded else None,
        }
    )


@app.route("/v1/images/generations", methods=["POST"])
def generations():
    if state["pipe"] is None:
        return jsonify({"error": "model is still loading"}), 503
    try:
        return _run(request.get_json(force=True), None)
    except Exception as exc:  # noqa: BLE001 - any failure becomes a 500 response
        traceback.print_exc()
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.route("/v1/images/edits", methods=["POST"])
def edits():
    if state["pipe"] is None:
        return jsonify({"error": "model is still loading"}), 503
    if "image" not in request.files:
        return jsonify({"error": "missing image file"}), 400
    try:
        image = Image.open(request.files["image"].stream)
        image.load()
        return _run(request.form.to_dict(), image)
    except Exception as exc:  # noqa: BLE001 - any failure becomes a 500 response
        traceback.print_exc()
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local snapshot path.")
    parser.add_argument("--served-model-name", help="Model ID clients send when --model is a local path.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device-map", default="balanced", choices=["balanced", "cuda", "none"])
    parser.add_argument("--width", type=int, default=512, help="Default output width.")
    parser.add_argument("--height", type=int, default=512, help="Default output height.")
    parser.add_argument("--steps", type=int, default=50, help="Default denoising steps.")
    parser.add_argument("--true-cfg-scale", type=float, default=5.0, help="Default true CFG scale.")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Default distilled guidance scale (e.g. 1.0 for FLUX.2-klein); unset keeps the pipeline default.",
    )
    parser.add_argument(
        "--task",
        default="auto",
        choices=["auto", "generate", "edit", "both"],
        help="Endpoints to serve; auto serves both for unified models (Qwen-Image-2.1, FLUX.2).",
    )
    parser.add_argument("--negative-prompt", default=" ", help="Negative prompt used for true CFG.")
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    state["args"] = args
    load(args)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
