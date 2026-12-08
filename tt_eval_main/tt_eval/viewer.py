"""Self-contained, offline Pareto explorer (no external scripts or uploads)."""

import base64
import io
import json
from pathlib import Path

from .strategy_names import strategy_display_names

EXAMPLE_PROMPTS = 8  # prompts shown in the examples panel
THUMBNAIL_PX = 256  # longest side of embedded example images


def _thumbnail(path):
    from PIL import Image

    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((THUMBNAIL_PX, THUMBNAIL_PX))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=82)
    except (OSError, ValueError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def example_outputs(records, max_prompts=EXAMPLE_PROMPTS):
    """Selected images and per-question judge answers, for the prompts where strategies differ most.

    Prompts are ranked by the spread of the primary judge's scores across strategies and budgets (ties keep plan
    order), so the panel opens on cases that show how strategies differ rather than ones every strategy solved.
    """
    order, by_prompt = [], {}
    for record in records:
        summary = record.get("summary") or {}
        if record.get("status") not in ("ok", "judge_error") or not summary.get("final_image"):
            continue
        if record["prompt_id"] not in by_prompt:
            order.append(record["prompt_id"])
            by_prompt[record["prompt_id"]] = []
        by_prompt[record["prompt_id"]].append(record)
    def spread(prompt_id):
        scores = []
        for record in by_prompt[prompt_id]:
            summary = record["summary"]
            judgment = (summary.get("judgments") or {}).get(summary.get("primary_judge")) or {}
            if judgment.get("status") == "ok":
                scores.append(judgment["mean_score"])
        return max(scores) - min(scores) if scores else 0.0

    ranked = sorted(order, key=lambda prompt_id: -spread(prompt_id))
    examples = []
    for prompt_id in ranked[:max_prompts]:
        rows = by_prompt[prompt_id]
        seed = min(r["seed"] for r in rows)
        cells, questions = [], None
        for record in rows:
            if record["seed"] != seed:
                continue
            summary = record["summary"]
            judges = {}
            for judge, result in (summary.get("judgments") or {}).items():
                if result.get("status") != "ok":
                    judges[judge] = None
                    continue
                checks = result.get("checks") or []
                questions = questions or [c["question"] for c in checks]
                judges[judge] = [c["score"] for c in checks]
            cells.append(
                {
                    "strategy": record["strategy"],
                    "budget": record["budget"],
                    "sampler_depth_steps": record.get("sampler_depth_steps"),
                    "image": _thumbnail(summary["final_image"]),
                    "judges": judges,
                }
            )
        examples.append(
            {
                "prompt_id": prompt_id,
                "prompt": rows[0].get("prompt", prompt_id),
                "seed": seed,
                "questions": questions or rows[0].get("questions") or [],
                "cells": cells,
            }
        )
    return examples


def write_viewer(path: Path, report):
    presentation = {k: v for k, v in report.items() if k != "records"}
    presentation["strategy_names"] = {
        **report.get("strategy_names", {}),
        **strategy_display_names(),
    }
    presentation["examples"] = example_outputs(report.get("records") or [])
    data = json.dumps(presentation, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("viewer.html").read_text()
    path.write_text(template.replace("__REPORT_DATA__", data), encoding="utf-8")
