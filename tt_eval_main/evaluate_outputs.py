#!/usr/bin/env python3
"""Judge existing selected outputs without invoking generation or changing selections."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_eval_main.tt_eval.evaluation import JudgePanel, attach_judgments, load_panel, load_questions
from tt_eval_main.tt_eval.json_utils import write_json
from tt_eval_main.tt_eval.telemetry import Recorder, summarize


def evaluate(summary_path: Path, panel: JudgePanel, output_dir: Path, questions=None):
    target = output_dir / "summary.json"
    if target.resolve() == summary_path.resolve():
        raise ValueError("Choose a separate evaluation directory to preserve the source summary")
    source = json.loads(summary_path.read_text())
    questions = questions or source.get("final_questions") or source["questions"]
    if not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError("Evaluation needs nonempty question strings")
    summaries = source.get("strategies") or source.get("completed")
    if not isinstance(summaries, list) or not summaries:
        raise ValueError("Expected a runner summary with selected strategies")
    for item in summaries:
        image = Path(item["final_image"])
        if not image.exists():
            candidate = summary_path.parent / image
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Cannot locate selected image: {image}; retain the original run tree"
                )
            image = candidate
        name = item["strategy"]
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Invalid strategy name")
        recorder = Recorder()
        originals = {key: verifier.vlm for key, verifier in panel.verifiers.items()}
        for spec in panel.specs:
            panel.verifiers[spec["name"]].vlm = recorder.wrap(
                originals[spec["name"]], "judge:" + spec["name"], spec["model"]
            )
        started = time.monotonic()
        try:
            judgments = panel.evaluate(
                image_path=image,
                prompt=source["prompt"],
                questions=questions,
                output_dir=output_dir / name / "judges",
            )
        finally:
            for key, client in originals.items():
                panel.verifiers[key].vlm = client
        item["evaluation_seconds"] = time.monotonic() - started
        item["evaluation_pass_seconds"] = item["evaluation_seconds"]
        item["evaluation_pass_count"] = 1
        item["evaluation_timing_scope"] = "this evaluation pass only"
        item["evaluation_telemetry"] = summarize(recorder.events, source.get("cost_profile"))
        item["evaluation_source"] = "rejudge_frozen_selection"
        item["end_to_end_seconds"] = (
            source.get("setup_seconds", 0) + item.get("elapsed_sec", 0) + item["evaluation_seconds"]
        )
        attach_judgments(item, judgments, panel.primary)
    source.setdefault("resolved_models", {})["judges"] = panel.specs
    source["resolved_models"]["final_verifier"] = next(s for s in panel.specs if s["name"] == panel.primary)
    # Original generation settings remain provenance, but the old final-judge flags do not.
    for key in list(source.get("providers", {})):
        if key.startswith("final_verifier_"):
            del source["providers"][key]
    source.update(
        strategies=summaries,
        final_questions=questions,
        primary_judge=panel.primary,
        source_summary=str(summary_path.resolve()),
        evaluation_source="rejudge_frozen_selection",
        end_to_end_scope="original generation/setup plus this evaluation pass; cached judgments incur no new model calls",
        evaluation_status="ok"
        if all(j["status"] == "ok" for s in summaries for j in s["judgments"].values())
        else "partial_error",
    )
    successful = [s for s in summaries if s["final_score"] is not None]
    best = max(successful, key=lambda s: s["final_score"]) if successful else None
    source.update(
        best_strategy=best["strategy"] if best else None,
        best_final_score=best["final_score"] if best else None,
        best_final_image=best["final_image"] if best else None,
    )
    write_json(target, source)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--judges-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--questions-json", type=Path)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    specs, primary = load_panel(args.judges_config)
    result = evaluate(
        args.summary,
        JudgePanel(specs, primary, args.timeout),
        args.output_dir,
        load_questions(args.questions_json) if args.questions_json else None,
    )
    print(
        json.dumps({"summary": str(args.output_dir / "summary.json"), "status": result["evaluation_status"]})
    )
    if result["evaluation_status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
