#!/usr/bin/env python3
"""Prepare prompts, plan/run a budgeted comparison, or rebuild its Pareto report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_eval_main.tt_eval.comparison import load_config, plan, read_prompts, run_plan, write_report
from tt_eval_main.tt_eval.json_utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument("--prompts", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "run":
            cmd.add_argument("--max-sweep-seconds", type=float)
            cmd.add_argument("--retry-failed", action="store_true")
    report = commands.add_parser("report")
    report.add_argument("--output", type=Path, required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--prompts", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument(
        "--question-model-config", type=Path, required=True, help="Single model specification JSON"
    )
    args = parser.parse_args()
    if args.command == "prepare":
        from tt_eval_main.tt_eval.components import QuestionGenerator
        from tt_eval_main.tt_eval.evaluation import client_from_spec

        if args.output.exists():
            raise ValueError("Output already exists")
        spec = json.loads(args.question_model_config.read_text())
        gen = QuestionGenerator(client_from_spec(spec, 3600))
        rows = []
        for line in args.prompts.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("questions"):
                generated = gen.generate(row["prompt"])
                row["questions"] = generated["questions"]
                row["question_generation"] = {**generated, "model": spec}
            rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        read_prompts(args.output)
        print(args.output)
        return
    if args.command == "report":
        manifest = json.loads((args.output / "plan.json").read_text())
        result = write_report(args.output, manifest)
    else:
        manifest = plan(load_config(args.config), read_prompts(args.prompts))
        if args.command == "plan":
            write_json(args.output, manifest)
            print(
                json.dumps(
                    {
                        "plan": str(args.output),
                        "cells": len(manifest["cells"]),
                        "skipped": len(manifest["skipped"]),
                    }
                )
            )
            return
        result = run_plan(manifest, args.output, args.max_sweep_seconds, args.retry_failed)
    print(
        json.dumps(
            {
                "report": str(args.output / "comparison.html"),
                "recorded": result["recorded_cells"],
                "planned": result["planned_cells"],
                "errors": result["failed_cells"],
            }
        )
    )
    if result["failed_cells"] or result["recorded_cells"] < result["planned_cells"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
