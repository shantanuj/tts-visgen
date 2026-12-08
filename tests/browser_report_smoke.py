"""Check a generated comparison report: python tests/browser_report_smoke.py REPORT --output DIR."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from playwright.sync_api import sync_playwright


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def expected_frontier(points, x, y):
    def cost(point):
        return -point[x] if x == "throughput_per_hour" else point[x]

    return [p for p in points if not any(
        cost(q) <= cost(p) and q[y] >= p[y] and (cost(q) < cost(p) or q[y] > p[y])
        for q in points
    )]


def check(report, output):
    report = report.resolve()
    output.mkdir(parents=True, exist_ok=True)
    errors, network, checks = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: network.append(request.url) if request.url.startswith(("http://", "https://")) else None)
        page.goto(report.as_uri())
        data = page.locator("#report").evaluate("node => JSON.parse(node.textContent)")
        names = data.get("strategy_names", {})
        strategies = list(dict.fromkeys(point["strategy"] for point in data["points"]))
        legend = page.locator("#legend label").evaluate_all(
            "nodes => nodes.map(node => ({id: node.querySelector('input').value, name: node.querySelector('span').textContent}))"
        )
        if names:
            assert legend == [{"id": strategy, "name": names.get(strategy, strategy)} for strategy in strategies]
            first = page.locator("#legend input").first
            first.uncheck()
            assert strategies[0] not in page.locator("tbody td:first-child").evaluate_all(
                "nodes => nodes.map(node => node.dataset.strategy)"
            )
            first.check()
        judges = list(dict.fromkeys(point["judge"] for point in data["points"]))
        axes = page.locator("#x option").evaluate_all("nodes => nodes.map(node => node.value)")
        assert set(axes) == {
            "latency_mean_sec", "latency_p95_sec", "throughput_per_hour",
            "estimated_tflops", "visual_calls", "end_to_end_mean_sec",
        }, axes
        for judge in judges:
            page.locator("#judge").select_option(judge)
            rows = [point for point in data["points"] if point["judge"] == judge]
            assert page.locator("tbody tr").count() == len(rows)
            if names:
                for cell in page.locator("tbody td:first-child").all():
                    strategy = cell.get_attribute("data-strategy")
                    assert cell.inner_text() == names.get(strategy, strategy)
            for x in axes:
                page.locator("#x").select_option(x)
                for y in ("accuracy", "full_solve_rate"):
                    page.locator("#y").select_option(y)
                    points = [point for point in rows if finite(point.get(x)) and finite(point.get(y))]
                    assert page.locator("svg circle").count() == len(points), (judge, x, y)
                    frontier = expected_frontier(points, x, y)
                    assert page.locator("#frontierCount").inner_text() == f"{len(frontier)} Pareto points"
                    checks.append({"judge": judge, "x": x, "y": y, "points": len(points), "frontier": len(frontier)})
            budget = min(point["budget"] for point in rows)
            page.locator("#budget").fill(str(budget))
            page.locator("#budget").dispatch_event("input")
            assert page.locator("tbody tr").count() == sum(point["budget"] <= budget for point in rows)
            page.locator("#budget").fill(page.locator("#budget").get_attribute("max"))
            page.locator("#budget").dispatch_event("input")
            for selector, metric in (("#timeCap", "latency_p95_sec"), ("#flopsCap", "estimated_tflops")):
                values = [point[metric] for point in rows if finite(point.get(metric))]
                cap = min(values) if values else 1
                page.locator(selector).fill(str(cap))
                assert page.locator("tbody tr").count() == sum(finite(point.get(metric)) and point[metric] <= cap for point in rows)
                page.locator(selector).fill("")
        if judges:
            page.locator("#judge").select_option(judges[0])
        page.locator("#x").select_option("latency_mean_sec")
        page.locator("#y").select_option("accuracy")
        page.screenshot(path=str(output / "desktop.png"), full_page=True)
        with page.expect_download() as download:
            page.locator("#csv").click()
        assert download.value.suggested_filename == "tts-comparison.csv"
        download.value.save_as(output / "visible.csv")
        exported = list(csv.DictReader(io.StringIO((output / "visible.csv").read_text())))
        assert len(exported) == page.locator("tbody tr").count()
        if names:
            for point in exported:
                assert point["strategy"] in strategies
                assert point["strategy_name"] == names.get(point["strategy"], point["strategy"])
        if page.locator("svg").count():
            with page.expect_download() as download:
                page.locator("#svgExport").click()
            assert download.value.suggested_filename == "tts-pareto.svg"
            download.value.save_as(output / "frontier.svg")
            if names:
                import xml.etree.ElementTree as ET

                svg = ET.parse(output / "frontier.svg")
                labels = [node.text for node in svg.iter("{http://www.w3.org/2000/svg}text")]
                assert all(names.get(point["strategy"], point["strategy"]) in labels for point in exported)
        examples = data.get("examples") or []
        if examples:
            assert page.locator("#examples").is_visible()
            judge = page.locator("#judge").input_value()
            for index, example in enumerate(examples):
                page.locator("#exPrompt").select_option(str(index))
                keys = page.locator("#exBudget option").evaluate_all("nodes => nodes.map(node => node.value)")
                for key in keys:
                    page.locator("#exBudget").select_option(key)
                    expected = {
                        cell["strategy"]: cell for cell in example["cells"]
                        if (f"depth:{cell['sampler_depth_steps']}" if cell.get("sampler_depth_steps")
                            else f"budget:{cell['budget']}") == key
                    }
                    cards = page.locator("#exGrid .ex-card")
                    assert cards.count() == len(expected), (index, key)
                    for card in cards.all():
                        cell = expected[card.get_attribute("data-strategy")]
                        if cell["image"]:
                            assert card.locator("img").get_attribute("src").startswith("data:image/jpeg;base64,")
                        answers = cell["judges"].get(judge) or []
                        marks = card.locator(".ex-check").evaluate_all(
                            "nodes => nodes.map(node => node.classList.contains('yes') ? 1 : 0)"
                        )
                        assert marks == answers, (index, key, cell["strategy"])
            checks.append({"examples": len(examples)})
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(output / "mobile.png"), full_page=True)
        assert not errors, errors
        assert not network, network
        browser.close()
    receipt = {
        "status": "pass", "report": str(report), "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "axes_checked": checks, "js_errors": errors, "network_requests": network,
        "checks": ["desktop", "mobile", "budget/time/FLOP filters", "judge/axis switches", "frontier parity", "CSV/SVG exports", "composition labels and canonical strategy IDs", "example images and judge answers"],
    }
    (output / "BROWSER_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = check(args.report, args.output)
    print(json.dumps({"status": receipt["status"], "axis_checks": len(receipt["axes_checked"]), "receipt": str(args.output / "BROWSER_RECEIPT.json")}))
