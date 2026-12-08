import copy
import json
import tempfile
import unittest
from pathlib import Path

from tt_eval_main.tt_eval.viewer import write_viewer


class ViewerNamesTests(unittest.TestCase):
    def test_old_reports_gain_readable_names_without_mutating_recorded_data(self):
        report = {
            "label": "Historical <report>",
            "points": [{"strategy": "parallel_iterative", "budget": 4}],
            "records": [{"strategy": "parallel_iterative", "private_trace": "omitted"}],
            "strategy_names": {"custom": "My strategy", "parallel_iterative": "Old name"},
        }
        before = copy.deepcopy(report)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.html"
            write_viewer(path, report)
            html = path.read_text()
        embedded = html.split('<script id="report" type="application/json">', 1)[1].split("</script>", 1)[0]
        rendered = json.loads(embedded)
        self.assertEqual(rendered["points"], before["points"])
        self.assertEqual(rendered["strategy_names"]["parallel_iterative"], "parallel(iterative_refinement)")
        self.assertEqual(rendered["strategy_names"]["custom"], "My strategy")
        self.assertNotIn("records", rendered)
        self.assertNotIn("<report>", embedded)
        self.assertEqual(report, before)

    def test_examples_embed_thumbnails_and_rank_prompts_by_disagreement(self):
        from PIL import Image

        from tt_eval_main.tt_eval.viewer import example_outputs

        def record(directory, prompt_id, strategy, answers):
            image = Path(directory) / f"{prompt_id}_{strategy}.png"
            Image.new("RGB", (512, 512), (40, 90, 160)).save(image)
            checks = [{"question": f"q{i}", "answer": "yes" if a else "no", "score": a} for i, a in enumerate(answers)]
            judgment = {"status": "ok", "checks": checks, "mean_score": sum(answers) / len(answers)}
            return {
                "prompt_id": prompt_id, "prompt": prompt_id, "seed": 42, "strategy": strategy, "budget": 4,
                "status": "ok", "questions": ["q0", "q1"],
                "summary": {"final_image": str(image), "judgments": {"j": judgment}, "primary_judge": "j"},
            }

        with tempfile.TemporaryDirectory() as directory:
            records = [
                record(directory, "same", "parallel_sampling", [1, 1]),
                record(directory, "same", "iterative_refinement", [1, 1]),
                record(directory, "differ", "parallel_sampling", [0, 0]),
                record(directory, "differ", "iterative_refinement", [1, 1]),
            ]
            records.append({**records[0], "prompt_id": "failed", "status": "error", "summary": {}})
            examples = example_outputs(records)
        self.assertEqual([e["prompt_id"] for e in examples], ["differ", "same"])
        cell = examples[0]["cells"][0]
        self.assertTrue(cell["image"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(cell["judges"], {"j": [0, 0]})
        self.assertEqual(examples[0]["questions"], ["q0", "q1"])


if __name__ == "__main__":
    unittest.main()
