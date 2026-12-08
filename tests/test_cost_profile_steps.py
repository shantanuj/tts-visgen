import json
import tempfile
import unittest
from pathlib import Path

from tt_eval_main.tt_eval.telemetry import load_cost_profile, summarize


class CostProfileStepTests(unittest.TestCase):
    def profile(self, **cost):
        return {
            "label": "test fixture, not a measured cost",
            "scope": "test",
            "components": {"t2i": {"model": "generator", "size": "512x512", **cost}},
        }

    def event(self, steps=8):
        return {
            "role": "t2i", "model": "generator", "size": "512x512",
            "steps": steps, "seconds": 1.0, "status": "ok",
        }

    def test_fixed_image_cost_requires_matching_step_count(self):
        event = self.event()
        profile = self.profile(tflops_per_call=10)
        result = summarize([event], profile)
        self.assertIsNone(result["estimated_tflops"])
        self.assertEqual(result["unestimated_roles"], ["t2i"])
        self.assertIn("image_per_call_profile_missing_steps", result["flops_uncertainty_reasons"])

        profile["components"]["t2i"]["steps"] = 8
        self.assertEqual(summarize([event], profile)["estimated_tflops"], 10)
        result = summarize([self.event(50)], profile)
        self.assertIsNone(result["estimated_tflops"])
        self.assertIn("profile_steps_mismatch", result["flops_uncertainty_reasons"])

    def test_step_estimates_scale_but_obey_explicit_step_binding(self):
        profile = self.profile(tflops_per_step=2)
        self.assertEqual(summarize([self.event(8)], profile)["estimated_tflops"], 16)
        self.assertEqual(summarize([self.event(50)], profile)["estimated_tflops"], 100)
        profile["components"]["t2i"]["steps"] = 8
        self.assertIsNone(summarize([self.event(50)], profile)["estimated_tflops"])

    def test_backend_without_step_control_can_have_per_call_estimate(self):
        profile = self.profile(tflops_per_call=10)
        self.assertEqual(summarize([self.event(None)], profile)["estimated_tflops"], 10)
        profile["components"]["t2i"]["steps"] = 8
        self.assertIsNone(summarize([self.event(None)], profile)["estimated_tflops"])

    def test_profile_step_binding_rejects_nonpositive_or_noninteger_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            for invalid in (0, -1, True, 8.0, "8", None):
                with self.subTest(steps=invalid):
                    path.write_text(json.dumps(self.profile(tflops_per_call=10, steps=invalid)))
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        load_cost_profile(path)
            path.write_text(json.dumps(self.profile(tflops_per_call=10, steps=8)))
            self.assertEqual(load_cost_profile(path)["components"]["t2i"]["steps"], 8)


    def test_count_roles_limits_the_total_to_listed_roles(self):
        profile = {**self.profile(tflops_per_step=2), "count_roles": ["t2i"]}
        verifier = {"role": "tt_verifier", "model": "vlm", "seconds": 1.0, "status": "ok"}
        result = summarize([self.event(50), verifier], profile)
        self.assertEqual(result["estimated_tflops"], 100)
        self.assertEqual(result["unestimated_calls"], 0)
        self.assertEqual(result["flops_counted_roles"], ["t2i"])
        self.assertEqual(result["calls"], {"t2i": 1, "tt_verifier": 1})
        self.assertIsNone(summarize([self.event(50), verifier], self.profile(tflops_per_step=2))["estimated_tflops"])

    def test_count_roles_must_name_components(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "profile.json"
            for roles in ([], ["i2i"], "t2i", [None]):
                with self.subTest(roles=roles), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**self.profile(tflops_per_step=2), "count_roles": roles}))
                    load_cost_profile(path)

    def test_shipped_profiles_match_paper_per_call_flops(self):
        expected = {  # PFLOPs per call at 512x512, 50 steps (paper, image-generator FLOPs table)
            "cost-profile.qwen-image.json": ("Qwen/Qwen-Image-2512", 1.13194, "Qwen/Qwen-Image-Edit-2511", 1.98272),
            "cost-profile.flux.json": (
                "black-forest-labs/FLUX.1-dev", 1.07513, "black-forest-labs/FLUX.1-Kontext-dev", 1.88305,
            ),
        }
        root = Path(__file__).resolve().parents[1] / "examples"
        for name, (t2i, t2i_pf, i2i, i2i_pf) in expected.items():
            with self.subTest(profile=name):
                profile = load_cost_profile(root / name)
                events = [
                    {"role": "t2i", "model": {"t2i": t2i, "i2i": i2i}, "size": "512x512", "steps": 50,
                     "seconds": 1.0, "status": "ok"},
                    {"role": "i2i", "model": {"t2i": t2i, "i2i": i2i}, "size": "512x512", "steps": 50,
                     "seconds": 1.0, "status": "ok"},
                    {"role": "feedback", "model": "any-vlm", "seconds": 1.0, "status": "ok"},
                ]
                self.assertAlmostEqual(summarize(events[:1], profile)["estimated_tflops"] / 1000, t2i_pf, places=5)
                self.assertAlmostEqual(summarize(events[1:2], profile)["estimated_tflops"] / 1000, i2i_pf, places=5)
                self.assertAlmostEqual(summarize(events, profile)["estimated_tflops"] / 1000, t2i_pf + i2i_pf, places=5)
    def test_first_step_cost_is_added_once(self):
        profile = self.profile(tflops_first_step=7, tflops_per_step=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps(profile))
            loaded = load_cost_profile(path)
            for steps, expected in ((1, 7), (20, 45), (40, 85)):
                self.assertEqual(summarize([self.event(steps)], loaded)["estimated_tflops"], expected)
            path.write_text(json.dumps(self.profile(tflops_first_step=7, tflops_per_call=9)))
            with self.assertRaisesRegex(ValueError, "needs tflops_per_step"):
                load_cost_profile(path)

    def test_shipped_profiles_cover_their_presets_at_preset_steps(self):
        from tt_eval_main.tt_eval.image_backends import IMAGE_PRESETS

        root = Path(__file__).resolve().parents[1] / "examples"
        for preset, name in [("qwen-image-2.1", "qwen-image-2.1"), ("qwen-image-2.1-turbo", "qwen-image-2.1-turbo"),
                             ("flux-2-klein", "flux-2-klein"), ("qwen-2512", "qwen-image"), ("flux-dev", "flux")]:
            with self.subTest(preset=preset):
                profile = load_cost_profile(root / f"cost-profile.{name}.json")
                spec = IMAGE_PRESETS[preset]
                steps = spec.get("defaults", {}).get("generation_steps", 50)
                events = [
                    {"role": role, "model": spec[f"{role}_model"], "size": "512x512", "steps": steps,
                     "seconds": 1.0, "status": "ok"}
                    for role in ("t2i", "i2i")
                ]
                self.assertIsNotNone(summarize(events, profile)["estimated_tflops"])


if __name__ == "__main__":
    unittest.main()
