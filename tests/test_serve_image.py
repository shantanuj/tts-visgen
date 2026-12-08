import sys
import types
import unittest

try:
    from tt_eval_main.serving.serve_image import condition_at_output_size
except ImportError:  # the image server needs the [serving] extra
    condition_at_output_size = None


@unittest.skipIf(condition_at_output_size is None, "serving extra not installed")
class ConditionSizeTests(unittest.TestCase):
    def pipeline(self, class_name):
        module = types.ModuleType("fake_qwen_pipeline")
        module.calculate_dimensions = lambda target_area, ratio: (target_area, ratio)
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__)
        return type(class_name, (), {"__module__": module.__name__})(), module

    def test_qwen_edit_input_images_are_encoded_at_the_output_size(self):
        pipe, module = self.pipeline("QwenImageEditPlusPipeline")
        original = module.calculate_dimensions
        with condition_at_output_size(pipe, 512, 512):
            self.assertEqual(module.calculate_dimensions(1024 * 1024, 1.0), (512 * 512, 1.0))
            self.assertEqual(module.calculate_dimensions(384 * 384, 1.0), (384 * 384, 1.0))
        self.assertIs(module.calculate_dimensions, original)

    def test_other_pipelines_are_untouched(self):
        pipe, module = self.pipeline("QwenImagePipeline")
        with condition_at_output_size(pipe, 512, 512):
            self.assertEqual(module.calculate_dimensions(1024 * 1024, 1.0), (1024 * 1024, 1.0))


if __name__ == "__main__":
    unittest.main()
