import ast
import unittest
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "minimal_inference.py"


class MinimalInferenceCompatibilityTest(unittest.TestCase):
    def test_example_passes_conditioning_object_to_current_rollout_api(self):
        tree = ast.parse(EXAMPLE.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "generate_ids_batched"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {keyword.arg for keyword in calls[0].keywords}
        self.assertIn("conditioning", keywords)
        self.assertNotIn("lob", keywords)
        self.assertNotIn("initial_state_float", keywords)


if __name__ == "__main__":
    unittest.main()
