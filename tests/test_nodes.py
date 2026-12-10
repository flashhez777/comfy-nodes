import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "flash_comfy_nodes_test_package",
    ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)],
)
PACKAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PACKAGE
SPEC.loader.exec_module(PACKAGE)


class NodeRegistrationTests(unittest.TestCase):
    def test_expected_nodes_are_registered(self):
        self.assertEqual(
            set(PACKAGE.NODE_CLASS_MAPPINGS),
            {
                "FlashPromptCompact",
                "FlashCLIPTokenAudit",
                "FlashRuntimeProfile",
                "FlashSystemReport",
            },
        )

    def test_each_registered_node_is_defined_in_its_own_purpose_folder(self):
        expected = {
            "FlashPromptCompact": "prompt_compaction",
            "FlashCLIPTokenAudit": "clip_token_audit",
            "FlashRuntimeProfile": "runtime_profile",
            "FlashSystemReport": "system_gpu_report",
        }
        for name, folder in expected.items():
            with self.subTest(node=name):
                node_class = PACKAGE.NODE_CLASS_MAPPINGS[name]
                module = sys.modules[node_class.__module__]
                self.assertEqual(
                    Path(module.__file__).resolve(),
                    (ROOT / "nodes" / folder / "node.py").resolve(),
                )

    def test_runtime_nodes_are_not_cached(self):
        for name in ("FlashRuntimeProfile", "FlashSystemReport"):
            node = PACKAGE.NODE_CLASS_MAPPINGS[name]
            self.assertNotEqual(node.IS_CHANGED(), node.IS_CHANGED())

    def test_prompt_node_behavior_is_preserved(self):
        node = PACKAGE.NODE_CLASS_MAPPINGS["FlashPromptCompact"]()
        prompt, report, estimate = node.compact("photo, realistic, photo", True)
        self.assertEqual(prompt, "photo, realistic")
        self.assertIn("Removed exact duplicate", report)
        self.assertGreaterEqual(estimate, 0)

    def test_clip_audit_uses_connected_tokenizer(self):
        class FakeCLIP:
            def tokenize(self, text):
                return {
                    "l": [[(101, 1.0), (7, 1.0), (102, 1.0)]],
                    "g": [[(201, 1.0), (202, 1.0)]],
                }

        count, report = PACKAGE.NODE_CLASS_MAPPINGS["FlashCLIPTokenAudit"]().audit(
            FakeCLIP(), "sample"
        )
        self.assertEqual(count, 5)
        self.assertIn("l: 3 token slots", report)
        self.assertIn("g: 2 token slots", report)


if __name__ == "__main__":
    unittest.main()
