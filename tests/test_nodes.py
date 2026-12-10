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


class NodeContractTests(unittest.TestCase):
    def test_all_expected_nodes_are_registered(self):
        self.assertEqual(
            set(PACKAGE.NODE_CLASS_MAPPINGS),
            {
                "FlashPromptCompact",
                "FlashCLIPTokenAudit",
                "FlashRuntimeProfile",
                "FlashSystemReport",
            },
        )

    def test_global_runtime_node_reexecutes_each_queue_run(self):
        node = PACKAGE.NODE_CLASS_MAPPINGS["FlashRuntimeProfile"]
        self.assertTrue(
            node.IS_CHANGED(tf32="on", cudnn_benchmark="off")
            != node.IS_CHANGED(tf32="on", cudnn_benchmark="off")
        )

    def test_system_report_node_does_not_cache_dynamic_device_memory(self):
        node = PACKAGE.NODE_CLASS_MAPPINGS["FlashSystemReport"]
        self.assertTrue(node.IS_CHANGED() != node.IS_CHANGED())

    def test_prompt_node_exposes_passthrough_text_and_audit_outputs(self):
        node = PACKAGE.NODE_CLASS_MAPPINGS["FlashPromptCompact"]()
        result, report, estimate = node.compact("photo, realistic, photo", True)
        self.assertEqual(result, "photo, realistic")
        self.assertIn("Removed exact duplicate", report)
        self.assertGreaterEqual(estimate, 0)


if __name__ == "__main__":
    unittest.main()
