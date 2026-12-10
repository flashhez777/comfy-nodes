import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE_FOLDERS = (
    "prompt_compaction",
    "clip_token_audit",
    "runtime_profile",
    "system_gpu_report",
)


class NodeFolderLayoutTests(unittest.TestCase):
    def test_every_node_has_a_purpose_named_folder_with_implementation_and_readme(self):
        for folder in NODE_FOLDERS:
            with self.subTest(folder=folder):
                node_dir = ROOT / "nodes" / folder
                self.assertTrue((node_dir / "__init__.py").is_file())
                self.assertTrue((node_dir / "node.py").is_file())
                self.assertTrue((node_dir / "README.md").is_file())


if __name__ == "__main__":
    unittest.main()
