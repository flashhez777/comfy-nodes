import unittest

from prompt_tools import compact_prompt, estimate_generic_tokens, count_token_structure


class PromptCompactionTests(unittest.TestCase):
    def test_normalizes_and_removes_exact_duplicate_top_level_tags(self):
        prompt = "  cinematic   lighting, sharp focus, cinematic lighting, realistic skin  "
        compacted, removed = compact_prompt(prompt)
        self.assertEqual(compacted, "cinematic lighting, sharp focus, realistic skin")
        self.assertEqual(removed, 1)

    def test_preserves_order_and_commas_inside_parentheses(self):
        prompt = "portrait, (soft light, warm tone:1.2), portrait, film grain"
        compacted, removed = compact_prompt(prompt)
        self.assertEqual(compacted, "portrait, (soft light, warm tone:1.2), film grain")
        self.assertEqual(removed, 1)

    def test_unbalanced_parentheses_disable_deduplication(self):
        prompt = "portrait, (soft light, portrait"
        self.assertEqual(compact_prompt(prompt), ("portrait, (soft light, portrait", 0))

    def test_can_normalize_without_deduplicating(self):
        self.assertEqual(compact_prompt("same, same", False), ("same, same", 0))

    def test_generic_token_estimate_is_coarse(self):
        self.assertEqual(estimate_generic_tokens(""), 0)
        self.assertEqual(estimate_generic_tokens("12345678"), 2)


class ClipTokenAuditTests(unittest.TestCase):
    def test_counts_token_weight_pairs_across_encoders(self):
        tokenized = {
            "l": [[(101, 1.0), (12, 1.0), (102, 1.0)], [(101, 1.0), (102, 1.0)]],
            "g": [[(201, 1.0), (202, 1.0)]],
        }
        self.assertEqual(count_token_structure(tokenized), (7, 3))

    def test_counts_raw_integer_id_batches(self):
        self.assertEqual(count_token_structure([[1, 2, 3], [4, 5]]), (5, 2))

    def test_ignores_non_integer_embedding_payloads(self):
        class FakeTensor:
            pass
        tokenized = [[(101, 1.0), (FakeTensor(), 1.0), (102, 1.0)]]
        self.assertEqual(count_token_structure(tokenized), (2, 1))


if __name__ == "__main__":
    unittest.main()
