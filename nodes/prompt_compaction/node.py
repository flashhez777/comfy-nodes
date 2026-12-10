"""ComfyUI node for conservative, exact-duplicate prompt compaction."""

from __future__ import annotations

from ...prompt_tools import compact_prompt, estimate_generic_tokens


class FlashPromptCompact:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "remove_exact_duplicate_tags": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("prompt", "report", "estimated_tokens")
    FUNCTION = "compact"
    CATEGORY = "Flash/Prompt Efficiency"

    def compact(self, prompt: str, remove_exact_duplicate_tags: bool = True):
        result, removed = compact_prompt(prompt, remove_exact_duplicate_tags)
        before = estimate_generic_tokens(prompt)
        after = estimate_generic_tokens(result)
        report = (
            f"Removed exact duplicate top-level clauses: {removed}\n"
            f"Length-based token estimate: {before} -> {after}\n"
            "Estimate only; use the exact provider/model tokenizer for billing. "
            "No semantic rewriting or truncation was performed."
        )
        return result, report, after
