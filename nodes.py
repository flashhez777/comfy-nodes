"""ComfyUI node definitions for Flash Comfy Nodes."""

from __future__ import annotations

from .prompt_tools import compact_prompt, count_token_structure, estimate_generic_tokens
from .runtime import apply_runtime_profile, build_system_report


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


class FlashCLIPTokenAudit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "text": ("STRING", {"multiline": True, "default": ""}),
        }}

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("token_slots", "report")
    FUNCTION = "audit"
    CATEGORY = "Flash/Prompt Efficiency"

    def audit(self, clip, text: str):
        try:
            tokenized = clip.tokenize(text)
            count, chunks = count_token_structure(tokenized)
            detail = []
            if isinstance(tokenized, dict):
                for encoder, stream in tokenized.items():
                    n, batches = count_token_structure(stream)
                    detail.append(f"{encoder}: {n} token slots / {batches} chunks")
            else:
                detail.append(f"tokenizer: {count} token slots / {chunks} chunks")
            report = (
                f"Total: {count} token slots across {chunks} chunks\n"
                + "\n".join(detail)
                + "\nCounts come from the connected ComfyUI CLIP tokenizer output, "
                "including special/padding IDs returned by it. Non-integer embedding "
                "payloads are excluded. Text is not altered."
            )
            return int(count), report
        except Exception as exc:
            return 0, f"CLIP token audit unavailable: {type(exc).__name__}: {exc}"


class FlashRuntimeProfile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tf32": (["preserve", "on", "off"], {"default": "preserve"}),
            "cudnn_benchmark": (
                ["preserve", "on", "off"], {"default": "preserve"}
            ),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("runtime_report",)
    FUNCTION = "apply"
    CATEGORY = "Flash/Global Runtime"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def apply(self, tf32="preserve", cudnn_benchmark="preserve"):
        try:
            import torch
        except Exception as exc:
            return (f"PyTorch is unavailable: {exc}",)
        return (apply_runtime_profile(torch, tf32, cudnn_benchmark),)


class FlashSystemReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("system_report",)
    FUNCTION = "report"
    CATEGORY = "Flash/Global Runtime"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def report(self):
        try:
            import torch
        except Exception as exc:
            return (f"PyTorch is unavailable: {exc}",)
        return (build_system_report(torch),)


NODE_CLASS_MAPPINGS = {
    "FlashPromptCompact": FlashPromptCompact,
    "FlashCLIPTokenAudit": FlashCLIPTokenAudit,
    "FlashRuntimeProfile": FlashRuntimeProfile,
    "FlashSystemReport": FlashSystemReport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashPromptCompact": "Flash Prompt Compact (Exact Duplicates)",
    "FlashCLIPTokenAudit": "Flash CLIP Token Audit",
    "FlashRuntimeProfile": "Flash Global Runtime Profile",
    "FlashSystemReport": "Flash System / GPU Report",
}
