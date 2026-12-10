"""ComfyUI node for inspecting the connected CLIP tokenizer output."""

from __future__ import annotations

from ...prompt_tools import count_token_structure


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
