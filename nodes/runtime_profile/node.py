"""ComfyUI node for explicit, opt-in process-wide PyTorch runtime settings."""

from __future__ import annotations

from ...runtime import apply_runtime_profile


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
