"""Conservative prompt cleanup and ComfyUI tokenizer auditing helpers."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping
from typing import Any


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_top_level_commas(text: str) -> tuple[list[str], bool]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    escaped = False

    for char in text:
        if escaped:
            current.append(char)
            escaped = False
            continue
        if char == "\\":
            current.append(char)
            escaped = True
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return [text], False
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)

    if depth != 0:
        return [text], False
    parts.append("".join(current).strip())
    return parts, True


def compact_prompt(prompt: str, deduplicate: bool = True) -> tuple[str, int]:
    """Normalize whitespace and remove only exact duplicate top-level clauses."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    normalized = _normalize_whitespace(prompt)
    if not deduplicate or not normalized:
        return normalized, 0

    clauses, balanced = _split_top_level_commas(normalized)
    if not balanced:
        return normalized, 0

    kept: list[str] = []
    seen: set[str] = set()
    removed = 0
    for clause in clauses:
        if not clause:
            continue
        if clause in seen:  # Case-sensitive; tokenization may differ by case.
            removed += 1
            continue
        seen.add(clause)
        kept.append(clause)
    return ", ".join(kept), removed


def estimate_generic_tokens(text: str) -> int:
    """Return a rough length estimate, never an exact provider tokenizer count."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return math.ceil(len(text) / 4) if text else 0


def _is_integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_token_pair(value: Any) -> bool:
    return (
        isinstance(value, tuple) and len(value) >= 2
        and _is_integer(value[0]) and isinstance(value[1], numbers.Number)
    )


def _is_embedding_pair(value: Any) -> bool:
    return (
        isinstance(value, tuple) and len(value) >= 2
        and not _is_integer(value[0]) and isinstance(value[1], numbers.Number)
    )


def count_token_structure(tokenized: Any) -> tuple[int, int]:
    """Count integer token IDs and token sequences in CLIP.tokenize output."""
    def visit(value: Any) -> tuple[int, int]:
        if _is_token_pair(value):
            return 1, 0
        if isinstance(value, Mapping):
            totals = [visit(child) for child in value.values()]
            return sum(item[0] for item in totals), sum(item[1] for item in totals)
        if isinstance(value, (list, tuple)):
            if not value:
                return 0, 0
            if all(_is_integer(item) for item in value):
                return len(value), 1
            if any(_is_token_pair(item) or _is_embedding_pair(item) for item in value):
                direct = sum(1 for item in value if _is_token_pair(item))
                nested = [
                    visit(item) for item in value
                    if not (_is_token_pair(item) or _is_embedding_pair(item))
                ]
                return direct + sum(item[0] for item in nested), 1
            totals = [visit(child) for child in value]
            return sum(item[0] for item in totals), sum(item[1] for item in totals)
        return 0, 0
    return visit(tokenized)
