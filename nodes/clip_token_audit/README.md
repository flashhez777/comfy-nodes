# Flash CLIP Token Audit

**Purpose:** inspect the actual token structure produced by the CLIP object connected to the workflow.

**Inputs:** `clip` (ComfyUI CLIP connection), `text` (multiline string).

**Outputs:** total integer token slots and a per-encoder/chunk report.

The audit delegates to `clip.tokenize()` and counts integer token IDs, including special/padding IDs present in that tokenizer's output. Non-integer embedding payloads are excluded. Counts are model/tokenizer-specific; this node does not estimate external LLM API billing tokens and does not change the prompt.
