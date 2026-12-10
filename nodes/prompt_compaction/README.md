# Flash Prompt Compact

**Purpose:** normalize prompt whitespace and optionally remove byte-identical, case-sensitive repeated top-level comma-separated clauses.

**Inputs:** `prompt` (multiline string), `remove_exact_duplicate_tags` (boolean).

**Outputs:** compacted `prompt`, a transparent `report`, and a rough character-length token estimate. The estimate is not a provider tokenizer result and must not be used for API billing.

The node preserves clause order and nested parenthetical groups. It does not paraphrase, synonym-expand, truncate, or claim that shorter prompts always render faster. Repeated terms can intentionally affect emphasis, so review the output before using it.
