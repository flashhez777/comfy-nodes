# Flash Comfy Nodes — durable project memory

Last updated: 2026-12-10

## Goal

Build a ComfyUI custom-node suite that reduces avoidable end-to-end render overhead and unnecessary prompt/token work without destabilizing the host runtime, changing model quality unexpectedly, or claiming unmeasured speedups.

The phrase “global optimization” means improving the whole workflow where the bottleneck is known. A custom node cannot universally accelerate every model, GPU, attention implementation or ComfyUI graph.

## Current implementation

- **Flash Prompt Compact:** whitespace normalization and optional removal of exact duplicate top-level comma-separated clauses; preserves first occurrence and case; avoids semantic rewriting/truncation; keeps nested parenthetical groups together.
- **Flash CLIP Token Audit:** calls the graph's actual `CLIP.tokenize()`; counts token ID slots/chunks across encoder streams, including returned special/padding IDs. Non-integer embedding payloads are excluded.
- **Flash Global Runtime Profile:** exposes explicit, process-wide PyTorch TF32 and cuDNN benchmark controls. Defaults are `preserve`.
- **Flash System / GPU Report:** reports PyTorch, backend, accelerator, VRAM and compute capability without allocating model tensors.
- Startup overrides are opt-in: `FLASH_COMFY_TF32=on|off` and `FLASH_COMFY_CUDNN_BENCHMARK=on|off`. Unset means preserve. Optional tuning errors fail open and must not block ComfyUI startup.
- No additional Python runtime packages; ComfyUI supplies PyTorch.
- Unit tests cover parser safety, tokenizer structures, runtime guards and node registration.

## Repository layout — one node per folder

Every registered node has an isolated, purpose-named package under `nodes/`. Each package contains its own `node.py`, `__init__.py`, and node-specific `README.md`:

- `nodes/prompt_compaction/` — Flash Prompt Compact.
- `nodes/clip_token_audit/` — Flash CLIP Token Audit.
- `nodes/runtime_profile/` — Flash Global Runtime Profile.
- `nodes/system_gpu_report/` — Flash System / GPU Report.

The root `nodes/__init__.py` is only the registration aggregator. Shared behavior remains in the root helper modules `prompt_tools.py` and `runtime.py`. Keep future node classes out of a central all-nodes implementation file; add a purpose folder and test its registration and node contract.

## Non-negotiable engineering constraints

1. Preserve ComfyUI's default/automatic attention dispatch; never globally force one backend without model + hardware evidence.
2. Never globally force FP16/BF16/FP8, quantization, VAE precision, model weights, CUDA flags or launch flags as a generic “turbo” profile.
3. TF32 mainly affects FP32 work and is not expected to accelerate a diffusion workflow whose hot path already uses FP16/BF16. Enable only explicitly and only on supported NVIDIA Ampere+ CUDA.
4. cuDNN benchmark can add first-run autotuning overhead; it is a candidate for repeated stable convolution shapes, not highly dynamic workflows.
5. Keep caching separate from runtime math. RAM-pressure/default and bounded LRU caching can improve repeated subgraph execution when memory headroom exists. `--cache-none` is not a render-speed optimization.
6. Treat lower resolution, fewer sampler steps, batch changes, quantization and precision changes as quality/capacity trade-offs requiring explicit workflow-level testing.
7. Token counts are tokenizer-specific. A text-length heuristic is only an estimate. For ComfyUI conditioning, inspect the connected model's tokenizer. For external API billing, use the exact provider/model tokenizer and message serialization.
8. Prompt compaction may change semantics if repeated tokens intentionally encode emphasis. Keep it transparent and reviewable; do not paraphrase, synonym-expand or silently truncate.
9. Do not patch ComfyUI core internals, change user workflows without inspection, or alter global settings silently.
10. Publish no speedup percentage without reproducible before/after measurements on a specified machine and workflow.

## Research priorities

- Profile time by stage: load/transfer, text encode, conditioning/preprocess, denoising, VAE decode, previews and output I/O.
- Investigate current ComfyUI cache/execution hooks for safe deterministic subgraph reuse without reimplementing core caching.
- Add an optional stage profiler with no monkey-patching of ComfyUI internals.
- Validate `CLIP.tokenize()` output shapes for SD1/SDXL, Flux, SD3 and long-context text encoders. Count separately per encoder and be explicit about special/padding IDs.
- Benchmark supported native quantization and optimized attention paths on a GPU/model matrix; no universal claims.
- Capture GPU, VRAM, driver, runtime versions, ComfyUI commit, model/hash, precision, workflow hash, seed, sampler, steps, dimensions, warm-up, repetitions, median/p95 and peak VRAM.
- Consider provider-specific external token audit adapters only with explicit tokenizer/version dependencies; the current nodes do not intercept external API calls.

## Verification status

The initial implementation was tested with CPU-only unit tests, Python compilation and a node-registration smoke test. These checks do **not** substitute for running inside the user's ComfyUI installation or a real GPU benchmark. Keep measured render-time improvements unverified until real-world controlled experiments are archived.

## Source of truth

- Implementation and CI: this repository.
- Current technical synthesis and source register: `DATABASE.md` and `docs/performance-guide.md`.
- User's broader durable archive: private `flashhez777/flash-memory-private` and existing Mnemoverse `engineering-partnership` domain, updated separately when connector write/read-back succeeds.
