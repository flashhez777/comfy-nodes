# Research database — Flash Comfy Nodes

Snapshot date: 2026-12-10. This is a working research register, not a claim of exhaustive coverage. ComfyUI, PyTorch, CUDA, ROCm, kernel libraries and model support change frequently; validate sources against the installed versions before changing defaults.

## Source register

| ID | Primary source | Research use |
|---|---|---|
| R-001 | [ComfyUI upstream README](https://github.com/Comfy-Org/ComfyUI/blob/master/README.md) | Supported stack guidance, current performance cautions and model-format recommendations. |
| R-002 | [ComfyUI installation guide](https://github.com/Comfy-Org/ComfyUI/blob/master/docs/installation.md) | Match PyTorch, Python, driver and accelerator build. |
| R-003 | [ComfyUI startup flags](https://github.com/Comfy-Org/docs/blob/main/development/comfyui-server/startup-flags.mdx) | Cache modes, preview options and startup controls. |
| R-004 | [ComfyUI CLI argument definitions](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/cli_args.py) | Verify current defaults and accepted launch parameters in source. |
| R-005 | [ComfyUI custom-node walkthrough](https://github.com/Comfy-Org/docs/blob/main/custom-nodes/walkthrough.mdx) | Node registration and extension contract. |
| R-006 | [ComfyUI CLIP wrapper](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd.py) | `CLIP.tokenize()` delegation and conditioning entry point. |
| R-007 | [ComfyUI SD1 CLIP tokenizer](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd1_clip.py) | Model-specific token sequences, token-weight pairs and chunking. |
| R-008 | [ComfyUI SDXL CLIP tokenizer](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sdxl_clip.py) | Multi-encoder tokenization model differences. |
| R-009 | [PyTorch SDPA API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | Automatic selection of eligible optimized attention kernels, constraints and behavior. |
| R-010 | [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) | TF32 controls, synchronization and CUDA runtime considerations. |
| R-011 | [PyTorch cuDNN backend API](https://docs.pytorch.org/docs/stable/backends.html) | cuDNN benchmark and precision backend controls. |

## Findings with confidence

### Pipeline and critical path

**Verified general principle:** render time consists of model loading/transfers, text conditioning, auxiliary conditioning/preprocessing, denoising, VAE decode, preview and I/O. The critical stage varies by model and graph. Optimize after stage-level measurement; prompt micro-optimization will not materially change a denoising-bound graph.

### Attention dispatch

**Verified upstream behavior:** PyTorch SDPA can select a compatible optimized CUDA kernel automatically. Kernel eligibility depends on device, dtype, shape, layout and other constraints. ComfyUI can offer separate optimized backends; do not layer multiple overrides blindly. Establish the default as the baseline and compare only supported alternatives.

### Cache and model residency

**Verified upstream behavior:** ComfyUI has cache modes with different RAM/time trade-offs. RAM-pressure caching is the default in current startup guidance; LRU bounds the number of cached node results; `--cache-none` re-executes nodes and is not an acceleration mode. Increased cache may reduce repeat work but can raise system RAM pressure. Model residency/offload choices depend on VRAM headroom and graph size.

### Precision and quantization

**Verified hardware/software constraint:** FP16, BF16, FP8 and quantized formats are not interchangeable global switches. Benefits depend on model support, hardware, kernels and numerical stability. TF32 affects FP32 operations; it is usually irrelevant to the primary path if the model already executes in FP16/BF16. cuDNN benchmark trades warm-up search overhead for potentially faster selected convolution algorithms on stable repeated shapes.

**Unverified for this project:** no specific quantization or precision path has yet been benchmarked on the user's GPU. Do not publish performance percentages.

### Token efficiency

**Verified implementation contract:** ComfyUI exposes a CLIP wrapper that delegates tokenization to model-specific tokenizers. Common implementations produce batches of weighted token IDs, possibly across multiple encoder streams/chunks. Token slot count is not word count and can include special/padding IDs. Exact structural auditing should use the connected `CLIP.tokenize()` implementation.

**External API distinction:** API-billable token counts require the exact provider/model tokenizer plus message serialization, tool schemas, cached-input rules and multimodal accounting. The present extension does not intercept external API traffic. Character/4 is only a rough estimate.

### Prompt compaction risk

**Verified implementation choice:** remove only byte-identical/case-identical top-level repeated comma clauses after whitespace normalization; preserve order and nested parenthetical groups; do not paraphrase, synonym-expand or truncate. This may change results when repeated terms are intentionally weighted, so user must inspect output. It does not reduce denoising steps.

## Current hypotheses — must be measured

- Exact duplicate clause removal may reduce text-encoder processing for redundant prompts, but end-to-end benefit may be negligible on denoising-bound workflows.
- cuDNN benchmark may reduce steady-state convolution latency with fixed shapes after warm-up; variable shapes may negate the benefit.
- Bounded LRU cache may help repeated deterministic workflow branches when host RAM is plentiful.
- Avoiding duplicate preprocessors/model loads is likely to have more effect than prompt text micro-optimization when those stages dominate.

## Benchmark protocol

Record: GPU model, VRAM, driver, OS, Python, PyTorch, CUDA/ROCm, ComfyUI commit, model hash/format/precision, workflow JSON hash, custom-node set, resolution, batch, seed, sampler, scheduler, CFG, steps, prompt, launch flags, warm-up count and timed repetitions.

Change one variable at a time. Separate cold-load from warm render. Use at least five measured runs where practical; report median and p90/p95, peak VRAM, system RAM, failures and output-quality differences. Keep raw results in `benchmarks/`. Do not report speedup unless the test is reproducible and paired fairly.

## Open research questions

1. What current ComfyUI execution/cache hooks can be used without patching core internals?
2. Can a stage profiler be implemented using stable public hooks and low measurement overhead?
3. What is the correct tokenizer output/counting contract across SD1, SDXL, Flux, SD3 and long-context encoders?
4. Which ComfyUI-supported native quantization and attention implementations are fastest on each GPU/model family?
5. How should the extension record workflow hashes and metadata without collecting sensitive prompt content by default?
6. Which LLM providers expose exact token counting and prompt-cache usage fields through stable APIs?

## Update policy

For every meaningful update, include the source URI, version/commit or access date, claim type, evidence, uncertainty, code/test effect and benchmark status. Preserve superseded conclusions as historical notes. Never mark a hypothesis as verified just because an optimization is common in community advice.
