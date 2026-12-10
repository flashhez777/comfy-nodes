# ComfyUI render-time and token-efficiency guide

Research snapshot: 2026-12-10. ComfyUI and PyTorch evolve quickly; re-check the linked upstream documentation before changing a production environment.

## 1. What actually controls render time

Render latency is a property of the whole pipeline, not of a single custom node. Measure these stages separately where possible:

1. Model/checkpoint load and device transfer.
2. Text-encoder/tokenizer work.
3. Conditioning and auxiliary preprocessing (ControlNet, IP-Adapter, image/video encoders, masks, upscalers).
4. Denoising/sampling steps and attention/UNet/DiT execution.
5. VAE decode and image post-processing.
6. Saving, preview generation and workflow orchestration.

The dominant stage changes with the model and workflow. A prompt-shortening tool cannot meaningfully accelerate a run dominated by 40 denoising steps; a faster attention kernel cannot fix repeated model reloads or slow image I/O.

## 2. High-confidence baseline

### Keep the core stack current and compatible

- Follow current [ComfyUI installation instructions](https://github.com/Comfy-Org/ComfyUI/blob/master/docs/installation.md) for the installed GPU backend and PyTorch build.
- The current upstream ComfyUI README recommends a recent compatible PyTorch/CUDA stack for NVIDIA 20-series-and-newer GPUs and warns against assuming commonly shared performance flags are beneficial. Do not copy a CUDA wheel command into an existing portable/Desktop environment without checking its Python, driver and package constraints.
- Temporarily start with custom nodes disabled when debugging a slowdown. Third-party nodes can introduce CPU preprocessing, synchronization, hooks, transfers or incompatible kernels.

### Let attention dispatch select a compatible backend

Current ComfyUI exposes several attention options (including PyTorch SDPA, SageAttention, FlashAttention and Comfy Kitchen). These are mutually exclusive launch choices in relevant paths, have hardware/shape constraints and may be slower or unsupported for a given model. PyTorch SDPA already attempts to select an eligible optimized kernel automatically. Prefer the default/automatic path first; compare an alternative only with an identical fixed workflow and a supported model/GPU combination.

Do not install multiple competing attention overrides or force an attention flag globally merely because a benchmark on another GPU was faster.

### Prefer the right model format and precision

- Use the model format and quantization path recommended by the model author and current ComfyUI support. The current upstream README discusses native formats/paths such as `convrot int8` or `w6a8` for applicable supported models; its speed comparison is not universal for every model or GPU.
- FP16 and BF16 are common inference precisions. Choose based on GPU capability and model stability. FP8/other quantization can reduce memory and sometimes improve throughput, but kernel availability, conversion path, model family and quality impact matter.
- Avoid globally forcing VAE or text-encoder precision without a model-specific test. VAE FP16 can produce black/incorrect outputs for some model/configuration combinations.
- Do not use full FP32 simply as a quality setting without checking whether the model and device require it; it can be much slower and use more VRAM.

### Avoid memory-pressure-driven reloads

- If the full model fits comfortably in VRAM, a higher-VRAM residency mode may reduce repeated offloading/reloading. Validate on the actual workflow and leave headroom for the OS, display, previews and concurrent processes.
- Low-VRAM/CPU-offload modes are capacity tools, not general speed switches. They can add transfers and increase latency.
- ComfyUI's current RAM-pressure cache is the default cache mode. `--cache-lru N` can retain a bounded number of node results and help repeat runs when system RAM is available. `--cache-none` deliberately re-executes nodes and trades memory for time; it is a memory/debug option, not a speed optimization. `--high-ram` can help when plentiful system RAM is available, but verify memory use.
- Do not indiscriminately raise cache limits: cached tensors/results can compete with model memory and other processes.

### Remove unnecessary preview and graph work

- ComfyUI's current default sampler preview method is `none`. Keep previews off when the preview image is not needed; use a lighter preview method only when interactive feedback is worth its cost.
- Reuse outputs of expensive deterministic preprocessing nodes. Avoid duplicate image encoders, repeated resize/mask operations, repeated model loads and redundant ControlNet/IP-Adapter branches.
- Keep output resolution and denoising steps at the minimum that satisfies the task. Doubling both width and height quadruples the pixel count; actual latency scaling varies by architecture, attention and memory behavior.
- Batching can increase total throughput, but typically increases memory use and does not guarantee lower latency for one image.

## 3. What this extension changes

### Global PyTorch settings

The **Flash Global Runtime Profile** node runs explicitly in a workflow and changes process-wide PyTorch backend flags:

- `tf32=on` is accepted only on NVIDIA Ampere-or-newer GPUs (compute capability 8.0+). It enables PyTorch CUDA matmul and cuDNN TF32 controls when exposed by that build.
- `tf32=off` disables those controls on NVIDIA CUDA.
- `cudnn_benchmark=on` asks cuDNN to benchmark candidate convolution algorithms. Use it only when input shapes are stable and repeated; first-run overhead and dynamic dimensions can erase the benefit.
- `preserve` leaves the corresponding value unchanged.

These controls are not replacements for the model's FP16/BF16/FP8 policy. TF32 primarily affects FP32 operations and may have no effect on a workflow whose hot path is already reduced precision.

For launch-time defaults, set `FLASH_COMFY_TF32=on|off` and/or `FLASH_COMFY_CUDNN_BENCHMARK=on|off` before starting ComfyUI. Unset variables make no changes. The extension never silently sets these values.

### Prompt and token efficiency

- **Flash Prompt Compact** normalizes whitespace and removes exact repeated top-level comma-separated clauses. It preserves order and weighted parenthetical groups. It does not invent synonyms, summarize semantic content or truncate text.
- **Flash CLIP Token Audit** calls the connected `CLIP.tokenize()` implementation. The count includes token IDs returned in all encoder streams, including special/padding IDs; it is therefore a count of returned token slots, not a count of user-visible words. Multi-encoder models may contribute multiple streams.
- The generic estimate in Prompt Compact is only a rough length-based indicator. External LLM API billing uses the provider/model tokenizer and message serialization rules. This extension does not intercept external API requests or claim to calculate their exact billed tokens.

Removing repeated prompt tags may reduce text-encoder input work in some workflows, but it does not reduce the number of denoising steps. It can also change output if the repeated phrase carries deliberate weighting or interaction with other prompt terms; inspect the compacted text before using it.

## 4. LLM/API token reductions for agent-enabled workflows

This section applies only when a workflow calls an external LLM or agent node. The four ComfyUI nodes in this repository do not intercept those provider requests.

- Use the provider's exact tokenizer to measure system + developer + user + tool schema + conversation + serialized images/metadata, not just visible prompt text.
- Retrieve only relevant project/file chunks. Prefer targeted search and bounded top-k retrieval over repeatedly sending entire repositories, full logs or full chat histories.
- Cache deterministic tool results and stable system context where the provider's API supports prompt caching. Keep cache keys tied to model/version and prompt/template version.
- Avoid verbose duplicate instructions and unnecessary tool schemas. Keep required constraints and safety/format instructions intact; optimize redundancy, not correctness.
- Return concise structured data from tools. Do not send large binary/image payloads as text when the model/provider supports native image inputs or references.
- Use smaller/faster models for simple classification or extraction only when quality evaluation shows that the task remains reliable. Route complex tasks to stronger models when needed.
- Record input, cached-input, output and reasoning tokens separately where the provider exposes them. Do not compare providers using a single approximate token number.

## 5. Reproducible performance testing

1. Record GPU model, VRAM, driver, OS, Python, PyTorch/CUDA-or-ROCm, ComfyUI commit, model file/format/precision, custom-node set and launch arguments.
2. Freeze the workflow: same graph, dimensions, batch, seed, sampler, scheduler, CFG, steps, prompt, outputs and external dependencies.
3. Run one or more warm-ups after loading/compilation. Measure at least five timed runs per configuration when practical.
4. Report median and p90/p95 latency, peak VRAM, system RAM, failures and output-quality differences. Keep model-load time separate from warm generation latency.
5. Change one variable at a time. Compare automatic attention first, then one supported alternative; compare cache modes separately; compare precision/quantization separately.
6. Keep raw measurements and exact commands in `benchmarks/` before publishing a speedup. Never infer a speedup from one run or another person's hardware.

## 6. Important limitations

- A ComfyUI custom node cannot safely force every global performance property of every loaded model. Some settings are selected at process startup or by model-specific kernels.
- A node cannot guarantee a lower wall-clock render time for arbitrary graphs. It can expose safe controls, identify bottlenecks and make measured workflow changes easier.
- Prompt token count is tokenizer-specific. Text character count and word count are not exact token counts.
- Do not use `--cache-none` as an optimization for render speed; it trades caching for re-execution.

## Primary references

- [ComfyUI upstream README / troubleshooting](https://github.com/Comfy-Org/ComfyUI/blob/master/README.md)
- [ComfyUI installation guide](https://github.com/Comfy-Org/ComfyUI/blob/master/docs/installation.md)
- [ComfyUI startup flags](https://github.com/Comfy-Org/docs/blob/main/development/comfyui-server/startup-flags.mdx)
- [ComfyUI custom-node walkthrough](https://github.com/Comfy-Org/docs/blob/main/custom-nodes/walkthrough.mdx)
- [ComfyUI `comfy/cli_args.py`](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/cli_args.py)
- [ComfyUI `comfy/sd.py` CLIP wrapper](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd.py)
- [ComfyUI `comfy/sd1_clip.py` token batching](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd1_clip.py)
- [PyTorch scaled-dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
