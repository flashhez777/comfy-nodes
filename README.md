# Flash Comfy Nodes

A conservative ComfyUI custom-node pack for render-time diagnostics, opt-in PyTorch tuning, and prompt/token efficiency.

> **No universal speedup claim:** actual render time depends on the GPU, model family, precision, VRAM pressure, workflow graph, sampler, steps, attention kernels, VAE and I/O. Benchmark on the target machine before and after each change.

## Nodes

| Node | Purpose |
|---|---|
| **Flash Prompt Compact (Exact Duplicates)** | Normalizes whitespace and optionally removes exact repeated top-level comma-separated clauses. Does not paraphrase, reorder or truncate. |
| **Flash CLIP Token Audit** | Calls the connected ComfyUI `CLIP.tokenize()` and reports token slots/chunks by encoder. |
| **Flash Global Runtime Profile** | Exposes opt-in PyTorch TF32 and cuDNN benchmark switches; defaults to preserving existing settings. |
| **Flash System / GPU Report** | Reports PyTorch backend, detected accelerator, memory and compute capability without allocating model tensors. |

## Install

Clone into the ComfyUI custom nodes directory:

```powershell
cd <ComfyUI-root>\custom_nodes
git clone --branch feature/flash-performance-optimizer https://github.com/flashhez777/comfy-nodes.git
```

Restart ComfyUI. The nodes appear under **Flash/Prompt Efficiency** and **Flash/Global Runtime**.

No extra Python dependencies are required; PyTorch and ComfyUI APIs are supplied by the ComfyUI environment.

## Conservative defaults

- No forced FP16/BF16/FP8, quantization, attention backend, model weights, or ComfyUI launch flags.
- Runtime controls default to **preserve** and are process-wide only when explicitly selected.
- TF32 enablement is limited to NVIDIA CUDA devices with compute capability 8.0+.
- cuDNN benchmarking is opt-in because it can add warm-up overhead and is most suitable for repeated stable shapes.
- The generic token estimate is explicitly approximate. Use the connected CLIP audit for ComfyUI conditioning; use the exact provider/model tokenizer for external API billing.

Optional startup overrides, set **before** launching ComfyUI:

```powershell
$env:FLASH_COMFY_TF32 = "on" # on | off; unset = preserve
$env:FLASH_COMFY_CUDNN_BENCHMARK = "off" # on | off; unset = preserve
python main.py
```

Unset variables leave the host runtime untouched. Optional tuning errors are logged and do not block ComfyUI startup.

## Research and testing

- [Performance and token-efficiency guide](docs/performance-guide.md)
- [Project memory](MEMORY.md)
- [Research database / source register](DATABASE.md)

Run CPU-only tests (no ComfyUI install or GPU required):

```powershell
python -m unittest discover -s tests -v
```

See the guide for pipeline profiling, cache/attention/precision trade-offs, prompt and API token efficiency, and a reproducible benchmark protocol.

## License

GPL-3.0-only. See [LICENSE](LICENSE).
