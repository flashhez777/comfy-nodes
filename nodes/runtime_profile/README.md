# Flash Global Runtime Profile

**Purpose:** expose a small set of explicit PyTorch process-wide backend settings as a ComfyUI output node.

**Inputs:** `tf32` and `cudnn_benchmark`, each set to `preserve`, `on`, or `off`.

**Output:** a report describing the settings applied or why a setting was left unchanged.

Defaults preserve the current environment. TF32 enablement is guarded to supported NVIDIA Ampere+ CUDA hardware; cuDNN benchmarking is opt-in because it may add warm-up overhead and is best evaluated with repeated stable tensor shapes. These settings are process-wide, not workflow-local. This node does not force attention backends, model precision, quantization, or launch flags.
